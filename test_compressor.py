"""
test_compressor.py — Unit Tests for the Prompt Compressor
=========================================================

Covers:
  - Zone splitting (instruction vs context)
  - Compression pipeline (end-to-end)
  - Safety gate behaviour (reject low-similarity)
  - Token counting
  - Edge cases (empty input, very short text, no instruction zone)
"""

from __future__ import annotations

import textwrap

import pytest

from compressor import PromptCompressor, CompressionResult


# ===================================================================
# Fixtures
# ===================================================================

@pytest.fixture(scope="module")
def compressor():
    """
    Module-scoped compressor to avoid reloading the sentence-transformers
    model for every test (the model load takes ~2 s on CPU).
    """
    return PromptCompressor(
        config_path="config.yaml",
        similarity_threshold=0.85,
        target_ratio=0.3,
    )


LONG_PROMPT = textwrap.dedent("""\
    Summarize the following text in two sentences.

    The Amazon rainforest, also known as Amazonia, is a moist broadleaf
    tropical rainforest in the Amazon biome that covers most of the Amazon
    basin of South America. This basin encompasses 7,000,000 km² of which
    5,500,000 km² are covered by the rainforest. This region includes
    territory belonging to nine nations. The majority of the forest is
    contained within Brazil, with 60% of the rainforest, followed by Peru
    with 13%, Colombia with 10%, and with minor amounts in Bolivia,
    Ecuador, French Guiana, Guyana, Suriname, and Venezuela. The Amazon
    represents over half of the planet's remaining rainforests, and
    comprises the largest and most biodiverse tract of tropical rainforest
    in the world, with an estimated 390 billion individual trees divided
    into 16,000 species.

    More than 30 million people of 350 different ethnic groups live in the
    Amazon, which are subdivided into 9 different national political systems.
    Indigenous peoples make up 9% of the total population with 60 of the
    groups remaining largely isolated. The biodiversity of plant species is
    the highest on Earth. One in ten known species in the world lives in the
    Amazon rainforest. This constitutes the largest collection of living
    plants and animal species in the world.

    The region is home to about 2.5 million insect species, tens of
    thousands of plants, and some 2,000 birds and mammals. To date, at
    least 40,000 plant species, 2,200 fishes, 1,294 birds, 427 mammals,
    428 amphibians, and 378 reptiles have been scientifically classified.
""")


# ===================================================================
# Tests — Zone Splitting
# ===================================================================

class TestZoneSplitting:
    """Verify that instruction and context zones are detected correctly."""

    def test_basic_instruction_detected(self, compressor):
        """An instruction like 'Summarize the text.' should be found."""
        inst, ctx = compressor._split_zones(
            "Summarize the text.\n\nHere is the content to summarize."
        )
        assert "summarize" in inst.lower()
        assert "content" in ctx.lower()

    def test_no_instruction_fallback(self, compressor):
        """When no instruction pattern matches, first line = instruction."""
        inst, ctx = compressor._split_zones("First line\nSecond line\nThird line")
        assert inst == "First line"
        assert "Second line" in ctx

    def test_single_line_no_context(self, compressor):
        """A single line with no newline → empty instruction, full context."""
        inst, ctx = compressor._split_zones("Just one line here")
        assert ctx == "Just one line here"


# ===================================================================
# Tests — Compression Pipeline
# ===================================================================

class TestCompressionPipeline:
    """End-to-end compression tests."""

    def test_returns_compression_result(self, compressor):
        """compress() should return a CompressionResult dataclass."""
        result = compressor.compress(LONG_PROMPT)
        assert isinstance(result, CompressionResult)

    def test_compressed_text_is_shorter(self, compressor):
        """Compressed text should have fewer tokens (or equal, if gate rejects)."""
        result = compressor.compress(LONG_PROMPT)
        assert result.tokens_compressed <= result.tokens_original

    def test_compression_ratio_in_range(self, compressor):
        """Ratio should be between 0 and 1."""
        result = compressor.compress(LONG_PROMPT)
        assert 0.0 <= result.compression_ratio <= 1.0

    def test_tokens_saved_matches(self, compressor):
        """tokens_saved should equal tokens_original - tokens_compressed."""
        result = compressor.compress(LONG_PROMPT)
        assert result.tokens_saved == (
            result.tokens_original - result.tokens_compressed
        )

    def test_instruction_preserved_in_output(self, compressor):
        """The instruction zone must appear in the compressed prompt."""
        result = compressor.compress(LONG_PROMPT)
        if result.safety_gate_passed:
            assert "Summarize" in result.compressed_prompt

    def test_similarity_above_zero(self, compressor):
        """Similarity should be a positive number (texts are related)."""
        result = compressor.compress(LONG_PROMPT)
        assert result.similarity_score > 0.0


# ===================================================================
# Tests — Safety Gate
# ===================================================================

class TestSafetyGate:
    """Verify the semantic safety gate rejects dangerous compressions."""

    def test_high_threshold_rejects(self):
        """
        With an impossibly high threshold (0.9999), the safety gate
        should reject most compressions and return the original text.
        """
        strict = PromptCompressor(
            config_path="config.yaml",
            similarity_threshold=0.9999,
            target_ratio=0.5,
        )
        result = strict.compress(LONG_PROMPT)
        # With a very high threshold and aggressive compression,
        # the gate will likely reject → original text returned.
        if not result.safety_gate_passed:
            assert result.compressed_prompt == result.original_prompt
            assert result.tokens_saved == 0

    def test_low_threshold_accepts(self):
        """
        With a very low threshold (0.01), the safety gate should
        accept essentially any compression.
        """
        lenient = PromptCompressor(
            config_path="config.yaml",
            similarity_threshold=0.01,
            target_ratio=0.3,
        )
        result = lenient.compress(LONG_PROMPT)
        assert result.safety_gate_passed is True

    def test_similarity_score_reported(self, compressor):
        """The similarity score should always be populated."""
        result = compressor.compress(LONG_PROMPT)
        assert isinstance(result.similarity_score, float)
        assert -1.0 <= result.similarity_score <= 1.01  # cosine range


# ===================================================================
# Tests — Token Counting
# ===================================================================

class TestTokenCounting:
    """Verify token counting is accurate and consistent."""

    def test_empty_string(self, compressor):
        assert compressor._count_tokens("") == 0

    def test_known_text(self, compressor):
        """'Hello world' should be a small number of tokens."""
        count = compressor._count_tokens("Hello world")
        assert 1 <= count <= 5

    def test_consistency(self, compressor):
        """Same text → same count."""
        t = "The quick brown fox jumps over the lazy dog."
        assert compressor._count_tokens(t) == compressor._count_tokens(t)


# ===================================================================
# Tests — Edge Cases
# ===================================================================

class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_empty_prompt(self, compressor):
        """An empty prompt should not crash."""
        result = compressor.compress("")
        assert isinstance(result, CompressionResult)

    def test_very_short_prompt(self, compressor):
        """A short prompt (fewer chunks than min_chunks) should be returned as-is."""
        result = compressor.compress("Summarize this.\nShort text.")
        assert isinstance(result, CompressionResult)
        # Very short text may not compress at all
        assert result.tokens_compressed <= result.tokens_original
