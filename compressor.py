"""
compressor.py — Semantically Preserving Prompt Compression Engine
=================================================================

Pipeline:
  1. Parse the prompt into instruction zone and context zone.
  2. Run Fiedler spectral compression (via fiedler-compress) on the
     context, with instruction zones protected.
  3. Pass the result through a **Semantic Safety Gate**: if the cosine
     similarity between the original and compressed context drops below
     a configurable threshold (default 0.85), the compression is
     rejected and the original text is returned unchanged.
  4. Return the compressed prompt along with metadata (compression
     ratio, similarity score, tokens saved).

Dependencies:
  - fiedler-compress   (import name: fiedler_optimizer)
  - sentence-transformers  (all-MiniLM-L6-v2 by default, CPU-only)
  - tiktoken  (for accurate token counting)
"""

from __future__ import annotations

import os
import re
import warnings
import logging
from dataclasses import dataclass, field
from typing import Optional

# Suppress Hugging Face / transformers progress bars and logs
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
try:
    import transformers
    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
except Exception:
    pass
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

import numpy as np
import tiktoken
import yaml

# ---------------------------------------------------------------------------
# fiedler-compress — spectral graph-theoretic prompt compression
# The pip package is "fiedler-compress"; the importable module is
# "fiedler_optimizer".  Key API surface:
#   fiedler_optimizer.optimize(text, target_ratio, protect_instructions, ...)
#   -> FiedlerResult  (.compressed, .compression_ratio, .tokens_saved, …)
# ---------------------------------------------------------------------------
from fiedler_optimizer import ChunkingStrategy, optimize as fiedler_optimize

# ---------------------------------------------------------------------------
# sentence-transformers — Semantic Safety Gate
# We use the lightweight all-MiniLM-L6-v2 model on CPU to compute cosine
# similarity between original and compressed text.  If the similarity
# falls below the threshold, compression is REJECTED — this guarantees
# that downstream LLM behaviour stays consistent.
# ---------------------------------------------------------------------------
from sentence_transformers import SentenceTransformer


# ===================================================================
# Data classes
# ===================================================================

@dataclass
class CompressionResult:
    """Holds everything the caller needs after compression."""

    compressed_prompt: str           # The final prompt (compressed or original)
    original_prompt: str             # Unmodified input
    compression_ratio: float         # Fraction of tokens removed (0–1)
    similarity_score: float          # Cosine similarity: original vs compressed
    tokens_original: int             # Token count — original prompt
    tokens_compressed: int           # Token count — compressed prompt
    tokens_saved: int                # tokens_original - tokens_compressed
    safety_gate_passed: bool         # True → compression accepted
    instruction_zone: str            # Extracted instruction text
    context_zone: str                # Extracted context text
    compressed_context: str          # Compressed version of context zone


# ===================================================================
# Main compressor class
# ===================================================================

class PromptCompressor:
    """
    Semantically preserving prompt compressor.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.  If not provided, sensible
        defaults are used.
    similarity_threshold : float, optional
        Override the safety-gate threshold from the config.
    target_ratio : float, optional
        Override the compression target ratio from the config.
    """

    # Regex heuristic to split a prompt into instruction / context.
    # Looks for common instruction delimiters.
    _INSTRUCTION_PATTERNS = [
        r"(?i)^(.*?(?:instruction|task|question|prompt|please|summarize|"
        r"answer|explain|translate|extract|list|describe|analyze|write)"
        r".*?[:\.\n])",
    ]

    def __init__(
        self,
        config_path: str = "config.yaml",
        similarity_threshold: Optional[float] = None,
        target_ratio: Optional[float] = None,
    ):
        # Load configuration -------------------------------------------------
        self._config = self._load_config(config_path)

        comp_cfg = self._config.get("compression", {})
        gate_cfg = self._config.get("safety_gate", {})

        self.target_ratio: float = target_ratio or comp_cfg.get(
            "target_ratio", 0.3
        )
        self.protect_instructions: bool = comp_cfg.get(
            "protect_instructions", True
        )
        self.min_chunks: int = comp_cfg.get("min_chunks", 4)
        self.strategy = getattr(
            ChunkingStrategy, comp_cfg.get("strategy", "ADAPTIVE"), ChunkingStrategy.ADAPTIVE
        )
        self.similarity_threshold: float = (
            similarity_threshold
            if similarity_threshold is not None
            else gate_cfg.get("similarity_threshold", 0.85)
        )

        # Sentence-transformers model (CPU-only) -----------------------------
        st_model_name = gate_cfg.get("model", "all-MiniLM-L6-v2")
        st_device = gate_cfg.get("device", "cpu")
        try:
            self._st_model = SentenceTransformer(
                st_model_name, device=st_device, local_files_only=True
            )
        except Exception:
            self._st_model = SentenceTransformer(st_model_name, device=st_device)

        # Tiktoken encoder for token counting --------------------------------
        # Use cl100k_base which is the encoding for gpt-4o / gpt-4o-mini.
        self._enc = tiktoken.get_encoding("cl100k_base")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compress(
        self,
        prompt: str,
        target_ratio: Optional[float] = None,
        similarity_threshold: Optional[float] = None,
    ) -> CompressionResult:
        """
        Compress *prompt* while preserving semantic meaning.

        Steps:
            1. Split into instruction zone + context zone.
            2. Run Fiedler spectral compression on context.
            3. Apply the Semantic Safety Gate.
            4. Reassemble and return.
        """
        ratio = target_ratio if target_ratio is not None else self.target_ratio
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )

        # Step 1 — Zone detection -------------------------------------------
        instruction_zone, context_zone = self._split_zones(prompt)

        # Step 2 — Fiedler spectral compression on context -------------------
        # protect_instructions=True tells the library to weight instruction-
        # like chunks 2-3× higher, making them much harder to remove.
        result = fiedler_optimize(
            text=context_zone,
            target_ratio=ratio,
            strategy=self.strategy,
            protect_instructions=self.protect_instructions,
            min_chunks=self.min_chunks,
        )
        compressed_context = result.compressed

        # Step 3 — Semantic Safety Gate ------------------------------------
        # The gate ensures we haven't drifted semantically.  We embed both
        # the original and compressed context using sentence-transformers,
        # then compute cosine similarity.  If it drops below the threshold
        # the compression is REJECTED and we return the original.
        similarity = self._compute_similarity(context_zone, compressed_context)
        safety_passed = similarity >= threshold

        if safety_passed:
            final_prompt = self._reassemble(instruction_zone, compressed_context)
        else:
            # Safety gate FAILED — return the original prompt unchanged.
            final_prompt = prompt
            compressed_context = context_zone  # unchanged

        # Step 4 — Token accounting -----------------------------------------
        tok_orig = self._count_tokens(prompt)
        tok_comp = self._count_tokens(final_prompt)

        return CompressionResult(
            compressed_prompt=final_prompt,
            original_prompt=prompt,
            compression_ratio=1.0 - (tok_comp / tok_orig) if tok_orig > 0 else 0.0,
            similarity_score=similarity,
            tokens_original=tok_orig,
            tokens_compressed=tok_comp,
            tokens_saved=tok_orig - tok_comp,
            safety_gate_passed=safety_passed,
            instruction_zone=instruction_zone,
            context_zone=context_zone,
            compressed_context=compressed_context,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_config(path: str) -> dict:
        """Load a YAML config file; return empty dict on failure."""
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return yaml.safe_load(fh) or {}
        except FileNotFoundError:
            return {}

    def _split_zones(self, prompt: str) -> tuple[str, str]:
        """
        Heuristically split *prompt* into (instruction, context).

        Strategy:
          - If separated by double-newline and first block contains instruction keywords,
            treat the entire first block as instruction.
          - Try regex patterns that match common instruction prefixes.
          - Fall back to treating the first line/sentence as instruction.
        """
        # Priority 1: Double-newline separated block with instruction intent
        if "\n\n" in prompt:
            first_block, rest = prompt.split("\n\n", 1)
            first_block_stripped = first_block.strip()
            rest_stripped = rest.strip()
            if first_block_stripped and rest_stripped:
                if re.search(
                    r"(?i)\b(?:instruction|task|questions?|prompt|please|summarize|"
                    r"answers?|explain|translate|extract|list|describe|analyze|write)\b",
                    first_block_stripped,
                ):
                    return first_block_stripped, rest_stripped

        for pattern in self._INSTRUCTION_PATTERNS:
            m = re.match(pattern, prompt, re.DOTALL)
            if m:
                instruction = m.group(1).strip()
                context = prompt[m.end():].strip()
                if context:
                    return instruction, context

        # Fallback: first line = instruction, rest = context
        lines = prompt.split("\n", 1)
        if len(lines) == 2:
            return lines[0].strip(), lines[1].strip()
        return "", prompt

    def _compute_similarity(self, text_a: str, text_b: str) -> float:
        """
        Compute cosine similarity between two texts using the
        sentence-transformers model.

        This is the core of the **Semantic Safety Gate**:
        - Encode both texts into dense 384-dim vectors.
        - Compute cosine similarity ∈ [-1, 1].
        - Values close to 1.0 mean the compression preserved meaning.
        - Values below the threshold mean dangerous semantic drift.
        """
        embeddings = self._st_model.encode(
            [text_a, text_b],
            convert_to_numpy=True,
            normalize_embeddings=True,  # unit vectors → dot = cosine
            show_progress_bar=False,
        )
        # With normalised embeddings, cosine similarity = dot product.
        similarity = float(np.dot(embeddings[0], embeddings[1]))
        return similarity

    def _reassemble(self, instruction: str, context: str) -> str:
        """Rejoin instruction and compressed context into a single prompt."""
        if instruction:
            return f"{instruction}\n\n{context}"
        return context

    def _count_tokens(self, text: str) -> int:
        """Count tokens using the cl100k_base tiktoken encoding."""
        return len(self._enc.encode(text))
