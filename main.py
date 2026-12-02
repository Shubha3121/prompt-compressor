"""
main.py — Interactive Prompt Compression & CAVEWOMAN Evaluation CLI
===================================================================

An interactive, user-driven interface for:
  1. Entering custom prompts (interactive typing or multi-line paste).
  2. Adjusting compression parameters (target ratio, threshold).
  3. Inspecting zone-aware spectral compression and Semantic Safety Gate decisions.
  4. Executing live CAVEWOMAN evaluation against downstream LLM.
"""

from __future__ import annotations

import os
import sys
import warnings
import logging
import textwrap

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

# Enable ANSI escape sequences on Windows
if sys.platform == "win32":
    os.system("")


def B(text: str) -> str:
    """Format text in bold ANSI."""
    return f"\033[1m{text}\033[0m"


import yaml
from compressor import CompressionResult, PromptCompressor
from evaluator import CompressionEvaluator, EvaluationResult


# Built-in sample prompt for quick testing
SAMPLE_PROMPT = textwrap.dedent("""\
    Summarize the following text in two sentences.

    The Amazon rainforest, also known as Amazonia, is a moist broadleaf
    tropical rainforest in the Amazon biome that covers most of the Amazon
    basin of South America. This basin encompasses 7,000,000 km² (2,700,000
    sq mi), of which 5,500,000 km² (2,100,000 sq mi) are covered by the
    rainforest. This region includes territory belonging to nine nations and
    3,344 formally acknowledged indigenous territories. The majority of the
    forest is contained within Brazil, with 60% of the rainforest, followed
    by Peru with 13%, Colombia with 10%, and with minor amounts in Bolivia,
    Ecuador, French Guiana, Guyana, Suriname, and Venezuela. The Amazon
    represents over half of the planet's remaining rainforests, and comprises
    the largest and most biodiverse tract of tropical rainforest in the world,
    with an estimated 390 billion individual trees divided into 16,000 species.

    More than 30 million people of 350 different ethnic groups live in the
    Amazon, which are subdivided into 9 different national political systems
    and 3,344 formally acknowledged indigenous territories. Indigenous peoples
    make up 9% of the total population with 60 of the groups remaining largely
    isolated. The biodiversity of plant species is the highest on Earth with
    some experts estimating that one square kilometre may contain over 75,000
    types of trees and 150,000 species of higher plants. One in ten known
    species in the world lives in the Amazon rainforest. This constitutes the
    largest collection of living plants and animal species in the world.

    The region is home to about 2.5 million insect species, tens of thousands
    of plants, and some 2,000 birds and mammals. To date, at least 40,000
    plant species, 2,200 fishes, 1,294 birds, 427 mammals, 428 amphibians,
    and 378 reptiles have been scientifically classified in the region. One
    in five of all bird species are found in the Amazon rainforest, and one
    in five of the fish species live in Amazonian rivers and streams.
    Scientists have described between 96,660 and 128,843 invertebrate species
    in Brazil alone.
""")


def read_multiline(prompt_header: str) -> str:
    """Read multiple lines from console until the user types 'END' or hits Enter twice."""
    print(prompt_header)
    print("  (Paste or type your text. Type 'END' on a new line or press Enter twice when done):\n")
    lines: list[str] = []
    consecutive_empty = 0

    while True:
        try:
            line = input()
        except EOFError:
            break

        if line.strip() == "END":
            break

        if not line:
            consecutive_empty += 1
            if consecutive_empty >= 2 and lines:
                lines.pop()
                break
        else:
            consecutive_empty = 0

        lines.append(line)

    return "\n".join(lines).strip()


def display_compression_results(res: CompressionResult) -> None:
    """Print compact compression and safety gate metrics."""
    status_str = "✅ PASSED" if res.safety_gate_passed else "⚠️ REJECTED (original kept)"
    print("\n" + "─" * 60)
    print(B(f"  📊 COMPRESSION: {res.tokens_original} → {res.tokens_compressed} tokens "
            f"(-{res.compression_ratio:.1%}, saved {res.tokens_saved} tokens)"))
    print(B(f"  🛡️  SAFETY GATE: {status_str} (similarity: {res.similarity_score:.4f})"))
    if res.instruction_zone:
        inst_preview = res.instruction_zone.replace('\n', ' ').strip()
        if len(inst_preview) > 75:
            inst_preview = inst_preview[:72] + "..."
        print(B(f"  📌 INSTRUCTION: {inst_preview}"))
    print("─" * 60)


def display_evaluation_results(ev: EvaluationResult) -> None:
    """Print clean, concise CAVEWOMAN downstream LLM evaluation metrics."""
    drift_str = "⚠️ DRIFT" if ev.output_drift else "✅ CONSISTENT"
    print("\n" + "─" * 60)
    print(B("  🧪 CAVEWOMAN EVALUATION (Downstream LLM)"))
    print(f"  • Quality:      {drift_str} | Similarity: {ev.output_similarity:.4f} | Overlap: {ev.keyword_overlap:.1%}")
    print(f"  • Cost Savings: {ev.cost_savings_pct:.1f}% (${ev.cost_savings_usd:.6f})")
    print("─" * 60)
    print(B("  [Original LLM Answer]:"))
    for line in ev.original_answer.strip().splitlines():
        if line.strip():
            print(f"    {line.strip()}")
    print(B("\n  [Compressed LLM Answer]:"))
    for line in ev.compressed_answer.strip().splitlines():
        if line.strip():
            print(f"    {line.strip()}")
    print("─" * 60)


def run_pipeline(
    compressor: PromptCompressor,
    evaluator: CompressionEvaluator | None,
    prompt: str,
    target_ratio: float,
) -> None:
    """Execute compression and optional LLM evaluation."""
    if not prompt.strip():
        print("❌ Error: Prompt is empty. Please provide text to compress.")
        return

    print(B("\n⏳ Executing Fiedler spectral compression & Safety Gate check..."))
    res = compressor.compress(prompt, target_ratio=target_ratio)
    display_compression_results(res)

    if evaluator is None:
        print("\n⚠️  LLM evaluation skipped (no valid API key found in config.yaml).")
        return

    run_eval = input(B("\nRun live CAVEWOMAN LLM evaluation with this prompt? (Y/n): ")).strip().lower()
    if run_eval in ("", "y", "yes"):
        print(B("\n⏳ Calling LLM with both Original and Compressed prompts..."))
        try:
            ev = evaluator.evaluate_sample(prompt, target_ratio=target_ratio)
            display_evaluation_results(ev)
        except Exception as exc:
            print(f"❌ Evaluation error: {exc}")


def main() -> None:
    # 1. Initialize compressor silently (no banner or loading bars)
    try:
        compressor = PromptCompressor(config_path="config.yaml")
    except Exception as exc:
        print(f"❌ Failed to initialize compressor: {exc}")
        sys.exit(1)

    # 2. Initialize evaluator silently
    evaluator: CompressionEvaluator | None = None
    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        api_key = cfg.get("openai", {}).get("api_key", "")
        if api_key and not api_key.startswith("YOUR_"):
            evaluator = CompressionEvaluator(config_path="config.yaml", compressor=compressor)
    except Exception:
        pass

    # 3. Clean Startup Banner
    print(B("=" * 64))
    print(B("  🚀 Semantically Preserving Prompt Compression Framework"))
    print(B("     (Spectral Fiedler Engine + Semantic Safety Gate + CAVEWOMAN)"))
    print(B("=" * 64))

    # 4. Interactive User Loop
    while True:
        print("\n" + "=" * 60)
        print(B("  SELECT AN OPTION:"))
        print("=" * 60)
        print(B("  [1] ✍️   Enter Custom Prompt (Type/Paste Instruction & Context)"))
        print(B("  [2] 📑  Run Default Benchmark Sample (Amazon Rainforest)"))
        print(B("  [3] 🚪  Exit"))
        print("-" * 60)

        choice = input(B("Enter choice (1-3): ")).strip()

        if choice == "1":
            print(B("\n--- Custom Prompt Input ---"))
            instruction = input(
                B("Instruction (e.g., 'Answer questions' or press Enter to skip): ")
            ).strip()

            context = read_multiline(B("\nEnter Context Text to Compress:"))
            if not context:
                print("❌ No context provided. Returning to menu.")
                continue

            full_prompt = f"{instruction}\n\n{context}" if instruction else context

            ratio_input = input(
                B(f"\nTarget compression ratio (0.1 to 0.7, default {compressor.target_ratio}): ")
            ).strip()
            try:
                target_ratio = float(ratio_input) if ratio_input else compressor.target_ratio
            except ValueError:
                target_ratio = compressor.target_ratio

            run_pipeline(compressor, evaluator, full_prompt, target_ratio)

        elif choice == "2":
            print(B("\n--- Running Built-in Benchmark Sample ---"))
            run_pipeline(compressor, evaluator, SAMPLE_PROMPT, compressor.target_ratio)

        elif choice == "3":
            print(B("\n👋 Exiting. Goodbye!"))
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
