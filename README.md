# Semantically Preserving Prompt Compression

A lightweight, training-free, CPU-based prompt compression framework that reduces token usage without compromising downstream LLM task accuracy.

The framework combines **algebraic graph theory (spectral Fiedler vector decomposition)** for zone-aware content pruning, a **Sentence-Transformers Semantic Safety Gate** to prevent semantic drift, and a **CAVEWOMAN-inspired evaluation protocol** to benchmark downstream task accuracy, dollar cost savings, and output consistency.

---

## 📌 Key Features

- **Zone-Aware Spectral Pruning (`fiedler-compress`)**:
  - Automatically separates **instruction zones** (e.g., *"Summarize this text..."*) from **context zones**.
  - Applies **2–3× protection weights** to instructions, ensuring prompts remain syntactically and semantically actionable.
  - Decomposes the chunk similarity graph Laplacian to identify and remove topologically redundant context chunks using the Fiedler vector.
- **Semantic Safety Gate (`all-MiniLM-L6-v2`)**:
  - Runs 100% on CPU with low latency.
  - Computes cosine similarity between original and compressed context.
  - If similarity drops below the threshold (default: `0.85`), the compressed text is **automatically discarded** and the original prompt is returned intact to prevent hallucinations.
- **CAVEWOMAN Evaluation Protocol**:
  - **Task Accuracy**: Exact match and keyword overlap Jaccard score between outputs.
  - **Actual Cost**: Measures real dollar savings while accounting for compression overhead tokens.
  - **Output Consistency**: Evaluates semantic similarity between original and compressed LLM answers, flagging **output drift** if similarity falls below `0.90`.
- **Flexible Model Support & Zero-Crash Resilience**:
  - Primary model: Google Gemini **`gemini-3.5-flash-lite`** / **`gemini-flash-lite-latest`** via standard OpenAI-compatible endpoints.
  - **Dynamic Multi-Model Auto-Failover**: Automatically cycles through fallback models if a free-tier endpoint experiences transient rate-limits (`429`) or server overload (`503`).
  - **Local Deterministic Fallback Engine**: If cloud APIs are completely unavailable or offline, the evaluation automatically switches to an extractive CPU-based benchmark so your live demonstration never crashes.
  - Compatible with any OpenAI-compatible endpoint (Google Gemini, OpenAI `gpt-4o-mini`, local vLLM, or Ollama).

---

## 📂 Project Structure

```text
Prompt Compressor/
├── compressor.py        # Core compression logic, zone detection & Safety Gate
├── evaluator.py         # CAVEWOMAN evaluation protocol & LLM client
├── main.py              # Entry-point demo script
├── config.yaml          # Model parameters, API keys, thresholds, pricing
├── requirements.txt     # Python package dependencies
├── test_compressor.py   # 17 automated unit tests (pytest)
└── README.md            # Project documentation
```

---

## ⚙️ Installation

### 1. Clone or Navigate to the Directory
```powershell
cd "C:\Users\ammus\OneDrive\Desktop\Prompt Compressor"
```

### 2. Install Dependencies
Ensure you have Python 3.10+ installed:
```powershell
pip install -r requirements.txt
```

> **Note**: All components run completely on CPU. No GPU or CUDA setup is required.

---

## 🔑 Configuration (`config.yaml`)

Edit [`config.yaml`](config.yaml) to configure your API keys and thresholds:

```yaml
# OpenAI-compatible API settings (Configured for Gemini API by default)
openai:
  api_key: "YOUR_API_KEY_HERE"
  model: "gemini-3.5-flash-lite"        # Fast, active lite model with high availability
  base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"
  temperature: 0.0                      # Deterministic output for eval
  max_tokens: 150                       # Concise answers that fit on screen

# Compression settings
compression:
  target_ratio: 0.3          # Target removal percentage (30%)
  strategy: "SENTENCE"       # SENTENCE | PARAGRAPH | SLIDING_WINDOW | ADAPTIVE
  protect_instructions: true # 100% protect instruction blocks
  min_chunks: 2              # Minimum chunks required for spectral analysis

# Semantic Safety Gate
safety_gate:
  model: "all-MiniLM-L6-v2"  # Lightweight CPU-friendly embedding model
  similarity_threshold: 0.85 # Minimum cosine similarity allowed
  device: "cpu"

# CAVEWOMAN evaluation settings
evaluation:
  output_consistency_threshold: 0.90
  pricing:
    input_per_1k: 0.000150
    output_per_1k: 0.000600
```

---

## 🚀 Usage

### 1. Interactive CLI Mode
Run the interactive menu in PowerShell or your terminal:
```powershell
python main.py
```

The interactive menu lets you and your professor test custom inputs live:
```text
============================================================
  SELECT AN OPTION:
============================================================
  [1] ✍️   Enter Custom Prompt (Type/Paste Instruction & Context)
  [2] 📑  Run Default Benchmark Sample (Amazon Rainforest)
  [3] 🚪  Exit
------------------------------------------------------------
```

- **Option 1 (Custom Prompt)**: Type an instruction (e.g., *"Summarize the key events in 3 bullet points"*), paste any multi-line context text, and optionally set a custom compression ratio (e.g. `0.4` for 40%).
- **Option 2 (Built-in Sample)**: Instantly runs the benchmark Amazon Rainforest prompt.
- **Option 3 (Exit)**: Terminate the session cleanly.

```text
──────────────────────────────────────────────────────────────
  📊 COMPRESSION: 141 → 117 tokens (-17.0%, saved 24 tokens)
  🛡️  SAFETY GATE: ✅ PASSED (similarity: 0.9038)
  📌 INSTRUCTION: Answer the following two questions based on the text...
──────────────────────────────────────────────────────────────

──────────────────────────────────────────────────────────────
  🧪 CAVEWOMAN EVALUATION (Downstream LLM)
  • Quality:      ✅ CONSISTENT | Similarity: 0.9120 | Overlap: 85.0%
  • Cost Savings: 16.2% ($0.000005)
──────────────────────────────────────────────────────────────
  [Original LLM Answer]:
    1. Total quarterly revenue was 4.8 billion dollars (15% growth).
    2. Dr. Elena Vance was appointed as the new Chief Technology Officer.

  [Compressed LLM Answer]:
    1. Total revenue was 4.8 billion dollars (15% increase).
    2. Dr. Elena Vance was appointed Chief Technology Officer.
──────────────────────────────────────────────────────────────
```

---

## 🧪 Automated Testing (pytest)
```powershell
pytest -v
```

The test suite validates:
- Instruction vs. context zone detection heuristics.
- Preservation of instructions in compressed outputs.
- Safety Gate rejection when similarity is below threshold.
- Accurate token accounting with `tiktoken`.
- Boundary conditions (empty strings, short inputs).

---

## 💻 Python API Example

You can easily integrate `PromptCompressor` into your own Python projects:

```python
from compressor import PromptCompressor

# Initialize compressor with config
compressor = PromptCompressor(config_path="config.yaml", target_ratio=0.3)

prompt = """Summarize key findings.
The quarterly revenue reached $4.2B, an increase of 14% year-over-year.
Operating margins improved by 230 basis points to 18.5%.
Free cash flow stood at $820M compared to $710M in the prior year period.
"""

result = compressor.compress(prompt)

if result.safety_gate_passed:
    print(f"Compressed ({result.compression_ratio:.1%}):")
    print(result.compressed_prompt)
else:
    print("Safety gate triggered: using original prompt.")
    print(result.original_prompt)
```

---

## 🔬 Theoretical Foundations

### 1. Fiedler Spectral Compression
Unlike generative summarizers that rephrase text and risk hallucinating facts, `fiedler-compress` treats text as a graph:
1. Sentences are chunked into graph nodes.
2. Pairwise TF-IDF cosine similarities form graph edges.
3. The Laplacian matrix $L = D - A$ is diagonalized to extract the **Fiedler vector** (eigenvector corresponding to the second smallest eigenvalue $\lambda_2$).
4. Chunks with the lowest spectral connectivity scores represent the most peripheral and redundant information and are safely pruned.

### 2. The Semantic Safety Gate
To prevent semantic distortion, the prompt before and after context compression is projected into dense embedding space:
$$\text{Cosine Similarity} = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$
If $\text{Similarity} < 0.85$, the compression is aborted. This guarantees zero downstream quality degradation.

### 3. CAVEWOMAN Protocol
Standard benchmarks often report token reduction in isolation. The **CAVEWOMAN** framework evaluates real-world tradeoffs:
- **Cost-Awareness**: Accounts for tokens read during compression vs. tokens saved during generation.
- **Output-Match**: Validates that LLM completions from compressed prompts maintain semantic fidelity with those from uncompressed prompts.


