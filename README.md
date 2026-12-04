# EduBoard-Bench

**EduBoard-Bench** is an open, model-agnostic benchmark for evaluating AI-generated educational videos. Version 1.0 covers English-language educational content in mathematics, physics, and English language across primary through undergraduate levels.

## Why it matters

General video-quality metrics miss the failures that matter most in educational videos:

- Equations appear garbled or change between frames.
- The teacher writes steps in the wrong order.
- Diagrams do not match the explanation.
- Key derivation steps are skipped entirely.
- Text that should persist across a lesson flickers in and out.

EduBoard-Bench evaluates these education-specific failure modes directly, using a reproducible pipeline that combines OCR, symbolic algebra checking, and optional LLM judging.

---

## Supported scope (v1.0)

| Dimension | Coverage |
|---|---|
| Language | English only |
| Subjects | Mathematics, Physics, English Language |
| Levels | Primary (grades 1–5), Middle (6–8), Secondary (9–12), Undergraduate |
| Teaching formats | Whiteboard (primary), Animation, Slides, Virtual teacher |
| Total prompts | 30 (dev / validation / test splits) |

---

## Evaluation metrics

| Metric | Module | Score range |
|---|---|---|
| Text accuracy | `evaluation.text_accuracy` | [0, 1] |
| Temporal consistency | `evaluation.temporal_consistency` | [0, 1] |
| Instruction following | `evaluation.instruction_following` | [0, 1] |
| Mathematical correctness | `evaluation.mathematical_correctness` | [0, 1] |
| Stroke / drawing order | `evaluation.stroke_order` | [0, 1] |
| **Aggregate** | `evaluation.aggregate` | [0, 1] |

Full metric definitions — including formulas, inputs, outputs, and failure conditions — are in [`docs/metrics.md`](docs/metrics.md).

---

## Installation

```bash
git clone https://github.com/your-org/eduboard-bench
cd eduboard-bench
pip install -e .              # core dependencies
pip install -e ".[dev]"       # adds pytest
pip install -e ".[llm]"       # adds google-genai for Gemini judging
pip install -e ".[replicate]" # adds Replicate provider
pip install -e ".[generators]" # adds diffusers for real model adapters (CogVideoX, LTX-Video)
```

Requires Python 3.10+ and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on the system.

**GPU users**: See **[GPU Quickstart Guide](docs/gpu_quickstart.md)** for running real video generation models on Colab/Kaggle.

---

## GPU Generation with Real Models (New!)

EduBoard-Bench now supports **real open video generation models** via Hugging Face diffusers:

| Model | VRAM | License | Speed | Quality |
|-------|------|---------|-------|---------|
| **CogVideoX-2B** | ~12GB | Apache 2.0 | Medium | Good |
| **LTX-Video 2B** | ~10GB | Custom* | Fast | Good |

\* Free for entities with <$10M annual revenue

**Quick GPU test** (Colab/Kaggle):

```bash
# Generate 3 videos with CogVideoX-2B
python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b \
    --limit 3 \
    --seed 42

# Resume if interrupted
python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b \
    --limit 10 \
    --resume
```

See **[GPU Quickstart Guide](docs/gpu_quickstart.md)** for full setup, troubleshooting, and model comparison.

---

## Quickstart

### 1. Validate the benchmark prompts

```bash
eduboard-bench validate
```

### 2. Generate test videos (offline dummy generator)

```bash
eduboard-bench generate --provider dummy --limit 5
```

### 3. Evaluate the generated videos

```bash
eduboard-bench evaluate --judge dummy
```

### 4. Build a report from existing OCR outputs

```bash
eduboard-bench report
```

### 5. Run the full pipeline in one command

```bash
eduboard-bench run --provider dummy --limit 5
```

---

## Example prompt

```json
{
  "id": "math_quadratic_formula_001",
  "subject": "mathematics",
  "grade": "class_10",
  "prompt": "Draw a whiteboard teaching the quadratic formula. Write the standard form ax^2 + bx + c = 0, then state the formula, and solve x^2 - 5x + 6 = 0.",
  "expected_text": ["ax^2 + bx + c = 0", "x = 2", "x = 3"],
  "expected_steps": ["Write standard form", "State formula", "Identify a, b, c", "Substitute", "Find roots"],
  "expected_equations": ["x^2 - 5*x + 6 = 0", "x = 2", "x = 3"],
  "expected_draw_order": ["standard form", "formula", "example equation", "substitution", "roots"],
  "split": "dev",
  "track": "v1",
  "difficulty": "intermediate"
}
```

---

## Repository structure

```
eduboard-bench/
├── config/                  # YAML configuration files
├── data/
│   ├── prompts/             # Benchmark prompt JSON files (30 prompts)
│   ├── annotations/         # Ground-truth JSONL annotation files
│   └── human_eval/          # Teacher evaluation rubric
├── docs/                    # Detailed documentation
│   ├── metrics.md           # Full metric specifications
│   ├── dataset.md           # Dataset composition and split design
│   ├── model_adapters.md    # How to add a new video provider
│   └── methodology.md       # End-to-end evaluation methodology
├── scripts/                 # CLI entry points
│   ├── validate_prompt.py
│   ├── run_benchmark.py
│   ├── evaluate_videos.py
│   └── build_report.py
├── src/eduboard_bench/      # Core evaluation library
│   ├── evaluation/          # Per-dimension metric modules
│   ├── generation/          # Video generation providers (legacy)
│   │   └── providers/       # dummy, replicate, runway, kling, pika
│   ├── generators/          # Real model adapters (Phase 1)
│   │   ├── base_adapter.py  # ModelAdapter interface
│   │   ├── cogvideox_adapter.py  # CogVideoX-2B
│   │   └── ltx_video_adapter.py  # LTX-Video 2B
│   ├── human_eval/          # Human evaluation protocol
│   ├── mathematics/         # SymPy algebraic checker
│   ├── media/               # Frame extraction and OCR
│   ├── reporting/           # CSV and Markdown report generation
│   └── utils/               # Text similarity and hashing utilities
├── tests/                   # Unit test suite
└── outputs/                 # Generated videos, frames, OCR, reports
```

---

## Adding a video generation provider

Subclass `BaseVideoGenerator`, implement `generate()`, and register in `generation/registry.py`.
Full guide: [`docs/model_adapters.md`](docs/model_adapters.md).

Providers currently supported: `dummy` (offline), `replicate`.  
Stubs ready for implementation: `runway`, `kling`, `pika`.

---

## Human evaluation

The human evaluation protocol is defined in `src/eduboard_bench/human_eval/`. Teacher evaluators score videos on five dimensions (accuracy, clarity, teaching quality, logical progression, completeness) using a 1–5 scale. The rubric is in [`data/human_eval/rubric.md`](data/human_eval/rubric.md).

Inter-annotator agreement is measured with Cohen's kappa via `human_eval.agreement.cohen_kappa`.

---

## Running the tests

```bash
pytest tests -v
```

All 30 prompts are validated in `tests/test_dataset.py`. Each evaluation module has its own test file.

---

## Citation

If you use EduBoard-Bench in your research, please cite:

```bibtex
@software{eduboard_bench_2026,
  title  = {EduBoard-Bench: An Open Benchmark for AI-Generated Educational Videos},
  year   = {2026},
  url    = {https://github.com/Adity-star/Eduboard-bench.git},
  note   = {Version 1.0}
}
```

---

## License

MIT



Phase 6: Reporting + GIFs ⏱️ 3–4 hours

make_report.py

: generate 

report.md

 with per-model, per-subject, per-language tables + CIs.

Export side-by-side GIFs: 5 worst + 5 best per model, with OCR overlay vs expected text. Use imageio or PIL.

Rewrite README: lead with results table + 2-3 GIFs, method summary, Limitations section (OCR noise, small prompt set, single annotator, compute constraints, dummy vs real clearly marked).

Remove all unverified claims.

Verification: Report generation runs on dummy results. GIF export tested. README passes "honest reporting" check.

Phase 7: Scale Readiness (Light) ⏱️ 2–3 hours

Add --shard i/n flag to split prompts for parallel runs.

Write 

scaling.md

: SLURM batch script template, multi-GPU sharding, result aggregation.

No actual cluster run required.

Verification: Sharding logic tested locally (shard 0/3, 1/3, 2/3 produce disjoint subsets). Scaling doc complete. #