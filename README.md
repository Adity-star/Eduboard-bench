# EduBoard-Bench

An open benchmark for evaluating AI-generated educational whiteboard videos on
text accuracy, temporal consistency, teaching sequence, and mathematical correctness.

> **Current status:** The benchmark pipeline is complete and tested end-to-end on a
> programmatic dummy generator. Real model (CogVideoX-2B) runs are blocked by a
> protobuf dependency error on the test GPU. All scores below are from the dummy
> generator — they measure the pipeline, not AI model quality. See
> [Limitations](#limitations).

---

## Results (dummy generator — pipeline validation only)

| Metric | Mean | 95% CI | n |
|--------|------|--------|---|
| Text Accuracy | 75.00% | [56.7%, 93.3%] | 10 |
| Temporal Consistency | 71.67% | [50.0%, 93.3%] | 10 |
| Instruction Following | 95.00% | [85.0%, 100.0%] | 10 |
| Stroke Order | 95.00% | [85.0%, 100.0%] | 10 |
| Math Correctness | n/a | — | 0 |
| **Aggregate (weighted)** | **86.08%** | **[78.1%, 95.0%]** | **10** |

**⚠ Instruction following and stroke order are inflated** because the dummy generator
literally embeds step names in the video frames. These numbers do not reflect AI model
capability. See [docs/failure_modes.md](docs/failure_modes.md).

Full report with per-subject and per-difficulty breakdowns:
[outputs/reports/report.md](outputs/reports/report.md)

---

## Example output (dummy generator)

*Left: extracted frame. Right: OCR output vs expected text.*

**Best case — `english_sentence_structure_001`** (aggregate 100%)

![english_sentence_structure_001 best](outputs/gifs/dummy-whiteboard-v1/english_sentence_structure_001_best.gif)

**Worst case — `math_linear_equation_001`** (aggregate 76.7%, text_accuracy 33%)

![math_linear_equation_001 worst](outputs/gifs/dummy-whiteboard-v1/math_linear_equation_001_worst.gif)

**Failure example — `science_circuit_001`** (instruction_following 50%)

![science_circuit_001 worst](outputs/gifs/dummy-whiteboard-v1/science_circuit_001_worst.gif)

---

## What it evaluates

Standard video-quality metrics miss the failures that matter most in educational content:

- Equations rendered garbled or changed between frames
- Teaching steps shown in the wrong order
- Required steps omitted entirely
- Text written then erased mid-lesson (temporal flicker)
- Symbols substituted (`×` → `x`, `²` dropped)

EduBoard-Bench measures these directly using OCR, symbolic algebra checking, and
an optional LLM judge.

---

## Metrics

| Metric | Method | Score |
|--------|--------|-------|
| Text accuracy | Tesseract OCR + token recall | [0, 1] |
| Temporal consistency | Persistence across frames (LIS) | [0, 1] |
| Instruction following | Step keyword recall | [0, 1] |
| Stroke / drawing order | Longest increasing subsequence | [0, 1] |
| Mathematical correctness | SymPy algebraic equivalence | [0, 1] |
| **Aggregate** | Weighted mean | [0, 1] |

Weights: text 20%, temporal 20%, instruction 20%, stroke 15%, math 15%, pedagogy 10%.
Full definitions: [docs/metrics.md](docs/metrics.md).

---

## Dataset

50 prompts across 3 subjects, 4 difficulty levels:

| Subject | n | Difficulty range |
|---------|---|-----------------|
| Mathematics | 18 | foundational → advanced |
| English | 16 | foundational → advanced |
| Physics | 16 | easy → advanced |

Splits: 31 dev / 12 validation / 7 test.

Each prompt has `expected_text`, `expected_steps`, `expected_equations`,
`expected_draw_order`, and `failure_mode_tags`. Schema: [`src/eduboard_bench/schemas.py`](src/eduboard_bench/schemas.py).

---

## Installation

```bash
git clone https://github.com/Adity-star/Eduboard-bench.git
cd Eduboard-bench
pip install -e .
```

**For real model generation** (requires 16GB GPU):
```bash
pip install -e ".[generators]"   # diffusers, accelerate, torch
```

**For fine-tuning** (requires 16GB GPU):
```bash
pip install -e ".[finetune]"     # adds peft, tensorboard
```

Requires Python 3.10+. For OCR: [Tesseract](https://github.com/tesseract-ocr/tesseract).

---

## Quickstart

### Validate prompts

```bash
python scripts/validate_prompt.py
# Loaded 50 prompts. Difficulty: foundational=4, easy=28, intermediate=14, advanced=4
```

### Generate videos (dummy, no GPU)

```bash
python scripts/run_benchmark.py --provider dummy --limit 5
```

### Generate with real models (Colab/Kaggle — 16GB GPU)

```bash
# Fix the protobuf issue first:
pip install -q --upgrade sentencepiece protobuf
# Then restart runtime and run:
python scripts/run_adapter_benchmark.py --model cogvideox-2b --limit 3 --seed 42
```

### Evaluate

```bash
python scripts/evaluate_videos.py \
    --files data/prompts/maths.json \
    --videos-dir outputs/videos \
    --reports-dir outputs/reports
```

### Full report + GIFs

```bash
python scripts/make_report.py --gifs
```

### Human annotation (Gradio UI)

```bash
pip install gradio
python scripts/annotate.py --videos-dir outputs/videos
```

### Metric validation (Spearman ρ vs human labels)

```bash
python scripts/validate_metrics.py --results outputs/reports/results.json
```

---

## Repository structure

```
├── config/
│   ├── models/              # cogvideox-2b.yaml, ltx-video-2b.yaml
│   └── finetune/            # cogvideox_lora.yaml
├── data/
│   ├── prompts/             # maths.json (18), english.json (16), physics.json (16)
│   ├── annotations/         # expected_steps.jsonl, expected_text.jsonl
│   ├── human_labels.jsonl   # 10 self-annotated dummy videos (Phase 3)
│   └── finetune/            # synthetic training videos + metadata.jsonl
├── docs/
│   ├── failure_modes.md     # Top-10 failure modes with root causes
│   ├── metric_validation.md # Spearman ρ table (Phase 3)
│   ├── finetuning_results.md# Before/after LoRA comparison (pending GPU run)
│   ├── gpu_quickstart.md    # Colab/Kaggle setup
│   └── decisions.md         # Architecture Decision Records
├── outputs/
│   ├── videos/              # Generated MP4s
│   ├── frames/              # Extracted PNG frames
│   ├── ocr/                 # Per-video OCR JSON
│   ├── gifs/                # Side-by-side comparison GIFs
│   └── reports/             # report.md, full_metrics.csv, results.json
├── scripts/
│   ├── run_benchmark.py          # Dummy / API generation
│   ├── run_adapter_benchmark.py  # CogVideoX / LTX-Video generation
│   ├── evaluate_videos.py        # Run all 5 metrics
│   ├── make_report.py            # Report + GIF export
│   ├── annotate.py               # Gradio human annotation UI
│   ├── validate_metrics.py       # Spearman ρ vs human labels
│   ├── validate_prompt.py        # Schema + distribution check
│   ├── build_finetune_set.py     # Synthetic training data renderer
│   ├── finetune_lora.py          # LoRA fine-tuning
│   ├── compare_before_after.py   # Before/after Δ table
│   └── bootstrap_results.py     # Recompute metrics from OCR cache
└── src/eduboard_bench/
    ├── evaluation/          # text_accuracy, temporal_consistency, etc.
    ├── generators/          # CogVideoXAdapter, LTXVideoAdapter
    ├── mathematics/         # SymPy algebraic equivalence checker
    ├── media/               # Frame extraction, OCR pipeline
    └── schemas.py           # PromptRecord with failure_mode_tags
```

---

## Limitations

1. **OCR noise.** `cv2.putText` renders equations without proper spacing.
   Tesseract reads `2x+3=11` as `2x+3211`, making `text_accuracy` unreliable
   for mathematical content. This is failure mode FM-1 in
   [docs/failure_modes.md](docs/failure_modes.md). The synthetic training
   dataset (`build_finetune_set.py`) uses PIL with explicit positioning to
   fix this for fine-tuning inputs.

2. **Small prompt set.** 50 prompts is too few for narrow CIs or strong
   inter-subject comparisons. Bootstrap CIs on 3–5 observations are
   illustrative only.

3. **Single annotator.** Human labels (Phase 3, 10 videos) come from one
   annotator. Inter-annotator agreement has not been measured. Correlations
   with automated metrics should be treated as preliminary.

4. **Compute constraints.** CogVideoX-2B generation failed on the available
   GPU due to a protobuf version mismatch (see
   [fix](docs/gpu_quickstart.md#troubleshooting)). No real AI model videos
   have been scored. All pipeline results use the dummy generator.

5. **DummyJudge inflation.** The heuristic judge scores instruction-following
   and stroke order near 100% because the dummy generator embeds step names
   directly in video frames. These scores are meaningless for real model
   evaluation. Use `--judge gemini` for real semantic evaluation.

6. **English only.** No Devanagari video has been generated or OCR-evaluated.
   The Noto Sans Devanagari font is downloaded and licensed (SIL OFL) but
   the full multilingual pipeline is unverified.

7. **LoRA fine-tuning unverified on GPU.** The fine-tuning script and config
   are written for a T4/16GB GPU but have not been run end-to-end. The
   before/after comparison table has placeholder values for the fine-tuned
   model. Minimum VRAM: 16GB. 8GB is not sufficient for CogVideoX-2B LoRA.

---

## Citation

```bibtex
@software{eduboard_bench_2026,
  title  = {EduBoard-Bench: An Open Benchmark for AI-Generated Educational Videos},
  year   = {2026},
  url    = {https://github.com/Adity-star/Eduboard-bench.git},
  note   = {Version 1.0. Pipeline validated on dummy generator only.}
}
```

---

## License

MIT. Font assets: Noto Sans Devanagari — SIL Open Font License 1.1.
