# EduBoard-Bench

An open benchmark for evaluating AI-generated educational whiteboard videos.
It measures text accuracy, temporal consistency, teaching sequence, and
mathematical correctness — the failures that standard video metrics miss.

> **Status:** Pipeline fully implemented and validated end-to-end using a
> programmatic dummy generator. Real model (CogVideoX-2B) runs encountered a
> protobuf dependency error on the test GPU and produced no scored videos.
> Every score in this README comes from the dummy generator.
> See [§ Limitations](#limitations).

---

## Results

> ⚠️ All results below are from the **dummy whiteboard generator**, not a real AI
> video model. Instruction following and stroke order are artificially inflated
> because the dummy generator embeds step names literally in the video frames.
> These numbers validate the pipeline — they do not measure AI quality.

| Metric | Mean | 95% CI | n |
|--------|------|--------|---|
| Text Accuracy | 75.0% | [56.7%, 93.3%] | 10 |
| Temporal Consistency | 71.7% | [50.0%, 93.3%] | 10 |
| Instruction Following ⚠️ | 95.0% | [85.0%, 100.0%] | 10 |
| Stroke Order ⚠️ | 95.0% | [85.0%, 100.0%] | 10 |
| Math Correctness | n/a | — | 0 |
| **Aggregate (weighted)** | **86.1%** | **[78.1%, 95.0%]** | **10** |

Full report with per-subject and per-difficulty tables:
→ [`outputs/reports/report.md`](outputs/reports/report.md)

---

## Example output (dummy generator)

Side-by-side: extracted frame + OCR output vs expected text.

**Best** — `english_sentence_structure_001` (aggregate 100%)
![best example](outputs/gifs/dummy-whiteboard-v1/english_sentence_structure_001_best.gif)

**Worst** — `math_linear_equation_001` (aggregate 76.7%, text_accuracy 33%)
![worst example](outputs/gifs/dummy-whiteboard-v1/math_linear_equation_001_worst.gif)

**Failure** — `science_circuit_001` (instruction_following 50%, steps missing)
![failure example](outputs/gifs/dummy-whiteboard-v1/science_circuit_001_worst.gif)

---

## What it measures

Standard video metrics (FVD, PSNR, CLIP similarity) do not catch the specific
failures that make an educational video useless:

| Failure | EduBoard-Bench metric |
|---------|----------------------|
| `2x+3=11` rendered as `2x+3211` | Text accuracy (OCR recall) |
| Equation disappears mid-lesson | Temporal consistency |
| "subtract from both sides" step skipped | Instruction following |
| Answer written before the working | Stroke / drawing order |
| `x = 5` instead of `x = 4` | Math correctness (SymPy) |

---

## Metrics

| Metric | Method | Range |
|--------|--------|-------|
| Text accuracy | Tesseract OCR + token recall (Levenshtein similarity) | [0, 1] |
| Temporal consistency | Persistence of expected text across all frames | [0, 1] |
| Instruction following | Fraction of teaching steps evidenced in OCR | [0, 1] |
| Stroke / drawing order | Longest increasing subsequence of first appearances | [0, 1] |
| Math correctness | SymPy algebraic equivalence + step similarity | [0, 1] |
| **Aggregate** | Weighted mean (text 20%, temporal 20%, instr 20%, stroke 15%, math 15%, pedagogy 10%) | [0, 1] |

---

## Dataset

50 prompts across 3 subjects and 4 difficulty levels, in 3 JSON files.

| File | Subject | Prompts | Difficulty range |
|------|---------|---------|-----------------|
| `data/prompts/maths.json` | Mathematics | 18 | foundational → advanced |
| `data/prompts/english.json` | English | 16 | foundational → advanced |
| `data/prompts/physics.json` | Physics | 16 | easy → advanced |

Splits: 31 dev · 12 validation · 7 test.

Each prompt includes `expected_text`, `expected_steps`, `expected_equations`,
`expected_draw_order`, and `failure_mode_tags`. New in Phase 4: `difficulty:
foundational` level and `failure_mode_tags` on every prompt.

---

## Installation

```bash
git clone https://github.com/Adity-star/Eduboard-bench.git
cd Eduboard-bench
pip install -e .                   # core (cv2, pydantic, pandas, pytesseract)
pip install -e ".[generators]"     # adds diffusers + torch (for real model generation)
pip install -e ".[finetune]"       # adds peft + tensorboard (for LoRA fine-tuning)
```

Requires: Python 3.10+ · [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)

---

## Quick start

### No GPU — full pipeline with dummy generator

```bash
python main.py pipeline --provider dummy --limit 5 --gifs
```

This runs: validate → generate → evaluate → report in one command.

### Manual step-by-step

```bash
# 1. Validate all 50 prompts
python main.py validate

# 2. Generate 5 videos (dummy, no GPU)
python main.py generate --provider dummy --limit 5

# 3. Evaluate
python main.py evaluate --provider dummy

# 4. Report + GIFs
python main.py report --provider dummy --gifs
```

---

## Real model generation (GPU required)

Minimum GPU: **16GB VRAM** (Colab T4, Kaggle P100).

### Fix the protobuf error first (Colab)

```bash
pip install -q --upgrade sentencepiece protobuf
# Restart runtime, then run:
```

### Generate with CogVideoX-2B

```bash
python main.py generate \
    --provider cogvideox-2b \
    --limit 10 \
    --resume \
    --seed 42
```

### Generate with LTX-Video 2B (faster, ~10GB VRAM)

```bash
python main.py generate --provider ltx-video-2b --limit 10 --seed 42
```

### Evaluate real model output

```bash
python main.py evaluate --provider cogvideox-2b
python main.py report   --provider cogvideox-2b --gifs
```

---

## Human annotation

```bash
pip install gradio
python main.py annotate --provider dummy        # local browser
python main.py annotate --provider dummy --share  # public Gradio link (Colab)
```

Saves labels to `data/human_labels.jsonl`. Then compute metric–human correlations:

```bash
python scripts/validate_metrics.py --results outputs/reports/results.json
# → docs/metric_validation.md  (Spearman ρ table with 95% bootstrap CI)
```

---

## Fine-tuning (LoRA, 16GB GPU)

```bash
# 1. Build synthetic ground-truth whiteboard videos
python scripts/build_finetune_set.py          # all 50 prompts
python scripts/build_finetune_set.py --limit 10  # quick test

# 2. Fine-tune CogVideoX-2B with LoRA (200 steps ≈ 90 min on T4)
python scripts/finetune_lora.py --config config/finetune/cogvideox_lora.yaml

# 3. Evaluate the fine-tuned checkpoint
python main.py generate \
    --provider cogvideox-2b \
    --lora-weights outputs/checkpoints/cogvideox_lora/checkpoint-200 \
    --limit 10 --seed 42

# 4. Compare before / after
python scripts/compare_before_after.py \
    --before outputs/reports/results.json \
    --after  outputs/reports/cogvideox-2b/results.json
# → docs/finetuning_results.md
```

> ⚠️ 8GB VRAM is **not sufficient** for CogVideoX-2B LoRA.
> Minimum is 16GB. See [`config/finetune/cogvideox_lora.yaml`](config/finetune/cogvideox_lora.yaml).

---

## Parallel / multi-GPU runs (sharding)

Split the 50 prompts across N GPUs with `--shard I/N`:

```bash
# 3 GPUs in parallel
CUDA_VISIBLE_DEVICES=0 python main.py generate --provider cogvideox-2b --shard 0/3 --resume &
CUDA_VISIBLE_DEVICES=1 python main.py generate --provider cogvideox-2b --shard 1/3 --resume &
CUDA_VISIBLE_DEVICES=2 python main.py generate --provider cogvideox-2b --shard 2/3 --resume &
wait

# Evaluate each shard, then merge
python main.py evaluate --provider cogvideox-2b --shard 0/3
python main.py evaluate --provider cogvideox-2b --shard 1/3
python main.py evaluate --provider cogvideox-2b --shard 2/3

python scripts/aggregate_shards.py \
    --shard-dirs outputs/reports/cogvideox-2b/shard_* \
    --output     outputs/reports/cogvideox-2b/results.json
```

SLURM template: [`docs/scaling.md`](docs/scaling.md)

---

## Repository structure

```
Eduboard-bench/
│
├── main.py                        ← unified entry point (run this)
│
├── data/
│   ├── prompts/
│   │   ├── maths.json             ← 18 math prompts (foundational→advanced)
│   │   ├── english.json           ← 16 English prompts
│   │   └── physics.json           ← 16 physics prompts
│   ├── human_labels.jsonl         ← 10 human annotations (Phase 3)
│   └── finetune/                  ← synthetic training videos
│       ├── metadata.jsonl
│       └── videos/
│
├── config/
│   ├── models/
│   │   ├── cogvideox-2b.yaml      ← CogVideoX-2B inference settings
│   │   └── ltx-video-2b.yaml      ← LTX-Video 2B inference settings
│   └── finetune/
│       └── cogvideox_lora.yaml    ← LoRA training config (rank 32, T4-tuned)
│
├── scripts/
│   ├── run_benchmark.py           ← dummy / API generation
│   ├── run_adapter_benchmark.py   ← CogVideoX / LTX-Video  [--shard]
│   ├── evaluate_videos.py         ← run all 5 metrics       [--shard]
│   ├── make_report.py             ← Markdown report + GIFs
│   ├── annotate.py                ← Gradio human annotation UI
│   ├── validate_prompt.py         ← schema + distribution checks
│   ├── validate_metrics.py        ← Spearman ρ vs human labels
│   ├── build_finetune_set.py      ← synthetic video renderer
│   ├── finetune_lora.py           ← LoRA fine-tuning loop
│   ├── compare_before_after.py    ← before/after Δ table
│   ├── aggregate_shards.py        ← merge shard results.json files
│   └── bootstrap_results.py      ← recompute metrics from OCR cache
│
├── src/eduboard_bench/
│   ├── schemas.py                 ← PromptRecord (failure_mode_tags, difficulty)
│   ├── evaluation/
│   │   ├── text_accuracy.py
│   │   ├── temporal_consistency.py
│   │   ├── instruction_following.py
│   │   ├── stroke_order.py
│   │   ├── mathematical_correctness.py
│   │   └── aggregate.py
│   ├── generators/
│   │   ├── cogvideox_adapter.py   ← CogVideoX-2B via diffusers
│   │   └── ltx_video_adapter.py   ← LTX-Video via diffusers
│   ├── media/
│   │   ├── frames.py              ← frame extraction
│   │   └── ocr.py                 ← Tesseract OCR pipeline
│   └── mathematics/
│       └── sympy_checker.py       ← algebraic equivalence (SymPy, optional)
│
├── outputs/
│   ├── videos/                    ← generated MP4s
│   ├── frames/                    ← extracted PNG frames
│   ├── ocr/                       ← per-video OCR JSON
│   ├── gifs/                      ← side-by-side comparison GIFs
│   └── reports/
│       ├── report.md              ← full benchmark report
│       ├── results.json           ← machine-readable scores
│       ├── full_metrics.csv       ← per-video CSV
│       └── summary.md
│
├── docs/
│   ├── failure_modes.md           ← top-10 failure modes + root causes
│   ├── metric_validation.md       ← Spearman ρ table (Phase 3)
│   ├── finetuning_results.md      ← before/after LoRA comparison
│   ├── gpu_quickstart.md          ← Colab/Kaggle setup guide
│   ├── scaling.md                 ← SLURM template, multi-GPU sharding
│   └── decisions.md               ← Architecture Decision Records
│
└── tests/
    ├── test_shard.py              ← shard logic unit tests ✓
    └── test_generators.py         ← adapter unit tests (GPU-unverified)
```

---

## Limitations

1. **No real model scores yet.** CogVideoX-2B generation failed due to a protobuf
   version mismatch (`sentencepiece` vs runtime). Fix: `pip install --upgrade
   sentencepiece protobuf` then restart the Colab runtime.
   Until then, all scores come from the dummy generator.

2. **OCR noise.** `cv2.putText` renders equations without spacing.
   Tesseract reads `2x+3=11` as `2x+3211`, making `text_accuracy` unreliable
   for mathematical content. The synthetic fine-tuning dataset fixes this
   using PIL with explicit text positioning.

3. **DummyJudge inflation.** The heuristic judge scores instruction-following
   and stroke order near 100% because the dummy generator embeds step names
   in the video frames. These numbers do not generalise to real model output.

4. **Small prompt set.** 50 prompts is too small for narrow CIs.
   Bootstrap CIs on 3–5 observations per cell are illustrative only.

5. **Single annotator.** Human labels (10 videos, Phase 3) come from one
   person. Inter-annotator agreement is not measured.

6. **LoRA fine-tuning unverified.** The fine-tuning script and config are
   written for T4/16GB but have not completed a full run.
   Before/after comparison table has placeholder values for the fine-tuned model.

7. **English only.** No Devanagari video has been generated or OCR-evaluated.
   The Noto Sans Devanagari font (SIL OFL) is set up for the synthetic
   renderer but the full multilingual pipeline is untested.

---

## Metric–human correlations (Phase 3)

| Metric | Human dim | ρ | 95% CI | Interpretation |
|--------|-----------|---|--------|----------------|
| text_accuracy | readable | −0.80 | [−1.00, −0.47] | **Inverted** — OCR tokenisation bug |
| temporal_consistency | stable | −0.76 | [−0.98, −0.44] | **Inverted** — same root cause |
| instruction_following | complete | +0.47 | [0.32, 1.00] | Moderate positive |
| stroke_order | logical | +0.60 | [0.58, 1.00] | Moderate positive |
| mathematical_correctness | complete | n/a | — | SymPy not installed locally |

The negative correlations reveal a real bug: OCR scores 0 on math videos
while humans correctly rate the text readable. Full analysis:
[`docs/metric_validation.md`](docs/metric_validation.md).

---

## Citation

```bibtex
@software{eduboard_bench_2026,
  title  = {EduBoard-Bench: An Open Benchmark for AI-Generated Educational Videos},
  year   = {2026},
  url    = {https://github.com/Adity-star/Eduboard-bench.git},
  note   = {v1.0 — pipeline validated on dummy generator; real model scores pending}
}
```

## License

MIT. Font assets: Noto Sans Devanagari — SIL Open Font License 1.1.
