# EduBoard-Bench: Evaluation Methodology

## Scope

EduBoard-Bench v1.0 evaluates **English-language educational videos** in three subjects (mathematics, physics, English language) across four levels (primary, middle, secondary, undergraduate).

Multilingual evaluation, translation quality, and non-English OCR are explicitly excluded from v1. The architecture separates OCR, metric computation, and aggregation so multilingual support can be introduced later without restructuring the pipeline.

---

## Pipeline Overview

```
Prompt file  →  load_prompt_files()  →  PromptRecord list
                                              │
                              PromptRecord.generation_request()
                                              │
                              BaseVideoGenerator.generate()
                                              │
                                         MP4 video
                                              │
                              extract_frames()  (OpenCV, N fps)
                                              │
                                    PNG frame list
                                              │
                              run_ocr_on_frames()  (Tesseract)
                                              │
                              recognized_text per frame
                                              │
                    ┌──────────────────────────────────────┐
                    │                                      │
              text metrics                        judge metrics
     (text_accuracy, temporal,              (instruction_following,
      mathematical_correctness,              stroke_order via
      instruction_following)                 LLM or heuristic)
                    │                                      │
                    └──────────── aggregate_scores() ──────┘
                                              │
                                    AggregateScore + details
                                              │
                              write_csv_report() / write_markdown_report()
```

---

## Step 1: Prompt Loading

Prompts are loaded from JSON files via `load_prompt_files()`. Each prompt is validated against `PromptRecord` (Pydantic v2). Validation enforces:
- English-only (`language = "en"`)
- Subject in the v1 allowlist (`mathematics`, `physics`, `english`)
- Track = `"v1"`
- Minimum prompt length (25 characters)
- Unique IDs within a dataset

The `generation_request()` method strips all ground-truth fields before passing the prompt to a generation model. Ground truth is never sent to the model being evaluated.

---

## Step 2: Video Generation

Providers implement `BaseVideoGenerator.generate(prompt, output_dir) → GenerationResult`. The evaluation pipeline does not care which provider is used: it receives an MP4 path.

The **DummyVideoGenerator** creates synthetic whiteboard-style videos from expected text using OpenCV. It is used for offline pipeline testing and CI.

---

## Step 3: Frame Extraction

`extract_frames(video_path, frames_dir, frame_interval)` extracts one frame every N frames using OpenCV. The default is every 6 frames (~2 seconds at 12 fps).

Frames are saved as PNG files and named `frame_NNNN.png` in a prompt-specific subdirectory.

---

## Step 4: OCR

`run_ocr_on_frames(frames_dir)` applies Tesseract OCR (English language model) to each extracted PNG. Each frame produces a `recognized_text` string.

**Important:** OCR output is noisy. Evaluation metrics use fuzzy string matching (`best_similarity`, `contains_span`) rather than exact string comparison. The `similarity_threshold` (default 0.8) controls the minimum acceptable match score.

The pipeline distinguishes **OCR errors** (garbled characters, missing spaces) from **content errors** (wrong equation, wrong answer). OCR errors show up as reduced similarity scores; content errors show up as zero similarity regardless of threshold.

---

## Step 5: Metric Computation

Each metric module takes frame results and ground-truth annotation as inputs and returns a `MetricResult(name, score, status, details)`.

**Text-based metrics** (text_accuracy, instruction_following, mathematical_correctness, stroke_order) operate on `recognized_text` strings from OCR.

**Temporal consistency** operates on the sequence of frame results to detect items that appear, disappear, and reappear.

**LLM judge metrics** (instruction_following, stroke_order) delegate to a `BaseJudge` implementation. The DummyJudge provides deterministic heuristic scores for offline testing. The GeminiJudge uses the Gemini API for more accurate evaluation.

---

## Step 6: Aggregation

`aggregate_scores(metric_results, weights)` combines all scored metrics into an `AggregateScore`. Metrics with status ≠ `"scored"` are excluded. The aggregate provides both an unweighted mean and a weighted mean using the default weight table in `evaluation/aggregate.py`.

---

## Step 7: Reporting

`write_csv_report()` saves a tidy per-prompt CSV. `write_markdown_report()` generates a human-readable Markdown report with:
- Overall statistics (mean, std, min, max per metric)
- Per-subject and per-level breakdowns
- 95% confidence intervals
- Failure analysis (prompts with text accuracy < 0.5)

---

## Ground Truth Policy

Ground truth is never passed to the generation model. It enters the pipeline only at evaluation time, via annotation files (`data/annotations/`) or directly from `PromptRecord` fields.

Evaluation modules receive ground truth as explicit arguments. They do not load it from disk independently. This makes the pipeline testable with synthetic data without touching the prompt files.

---

## Reproducibility

To reproduce a benchmark run:
1. Use the same prompt files and splits.
2. Use the same provider and model version.
3. Use the same frame extraction interval.
4. Use the same judge provider and model.
5. Use the same `similarity_threshold` and `stability_persistence_threshold` from `config/default.yaml`.

The `sha256_file()` utility in `utils/hashing.py` can be used to verify that generated video files match a known hash.
