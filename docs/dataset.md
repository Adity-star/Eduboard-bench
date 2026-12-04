# EduBoard-Bench Dataset

## Overview

The v1.0 benchmark dataset contains **30 structured prompts** across three subjects, four educational levels, and three difficulty tiers. All prompts are in English only.

---

## Subject Coverage

| Subject | File | Count |
|---|---|---|
| Mathematics | `data/prompts/mathematics.json` | 12 |
| Physics | `data/prompts/physics.json` | 10 |
| English Language | `data/prompts/english_language.json` | 8 |
| **Total** | | **30** |

---

## Level Distribution

| Level | Grade range |
|---|---|
| Primary | class_1 – class_5 |
| Middle | class_6 – class_8 |
| Secondary | class_9 – class_12 |
| Undergraduate | undergraduate |

Levels are inferred from the `grade` field via `schemas.infer_level()`.

---

## Split Strategy

| Split | Approximate share | Purpose |
|---|---|---|
| `dev` | ~70% | Development and debugging |
| `validation` | ~15% | Hyperparameter and threshold tuning |
| `test` | ~15% | Final held-out benchmark evaluation |

The test set must not be used during metric calibration, threshold tuning, or model selection.

---

## Prompt Schema

Each prompt is a JSON object validated against `PromptRecord` (see `schemas.py`).

**Required fields:**

| Field | Type | Description |
|---|---|---|
| `id` | str | Unique snake_case identifier |
| `subject` | str | `mathematics`, `physics`, or `english` (v1) |
| `grade` | str | Grade label (e.g. `class_8`, `undergraduate`) |
| `prompt` | str | The instruction sent to the video generation model (≥ 25 chars) |
| `expected_text` | list[str] | Text items expected to appear on screen |
| `expected_steps` | list[str] | Ordered teaching steps |
| `expected_draw_order` | list[str] | Expected sequence in which items are drawn |
| `track` | str | Must be `v1` for all benchmark prompts |
| `split` | str | `dev`, `validation`, or `test` |

**Optional fields (commonly used):**

| Field | Type | Description |
|---|---|---|
| `expected_equations` | list[str] | Equation strings for algebraic verification |
| `evaluation_focus` | list[str] | Which metric dimensions to prioritise |
| `difficulty` | str | `easy`, `intermediate`, or `advanced` |
| `task_type` | str | `conceptual`, `step_by_step`, or `diagram_heavy` |
| `duration_seconds` | int | Target video length in seconds |
| `teaching_format` | str | `whiteboard`, `animation`, `slides`, or `virtual_teacher` |

---

## Annotation Files

The annotation files in `data/annotations/` mirror the prompt files. They provide fast lookups for evaluation modules without loading the full prompt JSON.

| File | Key | Content |
|---|---|---|
| `expected_text.jsonl` | `expected_text` | List of expected on-screen text items |
| `expected_steps.jsonl` | `steps` | Ordered list of expected teaching steps |
| `stroke_order.jsonl` | `draw_order` | Expected draw/write sequence |

Format: one JSON object per line, keyed by `prompt_id`.

**Important:** Annotation files are generated from the prompt files and must stay in sync with them. If you update a prompt, update the corresponding annotation entry. The test `test_dataset.py::test_annotation_files_are_consistent` enforces this automatically.

---

## Anti-Contamination Measures

1. **Subject restriction:** v1 models are evaluated on subjects seen during training, but prompts are designed to test application and reasoning, not memorisation.
2. **Hidden test split:** The `test` split is used only for final evaluation. It must not influence any decisions made during development.
3. **No prompt leakage:** The `generation_request()` method on `PromptRecord` strips all ground-truth fields before passing the prompt to a generation model.
4. **ID-based lookup:** Evaluation modules receive ground truth by `prompt_id` from annotation files, not from the generation input.

---

## Extending the Dataset

To add new prompts:

1. Add records to the appropriate JSON file (or create a new file for a new subject).
2. Assign a unique `id`, set `track = "v1"`, and choose `split` deliberately.
3. Validate: `python scripts/validate_prompt.py --files data/prompts/<file>.json`
4. Update the three annotation JSONL files with matching entries.
5. Run `pytest tests/test_dataset.py` to confirm consistency.
