# EduBoard-Bench Implementation Plan

> Venv: `c:\Users\Administrator\OneDrive\Desktop\Eduboard-bench\edu\`  
> Test command: `edu\Scripts\pytest.exe tests -v --tb=short` (run from project root)  
> Install command: `edu\Scripts\pip.exe install -e .`

---

## Ordering constraints

Items 1–3 fix correctness bugs in existing code — nothing else can depend on broken code.  
Items 4–6 fix and populate data files — evaluation modules (7–11) depend on well-formed data.  
Items 7–11 implement empty evaluation stubs — each depends only on `types.py`, which already works.  
Item 12 adds the SymPy checker that item 13 (mathematical correctness) depends on.  
Item 14 (aggregate) depends on items 7–13 all being complete.  
Items 15–16 (reporting) depend on item 14.  
Item 17 (config loader) depends on the corrected YAML in item 4.  
Item 18 (CLI) depends on items 14–17.  
Items 19–21 (provider stubs, human eval, documentation) are independent of each other and of 7–18.  
Item 22 (pyproject.toml) is independent but should be done early so the venv stays current.  
Items 23–24 (test suite additions) must come after the modules they test.

---

## Implementation Plan

- [ ] 1. **Fix `temporal_consistency.py` — `is_stable` threshold bug**  
      Replace the strict `persistence == 1.0` guard with a configurable threshold.  
      Add `stability_persistence_threshold: float = 0.9` parameter to `calculate_temporal_consistency`.  
      Change line ~74 from:  
      `is_stable = bool(appearances) and longest >= stability_threshold and persistence == 1.0`  
      to:  
      `is_stable = bool(appearances) and longest >= stability_threshold and persistence >= stability_persistence_threshold`  
      Pass `stability_persistence_threshold` through to the internal call site.  
      The existing test `test_stable_text_is_detected` uses a 3-frame clip where persistence is exactly 1.0 — it must still pass. Add one new test `test_stable_text_at_09_persistence` that verifies a clip with one missed frame in ten still counts as stable.  
      **Files:** `src/eduboard_bench/evaluation/temporal_consistency.py`, `tests/test_temporal_consistency.py`  
      **Verify:** `edu\Scripts\pytest.exe tests/test_temporal_consistency.py -v` — all 5 tests pass.

- [ ] 2. **Fix `evaluate_videos.py` — `:.2%` on 0–100 scores**  
      Lines printing `average_instruction_following` and `average_stroke_order` use `:.2%`, which multiplies by 100 again on scores already in the 0–100 range.  
      Change those two `print` calls from `:.2%` to `:.1f` and append `"/100"`.  
      Also check the `summary.md` write block — `average_text_accuracy` and `average_temporal_consistency` use `:.2%` on 0–1 values and are correct; leave them alone.  
      **Files:** `scripts/evaluate_videos.py`  
      **Verify:** Visual inspection — confirm the two changed lines now read `f"{average_instruction_following:.1f}/100"` and `f"{average_stroke_order:.1f}/100"`.  
      Then run `edu\Scripts\pytest.exe tests -v` to confirm no regressions.

- [ ] 3. **Fix `JudgeResult` → `MetricResult` score scale**  
      `JudgeResult.instruction_following_score` and `stroke_order_score` are 0–100.  
      `MetricResult` requires 0–1.  
      In `evaluation/instruction_following.py` (item 7) and `evaluation/stroke_order.py` (item 8), every place a `JudgeResult` score is passed to `scored()` from `types.py`, divide by 100 first.  
      This item records the rule so items 7 and 8 apply it correctly — no source file changes yet.  
      **Files:** _(recorded as constraint for items 7 and 8)_  
      **Verify:** Covered by tests in items 7 and 8.

- [ ] 4. **Fix `config/default.yaml` — wrong prompt file names**  
      The YAML references `math.jsonl`, `science.jsonl`, `english.jsonl` — none of these files exist.  
      The actual files are `maths.json`, and the new files will be `physics.json` and `english_language.json` (see item 5).  
      Rewrite `benchmark.prompt_files` to:  
      ```yaml
      benchmark:
        prompt_files:
          - data/prompts/mathematics.json
          - data/prompts/physics.json
          - data/prompts/english_language.json
      ```  
      Also rewrite `config/models.yaml` with entries for the three supported providers: `dummy`, `gemini`, and the three new stubs (`runway`, `kling`, `pika`). Each entry needs `provider`, `model_name`, and `notes` keys.  
      **Files:** `config/default.yaml`, `config/models.yaml`  
      **Verify:** `edu\Scripts\python.exe -c "import yaml; yaml.safe_load(open('config/default.yaml'))"` — no exception.

- [ ] 5. **Fix `data/prompts/maths.json` — wrong subject field, rename file, add new prompt files**

      **5a. Fix existing maths.json records**  
      Three records in `data/prompts/maths.json` have `"subject": "science"` — the `v1` track only allows `mathematics`, `physics`, `english`. Change them to `"subject": "physics"` and add `"track": "v1"` to all 10 records that are missing it.  
      The `science_water_cycle_001`, `science_photosynthesis_001`, `science_circuit_001` records should also be moved out of `maths.json` since they are physics/science content — keep them in `maths.json` for now with their subjects corrected; they will be superseded by the new prompt files.  
      Rename `data/prompts/maths.json` → `data/prompts/mathematics.json`.

      **5b. Create `data/prompts/physics.json`** with 10 prompts covering: Newton's laws (primary/middle), Ohm's law, optics (reflection/refraction), wave properties, gravitational force, electric circuits, density, pressure in fluids, electromagnetic spectrum, and heat transfer. Each record must include `subject: "physics"`, `track: "v1"`, appropriate `grade`, `level`, `split`, `expected_text`, `expected_steps`, `expected_draw_order`, `duration_seconds`, and `evaluation_focus`.

      **5c. Create `data/prompts/english_language.json`** with 8 prompts covering: subject/verb/object (already exists as `english_sentence_structure_001` — reuse it), verb tenses (already exists as `english_tenses_001`), punctuation rules, parts of speech, active vs. passive voice, figurative language (simile/metaphor), paragraph structure, and reading comprehension strategy. Same required fields as above with `subject: "english"`.

      **5d. Create `data/prompts/mathematics.json`** as the canonical mathematics prompt file with 12 prompts: the 5 existing math prompts from the renamed file (IDs unchanged), plus 7 new ones covering: quadratic equations, Pythagoras' theorem, probability, simultaneous equations, circle geometry, indices/exponents, and ratio/proportion. Remove the 3 physics-subject records that were misplaced in `maths.json`.

      **Files:** `data/prompts/mathematics.json` (new, replaces `maths.json`), `data/prompts/physics.json` (new), `data/prompts/english_language.json` (new)  
      **Verify:** `edu\Scripts\python.exe -c "from eduboard_bench.prompts import load_prompt_files; ds = load_prompt_files(['data/prompts/mathematics.json','data/prompts/physics.json','data/prompts/english_language.json']); print(len(ds.records), 'records loaded')"` — prints `30 records loaded` (12 + 10 + 8) with no validation errors.

- [ ] 6. **Populate annotation files**  
      Populate the three empty JSONL annotation files. Each line is one JSON object keyed by `prompt_id`.

      **`data/annotations/expected_text.jsonl`** — one line per prompt ID listing the `expected_text` array (mirrors the prompt file, provides a lookup table for evaluation modules).  
      Format: `{"prompt_id": "math_linear_equation_001", "expected_text": ["2x + 3 = 11", "2x = 8", "x = 4"]}` — one line for every prompt in all three files.

      **`data/annotations/expected_steps.jsonl`** — same structure, `expected_steps` array per prompt.

      **`data/annotations/stroke_order.jsonl`** — same structure, `expected_draw_order` array per prompt.

      These files are ground-truth mirrors and must stay in sync with the prompt files. Add a note in each file's first comment line (use a wrapper JSON object with a `_comment` key as the first record, or simply document in `docs/dataset.md`) that they are generated from prompt files and should not be edited independently.  
      **Files:** `data/annotations/expected_text.jsonl`, `data/annotations/expected_steps.jsonl`, `data/annotations/stroke_order.jsonl`  
      **Verify:** `edu\Scripts\python.exe -c "import json; lines = [l for l in open('data/annotations/expected_text.jsonl') if l.strip()]; [json.loads(l) for l in lines]; print(len(lines), 'annotation records')"` — no JSON errors.

- [ ] 7. **Implement `evaluation/text_accuracy.py`** (Module A — text rendering accuracy)  
      This module is currently an empty stub. Implement `evaluate_text_accuracy(frame_results, expected_text, similarity_threshold=0.8) -> MetricResult`.

      Logic:
      - For each item in `expected_text`, find the best match across all frames using `best_similarity(frame_text, item)` from `utils/text.py`. Note: `best_similarity` takes `(haystack: str, needle: str)` — iterate over `frame_results` manually, calling `best_similarity(frame["recognized_text"], item)` for each frame, take the max.
      - An item is "matched" if its best similarity ≥ `similarity_threshold`.
      - CER (Character Error Rate) per item = `levenshtein(best_matched_text, canonicalize(item)) / max(len(canonicalize(item)), 1)`.
      - WER (Word Error Rate) = word-level edit distance / expected word count.
      - Overall score = matched_count / len(expected_text), normalized to 0–1.
      - Return `omitted("text_accuracy", "not_applicable", ...)` when `expected_text` is empty.
      - Return `scored("text_accuracy", score, cer=mean_cer, wer=mean_wer, matched=matched_count, total=total)`.
      - Use only `scored()` and `omitted()` from `types.py` — no class methods.
      - No `assert` statements; use `if` guards.

      **Files:** `src/eduboard_bench/evaluation/text_accuracy.py`  
      **Verify:** `edu\Scripts\pytest.exe tests/test_text_accuracy.py -v` — all tests pass (tests written in item 23).

- [ ] 8. **Implement `evaluation/instruction_following.py`** (Module — instruction following)  
      Implement `evaluate_instruction_following(judge_result: JudgeResult, expected_steps: list[str]) -> MetricResult`.

      Logic:
      - If `expected_steps` is empty, return `omitted("instruction_following", "not_applicable", "No expected steps annotated.")`.
      - Score = `judge_result.instruction_following_score / 100.0` (divide by 100 — see item 3 constraint).
      - Clamp to [0, 1].
      - Return `scored("instruction_following", score, completed_steps=judge_result.completed_steps, missing_steps=judge_result.missing_steps)`.

      **Files:** `src/eduboard_bench/evaluation/instruction_following.py`  
      **Verify:** `edu\Scripts\pytest.exe tests/test_instruction_following.py -v` — tests pass (item 23).

- [ ] 9. **Implement `evaluation/stroke_order.py`** (Module G — teaching sequence / stroke order)  
      Implement `evaluate_stroke_order(judge_result: JudgeResult, expected_draw_order: list[str]) -> MetricResult`.

      Logic:
      - If `expected_draw_order` is empty, return `omitted("stroke_order", "not_applicable", "No expected draw order annotated.")`.
      - Score = `judge_result.stroke_order_score / 100.0` (divide by 100 — see item 3 constraint).
      - Additionally compute an order-agreement ratio: count how many items in `judge_result.observed_draw_order` appear in `expected_draw_order` in the correct relative sequence (use the longest common subsequence length / `len(expected_draw_order)`). Weight final score 50% judge score + 50% LCS ratio.
      - Return `scored("stroke_order", score, observed_order=judge_result.observed_draw_order, order_issues=judge_result.order_issues, lcs_ratio=lcs_ratio)`.

      **Files:** `src/eduboard_bench/evaluation/stroke_order.py`  
      **Verify:** `edu\Scripts\pytest.exe tests/test_stroke_order.py -v` — tests pass (item 23).

- [ ] 10. **Implement `evaluation/mathematical_correctness.py`** (Module D — subject-matter correctness for maths)  
       Depends on item 12 (SymPy checker).  
       Implement `evaluate_mathematical_correctness(frame_results, expected_equations: list[str], expected_steps: list[str], similarity_threshold=0.85) -> MetricResult`.

       Logic:
       - For each `expected_equation`, attempt algebraic equivalence via `check_algebraic_equivalence(candidate, expected)` from `mathematics/sympy_checker.py` (item 12). Fall back to `best_similarity` if SymPy parse fails.
       - For each `expected_step`, check presence across frames using `best_similarity`.
       - Equation score = algebraically_matched / total_equations (or `not_applicable` if list is empty).
       - Step score = steps_found / total_steps (or `not_applicable`).
       - Combined score = mean of equation_score and step_score when both are available; whichever is available otherwise.
       - Return `omitted` with status `"not_applicable"` when both lists are empty.
       - Return `scored("mathematical_correctness", combined_score, equation_score=..., step_score=..., unmatched_equations=[...])`.

       **Files:** `src/eduboard_bench/evaluation/mathematical_correctness.py`  
       **Verify:** `edu\Scripts\pytest.exe tests/test_mathematical_correctness.py -v` — tests pass (item 23).

- [ ] 11. **Implement `evaluation/aggregate.py`** (combine per-dimension scores into benchmark aggregate)  
       Depends on items 7–10 all being implemented.  
       Implement `aggregate_scores(metric_results: list[MetricResult]) -> dict`.

       Logic:
       - Only include results with `status == "scored"` and non-None scores.
       - Compute `overall_score` as mean of scored results.
       - Compute `by_metric` dict: `{name: score}` for each scored result.
       - Compute `omitted_metrics`: list of names where status is `"not_applicable"` or `"insufficient_evidence"`.
       - Compute `failed_metrics`: list of names where status is `"failed"`.
       - Return a dict with keys `overall_score`, `scored_count`, `omitted_count`, `failed_count`, `by_metric`, `omitted_metrics`, `failed_metrics`.
       - Return `{"overall_score": None, "scored_count": 0, ...}` when no metrics are scored (never raise).

       **Files:** `src/eduboard_bench/evaluation/aggregate.py`  
       **Verify:** `edu\Scripts\pytest.exe tests/test_aggregate.py -v` — tests pass (item 23).

- [ ] 12. **Implement `src/eduboard_bench/mathematics/sympy_checker.py`** (SymPy algebraic equivalence)  
       Create the `mathematics/` package directory with an `__init__.py`.  
       Implement `check_algebraic_equivalence(candidate: str, reference: str) -> bool`.

       Logic:
       - Parse both strings with `sympy.sympify` inside a `try/except (sympy.SympifyError, Exception)`.
       - If either parse fails, return `False` (do not raise — the caller falls back to text similarity).
       - Equivalence: `sympy.simplify(candidate_expr - reference_expr) == 0` for equations; for equalities (`Eq` objects), check both sides simplify to zero difference.
       - Support common educational notations: `2x` → `2*x` via a pre-processing regex `re.sub(r'(\d)([a-zA-Z])', r'\1*\2', text)` before sympify.
       - Implement `normalize_equation_string(text: str) -> str` as a public helper that applies the same pre-processing (used by test assertions).

       **Files:** `src/eduboard_bench/mathematics/__init__.py`, `src/eduboard_bench/mathematics/sympy_checker.py`  
       **Verify:** `edu\Scripts\pytest.exe tests/test_sympy_checker.py -v` — tests pass (item 23).  
       Prerequisite: SymPy is already installed in the venv (confirmed: `isympy.exe` is present in `edu\Scripts\`).

- [ ] 13. **Implement `config.py`** — YAML config loader  
       The file is currently empty. Implement `load_config(path: str | Path | None = None) -> dict`.

       Logic:
       - Default path: `config/default.yaml` relative to the project root (use `Path(__file__).parent.parent.parent / "config" / "default.yaml"`).
       - Load with `yaml.safe_load`.
       - Merge with `config/models.yaml` if it exists, adding a `models` key.
       - Return the merged dict.
       - Raise `FileNotFoundError` with a clear message if `default.yaml` is missing.
       - No `assert` statements.

       **Files:** `src/eduboard_bench/config.py`  
       **Verify:** `edu\Scripts\python.exe -c "from eduboard_bench.config import load_config; c = load_config(); print(c['project']['name'])"` — prints `eduboard-bench`.

- [ ] 14. **Implement `reporting/metrics_table.py`** and **`reporting/report.py`**  
       Both files are currently empty.

       **`metrics_table.py`**: Implement `build_metrics_table(rows: list[dict]) -> "pd.DataFrame"`.
       - Accept a list of per-prompt result dicts (same shape as `metric_rows` in `evaluate_videos.py`).
       - Return a DataFrame with columns: `prompt_id`, `subject`, `grade`, `level`, `text_accuracy`, `temporal_consistency`, `instruction_following`, `stroke_order`, `mathematical_correctness`, `overall_score`.
       - Missing columns are filled with `None`.
       - Import pandas inside the function body to keep it optional for users who don't need reporting.

       **`report.py`**: Implement `write_csv_report(df: "pd.DataFrame", path: str | Path) -> None` and `write_markdown_report(df: "pd.DataFrame", path: str | Path, title: str = "EduBoard-Bench Results") -> None`.
       - `write_csv_report`: saves with `df.to_csv(path, index=False, encoding="utf-8")`.
       - `write_markdown_report`: writes a header, per-subject summary table, and the full per-prompt table using `df.to_markdown(index=False)`. Include overall means for numeric columns.
       - Both create parent directories if needed.

       **Files:** `src/eduboard_bench/reporting/metrics_table.py`, `src/eduboard_bench/reporting/report.py`  
       **Verify:** `edu\Scripts\pytest.exe tests/test_reporting.py -v` — tests pass (item 23).

- [ ] 15. **Implement `cli.py`** — command-line entry point  
       The file is currently empty. Implement using `argparse` with two sub-commands: `generate` and `evaluate`.

       `generate` sub-command:
       - Args: `--provider` (default `dummy`), `--prompt-files` (nargs=`+`, default from config), `--output-dir` (default `outputs/videos`), `--prompt-ids` (optional filter).
       - Loads prompts via `load_prompt_files`, instantiates provider via `get_generator`, calls `generate()` for each prompt, prints progress.

       `evaluate` sub-command:
       - Args: `--prompt-files`, `--videos-dir`, `--frames-dir`, `--ocr-dir`, `--reports-dir`, `--frame-interval`, `--judge`, `--judge-model`, `--prompt-ids`.
       - Calls `evaluate_video_text` per prompt, collects results, calls `aggregate_scores`, builds and writes reports via `reporting`.

       All imports are absolute (`from eduboard_bench.xxx import yyy`).  
       Entry point is registered in `pyproject.toml` as `eduboard-bench = "eduboard_bench.cli:main"`.

       **Files:** `src/eduboard_bench/cli.py`, `pyproject.toml`  
       **Verify:** `edu\Scripts\python.exe -m eduboard_bench.cli --help` — prints usage without error.

- [ ] 16. **Implement `scripts/build_report.py`**  
       The file is currently empty. Implement as a standalone script that reads existing OCR JSON outputs from `outputs/ocr/` and re-generates CSV and Markdown reports without re-running evaluation.

       Logic:
       - Glob all `*.json` files in `outputs/ocr/`.
       - Parse each file (same structure as `evaluate_video_text` output).
       - Build rows in the `metrics_table` format.
       - Call `write_csv_report` and `write_markdown_report`.
       - Accept `--ocr-dir` and `--reports-dir` CLI arguments.

       **Files:** `scripts/build_report.py`  
       **Verify:** `edu\Scripts\python.exe scripts/build_report.py --help` — prints usage without error.

- [ ] 17. **Add provider stubs: `runway.py`, `kling.py`, `pika.py`**  
       These are generation provider adapters. Each follows the exact pattern of `generation/providers/dummy.py`: subclass `BaseVideoGenerator`, set `provider_name` and `model_name` class attributes, implement `generate()`.

       Since no real API keys exist, the `generate()` method must raise `NotImplementedError` with a message like `"RunwayProvider requires RUNWAY_API_KEY and the runway-ml SDK. See docs/model_adapters.md."` — do not raise `RuntimeError` or silently return a failed result.

       Register all three in `generation/registry.py`'s `GENERATORS` dict: `"runway"`, `"kling"`, `"pika"`.

       **Files:** `src/eduboard_bench/generation/providers/runway.py`, `src/eduboard_bench/generation/providers/kling.py`, `src/eduboard_bench/generation/providers/pika.py`, `src/eduboard_bench/generation/registry.py`  
       **Verify:** `edu\Scripts\python.exe -c "from eduboard_bench.generation.registry import GENERATORS; print(sorted(GENERATORS))"` — prints `['dummy', 'kling', 'pika', 'runway']`.

- [ ] 18. **Create `src/eduboard_bench/human_eval/` package**  
       Create the package with four modules:

       **`protocol.py`**: Define `HumanEvalTask` (Pydantic v2 `BaseModel`) with fields: `prompt_id: str`, `video_path: str`, `evaluator_id: str`, `timestamp: str`. Define `HumanEvalResult` with fields: `task: HumanEvalTask`, `accuracy_score: int` (1–5), `clarity_score: int` (1–5), `teaching_quality_score: int` (1–5), `logical_progression_score: int` (1–5), `completeness_score: int` (1–5), `notes: str = ""`. Add validators that scores are in [1, 5].

       **`rubric.py`**: Define `RUBRIC: dict[str, str]` mapping each score dimension name to its scoring instructions (plain text). This is the machine-readable version of `data/human_eval/rubric.md`.

       **`agreement.py`**: Implement `cohen_kappa(ratings_a: list[int], ratings_b: list[int]) -> float` using the standard formula (do not import `sklearn`; implement directly). Implement `mean_absolute_agreement(ratings_a: list[int], ratings_b: list[int]) -> float`. Both raise `ValueError` if lists have different lengths or are empty.

       **`export.py`**: Implement `export_to_csv(results: list[HumanEvalResult], path: str | Path) -> None` using `csv.DictWriter`. Implement `compute_summary(results: list[HumanEvalResult]) -> dict` returning means per dimension and overall mean.

       Create `__init__.py` exporting: `HumanEvalTask`, `HumanEvalResult`, `RUBRIC`, `cohen_kappa`, `export_to_csv`, `compute_summary`.

       **Files:** `src/eduboard_bench/human_eval/__init__.py`, `src/eduboard_bench/human_eval/protocol.py`, `src/eduboard_bench/human_eval/rubric.py`, `src/eduboard_bench/human_eval/agreement.py`, `src/eduboard_bench/human_eval/export.py`  
       **Verify:** `edu\Scripts\pytest.exe tests/test_human_eval.py -v` — tests pass (item 23).

- [ ] 19. **Update `pyproject.toml`** — add all missing dependencies  
       The current `pyproject.toml` has no `[project.dependencies]` section at all. Add:

       ```toml
       [project]
       dependencies = [
           "pydantic>=2.7",
           "pyyaml>=6.0",
           "pandas>=2.2",
           "tabulate>=0.9",
           "tqdm>=4.66",
           "opencv-python>=4.9",
           "pytesseract>=0.3.10",
           "Pillow>=10.3",
           "sympy>=1.12",
           "google-genai>=0.8",
       ]

       [project.optional-dependencies]
       dev = ["pytest>=8.0", "pytest-cov"]

       [project.scripts]
       eduboard-bench = "eduboard_bench.cli:main"
       ```

       Remove `google-genai` from `requirements.txt` if present and keep `requirements.txt` as the venv-install convenience file (not the authoritative dependency list).  
       **Files:** `pyproject.toml`, `requirements.txt`  
       **Verify:** `edu\Scripts\python.exe -m pip check` — no broken requirements.

- [ ] 20. **Write documentation files**  
       Create four Markdown documentation files. Each must accurately describe the implemented code — no speculation about future features.

       **`docs/metrics.md`**: Document each implemented metric: name, what it measures, formula/method, inputs, outputs, score range, failure conditions. Sections: Text Accuracy (Module A), Temporal Consistency (Module B), Instruction Following, Stroke Order (Module G), Mathematical Correctness (Module D), Aggregate Score. Reference actual function signatures.

       **`docs/dataset.md`**: Document the prompt schema fields (from `schemas.py`), the three prompt files and their counts, the annotation file format, the split strategy (`dev`/`validation`/`test`), the subject/level taxonomy, and the note that annotation files mirror prompt files and must stay synchronized.

       **`docs/model_adapters.md`**: Document how to add a new generation provider: subclass `BaseVideoGenerator`, set class attributes, implement `generate()`, register in `GENERATORS`. Show the dummy provider as the reference implementation. Document the three stub providers (Runway, Kling, Pika) and what SDK/API key each needs.

       **`docs/methodology.md`**: Document the evaluation pipeline end to end: prompt loading → video generation → frame extraction → OCR → per-dimension evaluation → aggregation → reporting. Document the English-only scope, the v1 subject restriction, and the rationale for not treating OCR output as ground truth.

       **Files:** `docs/metrics.md`, `docs/dataset.md`, `docs/model_adapters.md`, `docs/methodology.md`  
       **Verify:** All four files exist and are non-empty: `edu\Scripts\python.exe -c "from pathlib import Path; files=['docs/metrics.md','docs/dataset.md','docs/model_adapters.md','docs/methodology.md']; [print(f, Path(f).stat().st_size) for f in files]"`.

- [ ] 21. **Write `data/human_eval/rubric.md`**  
       Create the `data/human_eval/` directory and the rubric file. The rubric must define 5-point scales for each of the five scoring dimensions in `HumanEvalResult`: Accuracy, Clarity, Teaching Quality, Logical Progression, Completeness. For each dimension, describe what a 1, 3, and 5 looks like in concrete observable terms (e.g., "5 — All equations are correct and legible; no missing steps").  
       **Files:** `data/human_eval/rubric.md`  
       **Verify:** File exists and is ≥ 500 bytes.

- [ ] 22. **Rewrite `README.md`**  
       The current README (not read but known to be mismatched with the implementation). Rewrite to match the actual codebase:  
       - Project overview and research objectives (RQ1–RQ6).  
       - Installation: `pip install -e .[dev]` from the repo root.  
       - Quick start: generate dummy videos with `eduboard-bench generate`, then evaluate with `eduboard-bench evaluate`.  
       - Supported subjects, levels, and formats (v1 scope: mathematics, physics, English; primary/middle/secondary).  
       - Evaluation metrics table (name, module, score range) — reference `docs/metrics.md`.  
       - Adding a new provider — reference `docs/model_adapters.md`.  
       - Citation placeholder.  
       Do not describe features that are not implemented.  
       **Files:** `README.md`  
       **Verify:** File exists and is ≥ 1000 bytes.

- [ ] 23. **Write tests for all new modules**  
       Add test files for every module implemented in items 7–18. Each test file follows the patterns in `tests/test_temporal_consistency.py` and `tests/test_prompts.py`: use `pytest`, no `assert`-free test bodies, use `tmp_path` for file I/O.

       Files to create and minimum test coverage:

       - `tests/test_text_accuracy.py` — `evaluate_text_accuracy`: empty expected_text → not_applicable; perfect match → score 1.0; partial match → score between 0 and 1; no match → score 0.0.
       - `tests/test_instruction_following.py` — `evaluate_instruction_following`: empty steps → not_applicable; full score from judge → 1.0 after /100; partial score.
       - `tests/test_stroke_order.py` — `evaluate_stroke_order`: empty order → not_applicable; perfect order match; reversed order scores lower than correct order.
       - `tests/test_aggregate.py` — `aggregate_scores`: empty list → overall_score None; all scored → overall is mean; mixed scored/omitted/failed → counts correct.
       - `tests/test_sympy_checker.py` — `check_algebraic_equivalence`: `"2*x + 3"` vs `"2x + 3"` → True; `"x = 4"` vs `"x = 5"` → False; garbage input → False (no exception).
       - `tests/test_mathematical_correctness.py` — `evaluate_mathematical_correctness`: empty lists → not_applicable; matched equation → score > 0; no match → score 0.
       - `tests/test_human_eval.py` — `cohen_kappa`: identical ratings → 1.0; `HumanEvalResult` out-of-range score → raises `ValueError`; `export_to_csv` writes parseable CSV.
       - `tests/test_reporting.py` — `build_metrics_table` returns DataFrame with expected columns; `write_markdown_report` creates a file.
       - `tests/test_config.py` — `load_config` returns dict with `project.name == "eduboard-bench"`; missing file raises `FileNotFoundError`.

       **Files:** `tests/test_text_accuracy.py`, `tests/test_instruction_following.py`, `tests/test_stroke_order.py`, `tests/test_aggregate.py`, `tests/test_sympy_checker.py`, `tests/test_mathematical_correctness.py`, `tests/test_human_eval.py`, `tests/test_reporting.py`, `tests/test_config.py`  
       **Verify:** `edu\Scripts\pytest.exe tests -v --tb=short` — all tests pass (the 4 existing + 1 new temporal + all new module tests).

- [ ] 24. **Final integration check**  
       Run the full test suite and the prompt-loading validation to confirm all items are consistent.  
       **Verify:**
       1. `edu\Scripts\pytest.exe tests -v` — zero failures.
       2. `edu\Scripts\python.exe -c "from eduboard_bench.prompts import load_prompt_files; ds = load_prompt_files(['data/prompts/mathematics.json','data/prompts/physics.json','data/prompts/english_language.json']); print(len(ds.records), 'records')"` — 30 records.
       3. `edu\Scripts\python.exe -c "from eduboard_bench.generation.registry import GENERATORS; print(sorted(GENERATORS))"` — `['dummy', 'kling', 'pika', 'runway']`.
       4. `edu\Scripts\python.exe -c "from eduboard_bench.config import load_config; load_config()"` — no exception.

---

## Implementation notes

### `best_similarity` call pattern
`best_similarity` takes `(haystack: str, needle: str)` — both strings. Never pass a list. When searching across frames, loop:
```python
best = max(
    best_similarity(frame["recognized_text"], item)
    for frame in frame_results
)
```

### `MetricResult` construction
Always use module-level helpers from `types.py`:
```python
from eduboard_bench.types import scored, omitted
```
Never call `MetricResult(...)` directly in evaluation code, and never use `.scored()` or `.not_applicable()` as class methods — they do not exist.

### JudgeResult score scale
`JudgeResult.instruction_following_score` and `stroke_order_score` are 0–100. Divide by 100.0 before passing to `scored()`.

### `PromptRecord.model_validate`
Pydantic v2 — always use `.model_validate(raw_dict)`, never `.parse_obj()`.

### No `assert` in production code
Use `if` guards and raise `ValueError` or return an `omitted` result instead of `assert`.

### Absolute imports
All imports within the package must be absolute: `from eduboard_bench.evaluation.types import ...`, not `from ..types import ...`. (Existing code uses relative imports — do not break them, but new code should use absolute imports for clarity.)

> **Correction:** The existing codebase uses relative imports consistently (e.g., `from ..utils.text import canonicalize`). New modules should follow the same relative import style to stay consistent with the existing pattern. The constraint above is from the audit spec; apply it only to test files and scripts, which live outside the package.

### Tesseract path
`media/ocr.py` already handles the Windows path check at module level. No changes needed unless the path changes.

### SymPy availability
`isympy.exe` is present in `edu\Scripts\` confirming SymPy ≥ 1.12 is installed. The checker can use it without installation steps.
