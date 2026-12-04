# EduBoard-Bench: Evaluation Metrics

All metrics are scored in **[0, 1]** unless noted otherwise.
A metric with status `not_applicable` or `failed` is excluded from the aggregate score.

---

## A. Text Accuracy (`text_accuracy`)

**Module:** `eduboard_bench.evaluation.text_accuracy.calculate_text_accuracy`

**What it measures:**  
Token recall — the fraction of expected text and equation items that appear in at least one frame of the video.

**Inputs:**
- `frame_results: list[dict]` — per-frame dicts with a `recognized_text` key (produced by OCR)
- `expected_text: list[str]` — text items expected to appear on-screen
- `expected_equations: list[str]` — equation items (combined with `expected_text`)
- `similarity_threshold: float` — minimum match threshold (default 0.8)

**Algorithm:**
1. For each expected item, compute `best_similarity(frame_text, item)` across all frames.
2. An item is **matched** if its maximum similarity ≥ `similarity_threshold`.
3. `score = matched_count / total_expected`

**Score range:** [0, 1]. 1.0 = all expected items found. 0.0 = none found.

**Status `not_applicable`:** when `expected_text` and `expected_equations` are both empty.  
**Status `failed`:** when no frame results are available.

**Details returned:** `token_recall`, `mean_max_similarity`, `found_count`, `total_expected`, `threshold`, `items`.

---

## B. Temporal Consistency (`temporal_consistency`)

**Module:** `eduboard_bench.evaluation.temporal_consistency.calculate_temporal_consistency`

**What it measures:**  
Whether text items that should persist on screen remain stable across frames.

**Inputs:**
- `frame_results: list[dict]` — per-frame OCR results
- `expected_text: list[str]` — text expected to persist
- `teaching_format: str` — affects thresholds (`whiteboard` is strictest)
- `stability_persistence_threshold: float` — minimum persistence ratio for stability (default 0.9)

**Algorithm:**
1. For each expected text item, find all frames where it appears (via `contains_span`).
2. Compute *persistence* = `appearances / total_frames`.
3. An item is **stable** when `persistence ≥ stability_persistence_threshold` and there are no large gaps.
4. `overall_temporal_consistency = stable_count / total_expected`

**Score range:** [0, 1].

---

## C. Instruction Following (`instruction_following`)

**Module:** `eduboard_bench.evaluation.instruction_following.calculate_instruction_following`

**What it measures:**  
Fraction of expected teaching steps that are evidenced in any frame of the video.

**Inputs:**
- `expected_steps: list[str]` — ordered list of steps from the prompt annotation
- `recognized_frame_text: list[str]` — one OCR string per frame
- `step_anchors: list[str]` — optional required phrases that act as a multiplier
- `step_threshold: float` — minimum similarity for a step to count as found (default 0.75)

**Algorithm:**
1. For each step, `max_sim = max(best_similarity(frame_text, step) for each frame)`.
2. Step is **found** if `max_sim ≥ step_threshold`.
3. `step_score = found_count / total_steps`
4. If `step_anchors` provided: `final = step_score × (anchors_found / total_anchors)`

**Score range:** [0, 1].

**Status `not_applicable`:** when `expected_steps` is empty.  
**Status `failed`:** when no frames are available.

---

## D. Mathematical Correctness (`mathematical_correctness`)

**Module:** `eduboard_bench.evaluation.mathematical_correctness.evaluate_mathematical_correctness`

**What it measures:**  
Algebraic correctness of equations, and presence of derivation steps.

**Inputs:**
- `frame_results: list[dict]`
- `expected_equations: list[str]`
- `expected_steps: list[str]`
- `similarity_threshold: float` (default 0.85)

**Algorithm:**
1. For each expected equation, attempt algebraic equivalence via SymPy (`check_algebraic_equivalence`). Fall back to string similarity if parsing fails.
2. For each expected step, use `best_similarity` across all frames.
3. `equation_score = algebraically_matched / total_equations`
4. `step_score = steps_found / total_steps`
5. `combined_score = mean(equation_score, step_score)` (using whichever are available)

**Score range:** [0, 1].

**Status `not_applicable`:** when both lists are empty.

---

## G. Stroke Order / Teaching Sequence (`stroke_order`)

**Module:** `eduboard_bench.evaluation.stroke_order.calculate_stroke_order_score`

**What it measures:**  
Whether items appear on-screen in the expected pedagogical sequence.

**Inputs:**
- `expected_draw_order: list[str]`
- `recognized_frame_text: list[str]` — one string per frame
- `draw_evidence: dict[str, str]` — optional supplementary evidence
- `teaching_format: str`

**Algorithm:**
1. For each item in `expected_draw_order`, find the first frame index where it appears.
2. Build the list of first-appearance indices.
3. Compute the **longest increasing subsequence** (LIS) of those indices.
4. `order_score = LIS_length / total_items`
5. `coverage_score = appeared_count / total_items`
6. `final = 0.5 × order_score + 0.5 × coverage_score`

**Score range:** [0, 1]. 1.0 = all items appear in the correct sequence.

**Status `not_applicable`:** when `expected_draw_order` is empty.

---

## Aggregate Score

**Module:** `eduboard_bench.evaluation.aggregate.aggregate_scores`

**What it measures:**  
A single combined benchmark score for one evaluated video.

**Inputs:**
- `metric_results: list[MetricResult]`
- `weights: dict[str, float]` — optional per-metric weights

**Default weights:**
```python
{
    "text_accuracy": 0.20,
    "temporal_consistency": 0.20,
    "instruction_following": 0.20,
    "stroke_order": 0.15,
    "subject_correctness": 0.15,
    "pedagogical_clarity": 0.10,
}
```

**Algorithm:**
- `overall_score` = unweighted mean of all scored metrics.
- `weighted_score` = weighted mean (weights normalised over scored metrics only).
- Metrics with status ≠ `scored` are excluded from both scores.

**Returns:** `AggregateScore` with `overall_score`, `weighted_score`, `scored_count`, `skipped_metrics`.

---

## MetricResult Status Values

| Status | Meaning |
|---|---|
| `scored` | A numeric score in [0, 1] was produced. |
| `not_applicable` | The annotation was absent (e.g. no `expected_steps`). Excluded from aggregate. |
| `insufficient_evidence` | Insufficient data to score reliably. Excluded from aggregate. |
| `failed` | An error occurred during evaluation (e.g. no frames). Excluded from aggregate. |
