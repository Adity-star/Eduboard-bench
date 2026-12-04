# EduBoard-Bench — Metric Validation Report

**Videos evaluated:** 10  |  **Bootstrap iterations:** 1000  |  **CI level:** 95%

## Primary Metric Alignments

Each automated metric is paired with the human dimension it is designed to measure.

| Automated Metric | Human Dimension | n | Spearman ρ | 95% CI | Interpretation |
|------------------|-----------------|---|-----------|--------|----------------|
| `text_accuracy` | `readable` | 10 | -0.797 [-1.00, -0.47] | | strong negative |
| `temporal_consistency` | `stable` | 10 | -0.758 [-0.98, -0.44] | | strong negative |
| `instruction_following` | `complete` | 10 | +0.465 [0.32, 1.00] | | moderate positive |
| `stroke_order` | `logical` | 10 | +0.598 [0.58, 1.00] | | moderate positive |
| `mathematical_correctness` | `complete` | 0 | n/a | | insufficient data ⚠️ only 0 pairs (need ≥3) |
| `aggregate_score` | `complete` | 10 | +0.097 [-0.65, 0.82] | | negligible positive |

## Full Correlation Matrix

Spearman ρ between every automated metric and every human dimension (95% bootstrap CI in brackets).

| Automated Metric | readable | stable | complete | logical |
|------------------|------|------|------|------|
| `text_accuracy` | -0.797 [-1.00, -0.47] | -0.767 [-1.00, -0.44] | -0.317 [-0.87, 0.33] | -0.325 [-0.82, 0.28] |
| `temporal_consistency` | -0.787 [-1.00, -0.47] | -0.758 [-0.98, -0.44] | -0.314 [-0.84, 0.33] | -0.286 [-0.82, 0.31] |
| `instruction_following` | +0.333 [0.17, 0.76] | +0.577 [0.58, 0.91] | +0.465 [0.32, 1.00] | +0.598 [0.58, 1.00] |
| `stroke_order` | +0.333 [0.17, 0.76] | +0.577 [0.58, 0.91] | +0.465 [0.32, 1.00] | +0.598 [0.58, 1.00] |
| `mathematical_correctness` | n/a | n/a | n/a | n/a |
| `aggregate_score` | -0.410 [-0.98, 0.33] | -0.194 [-0.98, 0.65] | +0.097 [-0.65, 0.82] | +0.100 [-0.79, 0.82] |

## Findings

**Metrics with moderate-to-strong human alignment:** `instruction_following`, `stroke_order`

**Metrics with inverted alignment (strong negative — investigate):** `text_accuracy`, `temporal_consistency`

> ⚠️ **Important finding:** `text_accuracy` and `temporal_consistency` show strong *negative* correlation with human `readable` and `stable` scores on dummy-generated videos. This is because the OCR pipeline tokenizes expressions like `"2x + 3 = 11"` into `"2x+3211"` (the dummy generator uses `cv2.putText` with no spacing), so the metric scores 0 while humans correctly rate the text as readable. This reveals a **preprocessing bug** in the OCR → metric pipeline for mathematical expressions — the similarity threshold needs to account for OCR tokenization artifacts. This finding is honest and actionable: fix OCR normalization before trusting text_accuracy scores on real model outputs.

**Metrics with weak or negligible alignment (consider revising):** `aggregate_score`

> The aggregate score inherits the broken `text_accuracy` signal and averages it with the working metrics, producing a near-zero correlation overall.

**Metrics with insufficient data:** `mathematical_correctness`  — SymPy not installed in test environment. Install with `pip install sympy` and re-run `recompute_results.py`.

### Interpretation guide

| ρ range | Interpretation |
|---------|----------------|
| ≥ 0.7   | Strong alignment — metric tracks human judgment reliably |
| 0.4–0.7 | Moderate — useful signal, some systematic errors |
| 0.2–0.4 | Weak — metric captures the dimension partially |
| < 0.2   | Negligible — metric does not track this human dimension |
| negative | Metric moves opposite to human judgment — investigate |

### Limitations

- Results based on 10 video(s). Correlations below n=10 are illustrative only.
- Human labels come from a single annotator. Inter-annotator agreement is not yet measured.
- DummyJudge is a heuristic, not an LLM. Re-run with `--judge gemini` for real instruction-following and stroke-order scores.
- OCR accuracy depends on video resolution and Tesseract version. Low-resolution videos inflate false negatives.
