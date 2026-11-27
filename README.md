# EduBoard-Bench

**EduBoard-Bench** is an open evaluation benchmark for educational whiteboard video generation.

It measures whether text-to-video systems can create clear, temporally consistent teaching videos with readable text, correct equations, logical lesson steps, and sensible drawing order.

## Why it matters

General video-quality metrics do not capture the failures that matter most in educational videos:

- Equations become unreadable.
- Text changes or disappears between frames.
- Diagrams do not match the explanation.
- The teacher writes or draws in an illogical order.
- The final explanation is incomplete or confusing.

EduBoard-Bench evaluates these education-specific failure modes directly.

## What it measures

| Metric | Question answered |
|---|---|
| Text-rendering accuracy | Are equations, labels, and explanations readable? |
| Temporal consistency | Do they remain stable across the lesson? |
| Instruction following | Does the video complete the intended teaching steps? |
| Stroke-order score | Does the teacher draw/write in a logical order? |

## How it works

1. Load structured teaching prompts from JSONL.
2. Generate a video for each prompt.
3. Extract selected frames.
4. Run OCR on each frame.
5. Compare recognized text with expected text.
6. Calculate temporal consistency.
7. Use an LLM judge to evaluate lesson steps and drawing order.
8. Export metrics to CSV and Markdown.

## Quickstart

```bash
pip install -r requirements.txt

# Validate benchmark prompts
python scripts/validate_prompts.py

# Generate sample videos
python scripts/run_benchmark.py --limit 10

# Evaluate generated videos
python scripts/evaluate_videos.py --judge dummy
```

## Example prompt

```json
{
  "id": "math_linear_equation_001",
  "subject": "mathematics",
  "grade": "class_8",
  "prompt": "Draw a whiteboard explaining how to solve 2x + 3 = 11.",
  "expected_text": ["2x + 3 = 11", "2x = 8", "x = 4"],
  "expected_steps": [
    "Write the equation",
    "Draw a balance scale",
    "Subtract 3 from both sides",
    "Write 2x = 8",
    "Divide both sides by 2",
    "Write x = 4"
  ],
  "expected_draw_order": [
    "equation",
    "balance scale",
    "subtraction step",
    "division step",
    "solution"
  ]
}
```

## Current status

This repository includes:

- A validated benchmark prompt schema.
- 10 starter educational prompts.
- An offline dummy video generator for pipeline testing.
- Frame extraction and OCR evaluation.
- Temporal-consistency scoring.
- Instruction-following and stroke-order judging.
- CSV and Markdown reporting.

## Repository structure

```text
eduboard-bench/
├── data/               # Prompts and annotations
├── docs/               # Benchmark design and metrics
├── scripts/            # CLI entry points
├── src/eduboard_bench/ # Core evaluation code
├── tests/              # Unit tests
└── outputs/            # Generated videos and reports
```

## Intended use

EduBoard-Bench is designed for:

- Evaluating educational text-to-video models.
- Comparing model checkpoints or fine-tunes.
- Detecting temporal text and stroke-order failures.
- Creating targeted fine-tuning or data-curation datasets from failure cases.

## License

MIT