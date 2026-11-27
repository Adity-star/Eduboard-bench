# EduBoard-Bench

An open evaluation benchmark for educational whiteboard video generation.

EduBoard-Bench measures whether text-to-video systems can generate clear,
temporally consistent teaching videos with correct on-screen text, equations,
diagrams, and instructional drawing order.

## Why it matters

Educational video models often fail in ways that general video metrics miss:

- Equations and labels become unreadable.
- Text changes or disappears between frames.
- Diagrams do not match the explanation.
- Drawing happens in an illogical order.
- The final explanation is not pedagogically clear.

## What it evaluates

- Text-rendering accuracy
- Temporal text consistency
- Instruction following
- Diagram presence
- Stroke-order adherence
- Teaching clarity

## Quickstart

```bash
pip install -r requirements.txt
python scripts/create_sample_prompts.py
python scripts/run_benchmark.py --config config/default.yaml
python scripts/evaluate_videos.py --config config/default.yaml
python scripts/build_report.py --config config/default.yaml
```

## Repository structure

See `docs/benchmark_design.md` for the evaluation methodology.

## Status

Initial benchmark design and sample evaluation pipeline.