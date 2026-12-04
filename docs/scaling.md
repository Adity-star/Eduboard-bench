# EduBoard-Bench — Scaling Guide

This document explains how to run EduBoard-Bench across multiple GPUs or SLURM
cluster nodes using the `--shard I/N` flag.

---

## Sharding overview

Both `run_adapter_benchmark.py` and `evaluate_videos.py` accept `--shard I/N`.
The flag splits the prompt list using **round-robin assignment**: prompt at index
`k` goes to shard `k % N`. This distributes prompts evenly even when
`len(prompts) % N != 0`.

```
50 prompts, N=3:
  Shard 0/3 → indices 0,3,6,…,48  (17 prompts)
  Shard 1/3 → indices 1,4,7,…,49  (17 prompts)
  Shard 2/3 → indices 2,5,8,…     (16 prompts)
```

Shards are **disjoint and complete**: union of all shards = full prompt set,
no prompt appears in more than one shard.

---

## Multi-GPU run on a single machine

If you have N GPUs (e.g. 4× A100 on a DGX node):

```bash
# Terminal 0
CUDA_VISIBLE_DEVICES=0 python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b --shard 0/4 --resume --seed 42 &

# Terminal 1
CUDA_VISIBLE_DEVICES=1 python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b --shard 1/4 --resume --seed 42 &

# Terminal 2
CUDA_VISIBLE_DEVICES=2 python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b --shard 2/4 --resume --seed 42 &

# Terminal 3
CUDA_VISIBLE_DEVICES=3 python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b --shard 3/4 --resume --seed 42 &

wait  # block until all 4 finish
```

All shards write to the **same manifest** (`outputs/videos/cogvideox-2b/manifest.jsonl`)
and the same video directory, so `--resume` skips any prompts already written
by another shard. The manifest is append-only (one JSON line per video), so
concurrent appends are safe on most POSIX filesystems.

---

## SLURM batch script template

Save as `slurm/run_shard.sh` and submit with `sbatch --array=0-3 slurm/run_shard.sh`.

```bash
#!/bin/bash
#SBATCH --job-name=eduboard
#SBATCH --output=logs/eduboard_%A_%a.out
#SBATCH --error=logs/eduboard_%A_%a.err
#SBATCH --array=0-3                   # 4 shards: change to match --total-shards
#SBATCH --gres=gpu:1                  # 1 GPU per job
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00
#SBATCH --partition=gpu

TOTAL_SHARDS=4                        # must equal (--array upper bound + 1)
SHARD_ID=${SLURM_ARRAY_TASK_ID}

# Activate environment
source /path/to/venv/bin/activate
cd /path/to/Eduboard-bench

echo "Running shard ${SHARD_ID}/${TOTAL_SHARDS}"

python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b \
    --shard "${SHARD_ID}/${TOTAL_SHARDS}" \
    --resume \
    --seed 42 \
    --output-dir outputs/videos/cogvideox-2b

echo "Shard ${SHARD_ID} done."
```

Submit:
```bash
mkdir -p logs
sbatch --array=0-3 slurm/run_shard.sh
```

Monitor:
```bash
squeue --me
tail -f logs/eduboard_<JOBID>_0.out
```

---

## SLURM evaluation script

After all generation shards complete, evaluate in parallel too:

```bash
#!/bin/bash
#SBATCH --job-name=eduboard-eval
#SBATCH --output=logs/eval_%A_%a.out
#SBATCH --array=0-3
#SBATCH --gres=gpu:0                  # Evaluation is CPU-only (Tesseract OCR)
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=2:00:00

TOTAL_SHARDS=4
SHARD_ID=${SLURM_ARRAY_TASK_ID}

source /path/to/venv/bin/activate
cd /path/to/Eduboard-bench

python scripts/evaluate_videos.py \
    --files data/prompts/maths.json data/prompts/english.json data/prompts/physics.json \
    --videos-dir outputs/videos/cogvideox-2b \
    --reports-dir outputs/reports/cogvideox-2b/shard_${SHARD_ID} \
    --shard "${SHARD_ID}/${TOTAL_SHARDS}"
```

---

## Result aggregation

After all evaluation shards complete, merge their `results.json` files:

```bash
python scripts/aggregate_shards.py \
    --shard-dirs outputs/reports/cogvideox-2b/shard_* \
    --output outputs/reports/cogvideox-2b/results.json
```

Then generate the final report:

```bash
python scripts/make_report.py \
    --results outputs/reports/cogvideox-2b/results.json \
    --gifs
```

---

## Shard aggregation script

`scripts/aggregate_shards.py` merges multiple shard `results.json` files:

```python
# Usage: python scripts/aggregate_shards.py \
#            --shard-dirs outputs/reports/cogvideox-2b/shard_* \
#            --output outputs/reports/cogvideox-2b/results.json
import argparse, json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard-dirs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    seen, merged = set(), []
    for d in sorted(args.shard_dirs):
        path = Path(d) / "results.json"
        if not path.exists():
            print(f"  missing: {path}")
            continue
        with open(path) as f:
            records = json.load(f)
        for r in records:
            pid = r["prompt_id"]
            if pid not in seen:
                seen.add(pid)
                merged.append(r)
    merged.sort(key=lambda r: r["prompt_id"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Merged {len(merged)} records → {args.output}")

if __name__ == "__main__":
    main()
```

---

## Scaling numbers (estimated)

| Setup | GPUs | Time for 50 prompts (CogVideoX-2B) |
|-------|------|------------------------------------|
| Single Colab T4 | 1× 15GB | ~4–5 hours |
| 2× T4 (sharded) | 2× 15GB | ~2–2.5 hours |
| 4× A100 40GB | 4× 40GB | ~45–60 minutes |
| 8× A100 | 8× 40GB | ~25–30 minutes |

Estimates assume ~4 min/video at 50 inference steps, 480×720, 49 frames.
Reduce `num_inference_steps` to 30 for ~40% speedup at modest quality cost.

---

## Colab / Kaggle parallelism

Free Colab and Kaggle each provide one GPU session. To simulate parallel runs
across multiple free sessions:

1. Open 3 Colab notebooks, all pointing at the same Google Drive folder
2. Run shard 0/3, 1/3, 2/3 in parallel across the notebooks
3. All write to the same Drive output directory; `--resume` prevents re-work
4. After all complete, run `aggregate_shards.py` in any notebook

This cuts wall-clock time from ~6 hours to ~2 hours for 50 prompts.

---

## Notes

- `--shard` and `--limit` compose: `--limit 20 --shard 0/4` processes the
  first 20 prompts, then takes shard 0 of those 20 (5 prompts).
- `--shard` and `--prompt-ids` compose: `--prompt-ids a b c --shard 0/2`
  takes the even-indexed subset of [a, b, c].
- The manifest is append-only; don't delete it between shard runs.
- Always use the same `--seed` across shards for reproducible results.
