# GPU Quickstart: Running EduBoard-Bench on Colab/Kaggle

This guide shows how to run EduBoard-Bench end-to-end on a free GPU (16GB VRAM or less) using real open video generation models.

## Prerequisites

- **GPU**: Free Colab (T4 15GB), Colab Pro (V100/A100), or Kaggle (P100 16GB)
- **Runtime**: ~2-5 minutes per video depending on model and settings
- **Storage**: ~50MB per generated video

## Supported Models (Phase 1)

| Model | VRAM | License | Speed | Quality |
|-------|------|---------|-------|---------|
| **CogVideoX-2B** | ~12GB | Apache 2.0 | Medium | Good |
| **LTX-Video 2B** | ~10GB | Custom* | Fast | Good |

\* LTX-Video license: Free for entities with <$10M annual revenue. See [license](https://huggingface.co/Lightricks/LTX-Video).

---

## Colab Setup (5 minutes)

### 1. Clone and Install

```python
# Clone repository
!git clone https://github.com/YOUR_ORG/eduboard-bench.git
%cd eduboard-bench

# Install dependencies
!pip install -q -e .
!pip install -q diffusers[torch] accelerate transformers

# Verify GPU
import torch
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
```

### 2. Generate Videos (Small Test Run)

```bash
# Generate 3 videos with CogVideoX-2B
!python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b \
    --limit 3 \
    --seed 42

# Output: outputs/videos/cogvideox-2b/manifest.jsonl + *.mp4 files
```

### 3. Resume If Interrupted

```bash
# If Colab disconnects, resume where you left off
!python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b \
    --limit 10 \
    --resume
```

### 4. Evaluate Metrics

```bash
# Run all metrics on generated videos
python scripts/evaluate_videos.py \
    --files data/prompts/mathematics.json \
    --videos-dir outputs/videos/cogvideox-2b \
    --reports-dir outputs/reports/cogvideox-2b
```

Outputs:
- `outputs/reports/cogvideox-2b/summary.md` — human-readable table (5 metrics + aggregate)
- `outputs/reports/cogvideox-2b/full_metrics.csv` — per-video scores
- `outputs/reports/cogvideox-2b/results.json` — full detail including per-frame OCR

### 5. View Results

```bash
cat outputs/reports/cogvideox-2b/summary.md
```

---

## Kaggle Setup (Similar)

Kaggle provides P100 (16GB) GPUs. Use the same commands, but clone in a notebook cell:

```python
!git clone https://github.com/YOUR_ORG/eduboard-bench.git
import os
os.chdir("eduboard-bench")
!pip install -e .
```

---

## Configuration Options

### Fast Prototyping (Lower Quality)

Edit `config/models/cogvideox-2b.yaml`:

```yaml
num_frames: 25           # Down from 49
num_inference_steps: 30  # Down from 50
height: 360              # Down from 480
width: 640               # Down from 720
```

This cuts generation time by ~60% with acceptable quality loss for initial testing.

### Maximum Quality (Slower)

```yaml
num_frames: 49
num_inference_steps: 80
height: 720
width: 1280
```

Expect ~5-8 minutes per video on T4 GPU.

---

## Model Comparison Commands

### Run Both Models on Same Prompts

```bash
# CogVideoX-2B
!python scripts/run_adapter_benchmark.py \
    --model cogvideox-2b \
    --limit 10 \
    --seed 42

# LTX-Video 2B
!python scripts/run_adapter_benchmark.py \
    --model ltx-video-2b \
    --limit 10 \
    --seed 42
```

### Compare Results

```bash
# Evaluate CogVideoX outputs
python scripts/evaluate_videos.py \
    --files data/prompts/mathematics.json \
    --videos-dir outputs/videos/cogvideox-2b \
    --reports-dir outputs/reports/cogvideox-2b

# Evaluate LTX-Video outputs
python scripts/evaluate_videos.py \
    --files data/prompts/mathematics.json \
    --videos-dir outputs/videos/ltx-video-2b \
    --reports-dir outputs/reports/ltx-video-2b

# Reports land at:
#   outputs/reports/cogvideox-2b/summary.md
#   outputs/reports/ltx-video-2b/summary.md
```

---

## Troubleshooting

### Out of Memory (OOM)

**Symptoms**: `RuntimeError: CUDA out of memory`

**Solutions**:
1. Enable CPU offload (already default in configs)
2. Reduce resolution:
   ```yaml
   height: 360
   width: 640
   ```
3. Reduce frames:
   ```yaml
   num_frames: 25  # CogVideoX
   num_frames: 49  # LTX-Video (must be 8n+1)
   ```
4. Use `--cleanup-after-each` flag (slower but safer):
   ```bash
   !python scripts/run_adapter_benchmark.py \
       --model cogvideox-2b \
       --limit 10 \
       --cleanup-after-each
   ```

### Slow Generation

- **Expected**: 2-5 min per video on T4 GPU
- **Faster**: Use `ltx-video-2b` (10-15 inference steps vs 50 for CogVideoX)
- **Adjust**: Lower `num_inference_steps` in config (quality tradeoff)

### ImportError: diffusers

```bash
!pip install -q diffusers[torch]>=0.30.0 accelerate transformers
```

### Model Download Fails

Colab may block large downloads. Use Hugging Face Hub credentials:

```python
from huggingface_hub import login
login()  # Enter your HF token
```

---

## Manifest Format

Each generation is recorded in `outputs/videos/{model}/manifest.jsonl`:

```json
{
  "prompt_id": "maths_fractions_addition_001",
  "model": "THUDM/CogVideoX-2b",
  "seed": 42,
  "timestamp": "2024-11-28T10:30:00Z",
  "params": {
    "num_frames": 49,
    "height": 480,
    "width": 720,
    "num_inference_steps": 50,
    "guidance_scale": 6.0
  },
  "video_path": "outputs/videos/cogvideox-2b/maths_fractions_addition_001.mp4",
  "success": true,
  "error": null,
  "duration_seconds": 145.3
}
```

This ensures **full reproducibility** from config + seed.

---

## Next Steps

1. **Validate metrics**: Check if OCR, temporal consistency, etc. produce reasonable scores
2. **Expand dataset**: Add more prompts (currently 30 → target 50+)
3. **Fine-tuning**: Compare base model vs fine-tuned on educational videos
4. **Multilingual**: Add Hindi/Marathi prompts and Devanagari OCR support

---

## Citation

If you use EduBoard-Bench, please cite:

```bibtex
@software{eduboard_bench_2024,
  title={EduBoard-Bench: Evaluating AI-Generated Educational Whiteboard Videos},
  author={Zulense},
  year={2024},
  url={https://github.com/YOUR_ORG/eduboard-bench}
}
```
