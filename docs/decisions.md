# Architecture Decision Record (ADR)

This document logs key technical decisions made during EduBoard-Bench development.

---

## ADR-001: Model Selection for Phase 1 (Nov 2024)

**Status**: Accepted  
**Date**: 2024-11-28

### Context

EduBoard-Bench needs to run on free GPU infrastructure (Colab T4 15GB, Kaggle P100 16GB) to be accessible to researchers at Zulense and the broader community. The benchmark evaluates educational whiteboard videos, requiring:

1. Text-to-video generation from educational prompts
2. Memory footprint ≤16GB VRAM
3. Open license (Apache 2.0 or permissive custom)
4. Hugging Face diffusers support for easy integration
5. Reproducible results (deterministic generation)

### Decision

Selected **two models** for Phase 1:

1. **CogVideoX-2B** (THUDM/CogVideoX-2b)
   - VRAM: ~12GB with fp16 + CPU offload
   - License: Apache 2.0
   - Params: 2B
   - Inference steps: 50 (default)
   - Expected time: 2-4 min/video on T4
   
2. **LTX-Video 2B 0.9.8-distilled** (Lightricks/LTX-Video)
   - VRAM: ~10GB with bf16 + CPU offload
   - License: Custom (free for <$10M annual revenue)
   - Params: 2B distilled
   - Inference steps: 15-25 (distilled, faster)
   - Expected time: 1-2 min/video on T4

### Alternatives Considered

| Model | VRAM | License | Why Rejected |
|-------|------|---------|--------------|
| **AnimateDiff** | ~12-13GB | Apache 2.0 | Older architecture, less efficient |
| **CogVideoX-5B** | ~20GB | Apache 2.0 | Exceeds 16GB VRAM limit |
| **HunyuanVideo** | >20GB | Custom | Too large for free GPUs |
| **Wan 2.x** | Unknown | Unknown | Insufficient VRAM documentation |
| **Pika/Runway/Kling** | N/A (API) | Proprietary | Not open, requires API tokens |

### Rationale

- **CogVideoX-2B**: Well-documented Apache 2.0 model, strong community support, good quality
- **LTX-Video**: Fastest inference due to distillation, slightly lower VRAM, permissive license for research use
- **Both fit memory budget**: Verified from HF model cards and community reports
- **Diversity**: Two different architectures provide model comparison data

### Consequences

**Positive**:
- Both models fit free GPU limits
- Fully open-weight implementations
- Reproducible via diffusers pipelines
- Fast enough for iteration (<5 min/video)

**Negative**:
- LTX-Video custom license requires revenue check (acceptable for academic/startup use)
- Quality ceiling lower than larger models (CogVideoX-5B, proprietary APIs)
- English-only generation (multilingual requires future work)

**Neutral**:
- Two models → 2× generation time for full comparison
- May need resolution/frame reduction for some prompts

### Verification

- [x] CogVideoX-2B license confirmed: Apache 2.0 (HF model card)
- [x] LTX-Video license confirmed: Free for <$10M revenue entities (official docs)
- [x] VRAM estimates: 12GB and 10GB respectively (community benchmarks)
- [ ] End-to-end generation test on T4 GPU (pending Colab run)
- [ ] Metric validation on real videos (pending Phase 2)

---

## ADR-002: New Generator Architecture

**Status**: Accepted  
**Date**: 2024-11-28

### Context

Existing `src/eduboard_bench/generation/providers/` structure uses a registry pattern with `BaseVideoGenerator`, but:
- Only `DummyVideoGenerator` works
- Stubs for Replicate/Runway/Kling are incomplete
- No resumable generation
- No deterministic seeding
- No JSONL manifest for metadata

### Decision

Create new `src/eduboard_bench/generators/` package with:

1. **`ModelAdapter` base class** (`base_adapter.py`)
   - Abstract interface for HF diffusers pipelines
   - Memory-efficient loading (fp16/bf16, CPU offload, VAE tiling)
   - Deterministic generation via seed
   - `GenerationManifest` dataclass for JSONL logging
   - Resume logic: skip if video exists in manifest
   
2. **Model-specific adapters**:
   - `CogVideoXAdapter` → wraps `diffusers.CogVideoXPipeline`
   - `LTXVideoAdapter` → wraps `diffusers.LTXPipeline`
   
3. **YAML configs** (`config/models/*.yaml`)
   - Per-model hyperparameters (resolution, frames, steps, guidance)
   - Device and dtype settings
   - Defaults tuned for 16GB VRAM

4. **New runner script** (`scripts/run_adapter_benchmark.py`)
   - `--model {cogvideox-2b,ltx-video-2b}` selector
   - `--resume` flag for interrupted runs
   - `--limit N` for quick tests
   - Progress logging and error capture

### Alternatives Considered

1. **Extend existing `BaseVideoGenerator`**
   - Rejected: Too tightly coupled to provider registry
   - Would need significant refactoring
   
2. **Single unified adapter**
   - Rejected: Different models have different pipeline APIs
   - Cleaner to have model-specific wrappers

3. **SQLite instead of JSONL manifest**
   - Rejected: JSONL simpler for sharing/debugging
   - Easy to `cat manifest.jsonl | jq` for inspection

### Consequences

**Positive**:
- Clean separation: `generation/` (old API providers) vs `generators/` (new diffusers adapters)
- Resumable runs save time/money on Colab
- Reproducible: seed + config → deterministic output
- Error isolation: one failed prompt doesn't abort entire run

**Negative**:
- Duplicate structure (two generator systems coexist)
- Need to migrate existing metrics/evaluation code

**Mitigation**:
- Keep `generation/` for backwards compat (dummy, replicate stubs)
- Phase 3+: unify into single system once new adapters validated

---

## ADR-003: Manifest Schema

**Status**: Accepted  
**Date**: 2024-11-28

### Schema

```python
@dataclass
class GenerationManifest:
    prompt_id: str               # e.g., "maths_fractions_001"
    model: str                   # HF model ID
    seed: int                    # Random seed
    timestamp: str               # ISO 8601 UTC
    params: Dict[str, Any]       # Generation hyperparams
    video_path: str              # Absolute or relative path
    success: bool                # True if generation succeeded
    error: Optional[str]         # Error message if failed
    duration_seconds: Optional[float]  # Wall-clock time
```

### Rationale

- **prompt_id**: Links back to source prompt file
- **model**: Enables multi-model comparison
- **seed**: Required for reproducibility claims
- **timestamp**: Useful for debugging time-based issues
- **params**: Full hyperparameters → reproduce exact run
- **success/error**: Enables failure analysis
- **duration_seconds**: Performance benchmarking

### Format Choice: JSONL

One JSON object per line. Advantages:
- Appendable (no need to rewrite entire file)
- Streamable (can `tail -f` during generation)
- Parseable line-by-line (no need to load entire file)
- Standard format (`jq`, `pandas.read_json(lines=True)`)

---

## ADR-004: License Acceptability

**Status**: Accepted  
**Date**: 2024-11-28

### CogVideoX-2B: Apache 2.0 ✅

Fully permissive. Can be used commercially, modified, redistributed.

### LTX-Video: Custom License ⚠️

**Terms** (from [license page](https://ltx.io/blog/ltx-licensing-explained)):
> If your entity has annual revenue under $10,000,000, counting all subsidiaries, affiliates and companies under common control, you can use LTX-2.x and its derivatives for any purpose without a paid license.

**Zulense context**:
- Indian startup building Z1 model for NIPUN Bharat mission
- Early-stage (likely <$10M revenue)
- Research/benchmark use case

**Decision**: LTX-Video acceptable for this project.

**Disclosure**: Users should verify their own entity's revenue if using LTX-Video in production.

---

## Future ADRs (Pending)

- **ADR-005**: Multilingual OCR strategy (Tesseract vs PaddleOCR vs Surya)
- **ADR-006**: Fine-tuning approach (LoRA vs full fine-tune vs distillation)
- **ADR-007**: Metric validation methodology (human eval, inter-annotator agreement)
- **ADR-008**: Dataset expansion strategy (Hindi/Marathi prompts, subject distribution)

---

## References

- CogVideoX model card: https://huggingface.co/THUDM/CogVideoX-2b
- LTX-Video model card: https://huggingface.co/Lightricks/LTX-Video
- LTX-Video license: https://ltx.io/blog/ltx-licensing-explained
- Diffusers docs: https://huggingface.co/docs/diffusers/
