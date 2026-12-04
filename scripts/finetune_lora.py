"""
LoRA fine-tuning script for CogVideoX-2B on the EduBoard-Bench synthetic dataset.

Requirements:
    pip install peft>=0.11 diffusers[torch]>=0.30 accelerate transformers
    pip install tensorboard  # for logging

Min GPU: 16GB VRAM (T4, V100, 4080). CogVideoX-2B LoRA does not fit 8GB.
See config/finetune/cogvideox_lora.yaml for all settings.

Usage (Colab):
    # 1. Build the synthetic dataset first:
    !python scripts/build_finetune_set.py

    # 2. Run fine-tuning:
    !python scripts/finetune_lora.py --config config/finetune/cogvideox_lora.yaml

    # 3. Run benchmark on the LoRA checkpoint:
    !python scripts/run_adapter_benchmark.py \\
        --model cogvideox-2b \\
        --lora-weights outputs/checkpoints/cogvideox_lora/checkpoint-200 \\
        --output-dir outputs/videos/cogvideox-2b-lora \\
        --limit 10 --seed 42

References:
    Official CogVideo fine-tuning: https://github.com/zai-org/CogVideo/blob/main/finetune/README.md
    PEFT docs: https://huggingface.co/docs/peft/main/en/index
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import torch
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class FinetuneDataset(torch.utils.data.Dataset):
    """
    Loads synthetic whiteboard videos from metadata.jsonl.
    Returns (pixel_values, caption) tensors.
    """

    def __init__(
        self,
        metadata_path: str,
        num_frames: int = 25,
        height: int = 480,
        width: int = 720,
        fps: int = 8,
    ):
        self.records = []
        with open(metadata_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.fps = fps

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        import cv2
        import numpy as np

        rec = self.records[idx]
        video_path = rec["video_path"]
        caption = rec["caption"]

        cap = cv2.VideoCapture(video_path)
        frames = []
        while len(frames) < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (self.width, self.height))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()

        # Pad or truncate to num_frames
        while len(frames) < self.num_frames:
            frames.append(frames[-1] if frames else np.zeros((self.height, self.width, 3), dtype=np.uint8))
        frames = frames[:self.num_frames]

        # (T, H, W, C) -> (C, T, H, W), normalise to [-1, 1]
        pixel_values = np.stack(frames, axis=0).astype(np.float32)
        pixel_values = pixel_values / 127.5 - 1.0
        pixel_values = torch.from_numpy(pixel_values).permute(3, 0, 1, 2)

        return {"pixel_values": pixel_values, "caption": caption}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(config: dict) -> None:
    """Main training loop — LoRA on CogVideoX-2B transformer blocks."""

    # --- Imports (deferred to avoid failing on import if GPU not available) ---
    try:
        from diffusers import CogVideoXPipeline
        from peft import LoraConfig, get_peft_model
        from transformers import AutoTokenizer
        import accelerate
    except ImportError as e:
        logger.error(
            f"Missing dependency: {e}\n"
            "Install: pip install peft diffusers[torch] accelerate transformers"
        )
        sys.exit(1)

    from accelerate import Accelerator
    from accelerate.utils import set_seed

    set_seed(config.get("seed", 42))

    accelerator = Accelerator(
        mixed_precision=config.get("mixed_precision", "fp16"),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        log_with=config.get("report_to", "tensorboard"),
        project_dir=config["output_dir"],
    )

    logger.info(f"Device: {accelerator.device}")
    logger.info(f"Mixed precision: {accelerator.mixed_precision}")

    # --- Load pipeline ---
    logger.info(f"Loading {config['model_id']}...")
    dtype = torch.float16 if config.get("model_dtype", "fp16") == "fp16" else torch.bfloat16

    pipe = CogVideoXPipeline.from_pretrained(
        config["model_id"],
        torch_dtype=dtype,
    )

    if config.get("enable_vae_slicing"):
        pipe.vae.enable_slicing()
    if config.get("enable_vae_tiling"):
        pipe.vae.enable_tiling()

    # Freeze everything except transformer
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)

    transformer = pipe.transformer

    # --- Apply LoRA ---
    lora_config = LoraConfig(
        r=config.get("lora_rank", 32),
        lora_alpha=config.get("lora_alpha", 32),
        target_modules=config.get("target_modules", ["to_q", "to_k", "to_v", "to_out.0"]),
        lora_dropout=config.get("lora_dropout", 0.05),
        bias="none",
    )
    transformer = get_peft_model(transformer, lora_config)
    transformer.print_trainable_parameters()

    if config.get("gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    # --- Dataset ---
    dataset = FinetuneDataset(
        metadata_path=config["dataset_path"],
        num_frames=config.get("num_frames", 25),
        height=config.get("height", 480),
        width=config.get("width", 720),
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.get("train_batch_size", 1),
        shuffle=True,
        num_workers=config.get("dataloader_num_workers", 2),
    )

    # --- Optimiser ---
    optimizer = torch.optim.AdamW(
        transformer.parameters(),
        lr=config.get("learning_rate", 2e-4),
    )

    from diffusers.optimization import get_scheduler
    lr_scheduler = get_scheduler(
        config.get("lr_scheduler", "cosine"),
        optimizer=optimizer,
        num_warmup_steps=config.get("lr_warmup_steps", 20),
        num_training_steps=config.get("num_train_steps", 200),
    )

    transformer, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, dataloader, lr_scheduler
    )

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    num_train_steps = config.get("num_train_steps", 200)
    save_steps = config.get("save_steps", 50)
    logging_steps = config.get("logging_steps", 10)

    logger.info(f"Training for {num_train_steps} steps...")
    accelerator.init_trackers("cogvideox_lora", config=config)

    transformer.train()

    while global_step < num_train_steps:
        for batch in dataloader:
            with accelerator.accumulate(transformer):
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=dtype)
                captions = batch["caption"]

                # Encode text
                text_inputs = pipe.tokenizer(
                    captions,
                    padding="max_length",
                    truncation=True,
                    max_length=pipe.tokenizer.model_max_length,
                    return_tensors="pt",
                )
                text_input_ids = text_inputs.input_ids.to(accelerator.device)
                encoder_hidden_states = pipe.text_encoder(text_input_ids)[0]

                # Encode video through VAE
                with torch.no_grad():
                    # (B, C, T, H, W) → latents
                    latents = pipe.vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * pipe.vae.config.scaling_factor

                # Sample noise and timestep
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, pipe.scheduler.config.num_train_timesteps,
                    (latents.shape[0],), device=accelerator.device
                ).long()
                noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)

                # Forward through transformer
                model_pred = transformer(
                    hidden_states=noisy_latents,
                    encoder_hidden_states=encoder_hidden_states,
                    timestep=timesteps,
                ).sample

                # Diffusion loss
                loss = torch.nn.functional.mse_loss(
                    model_pred.float(), noise.float(), reduction="mean"
                )

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(transformer.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            global_step += 1

            if global_step % logging_steps == 0:
                logs = {
                    "loss": loss.detach().item(),
                    "lr": lr_scheduler.get_last_lr()[0],
                    "step": global_step,
                }
                accelerator.log(logs, step=global_step)
                logger.info(
                    f"step {global_step}/{num_train_steps}  "
                    f"loss={logs['loss']:.4f}  lr={logs['lr']:.2e}"
                )

            if global_step % save_steps == 0:
                ckpt_dir = output_dir / f"checkpoint-{global_step}"
                accelerator.unwrap_model(transformer).save_pretrained(ckpt_dir)
                logger.info(f"Saved checkpoint: {ckpt_dir}")

            if global_step >= num_train_steps:
                break

    # --- Save final LoRA weights ---
    final_dir = output_dir / f"checkpoint-{global_step}"
    accelerator.unwrap_model(transformer).save_pretrained(final_dir)
    logger.info(f"Training complete. Final checkpoint: {final_dir}")
    accelerator.end_training()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="LoRA fine-tune CogVideoX-2B on synthetic whiteboard videos."
    )
    parser.add_argument(
        "--config",
        default="config/finetune/cogvideox_lora.yaml",
        help="Path to YAML training config.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        sys.exit(1)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # GPU check
    if not torch.cuda.is_available():
        logger.error(
            "CUDA not available. LoRA fine-tuning requires a GPU with ≥16GB VRAM.\n"
            "Free options: Google Colab T4 (15GB) or Kaggle P100 (16GB).\n"
            "Note: 8GB GPUs are NOT sufficient for CogVideoX-2B LoRA."
        )
        sys.exit(1)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}  VRAM: {vram_gb:.1f}GB")
    if vram_gb < 14:
        logger.warning(
            f"Only {vram_gb:.1f}GB VRAM detected. CogVideoX-2B LoRA needs ≥16GB. "
            "Training may OOM. Try reducing lora_rank to 16 and num_frames to 17."
        )

    train(config)


if __name__ == "__main__":
    main()
