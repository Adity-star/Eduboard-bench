"""
Run EduBoard-Bench with real model adapters (CogVideoX, LTX-Video).

Features:
- Resumable generation (skips existing videos in manifest)
- Error capture without aborting entire run
- Progress logging
- JSONL manifest with metadata
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional
import yaml
import torch

# Import adapters
from eduboard_bench.generators import CogVideoXAdapter, LTXVideoAdapter
from eduboard_bench.prompts import load_prompt_files

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


ADAPTER_REGISTRY = {
    "cogvideox-2b": CogVideoXAdapter,
    "ltx-video-2b": LTXVideoAdapter,
}

DEFAULT_PROMPT_FILES = [
    "data/prompts/maths.json",
    "data/prompts/physics.json",
    "data/prompts/english.json",
]


def load_model_config(model_name: str) -> dict:
    """Load YAML configuration for the specified model."""
    config_path = Path(f"config/models/{model_name}.yaml")
    
    if not config_path.exists():
        raise FileNotFoundError(
            f"Model config not found: {config_path}\n"
            f"Available models: {list(ADAPTER_REGISTRY.keys())}"
        )
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_path}")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate benchmark videos using real open models."
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=list(ADAPTER_REGISTRY.keys()),
        help="Model adapter to use (config must exist in config/models/)",
    )

    parser.add_argument(
        "--files",
        nargs="+",
        default=DEFAULT_PROMPT_FILES,
        help="Prompt JSON files to use.",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/videos",
        help="Directory where generated videos are saved.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of prompts to process.",
    )

    parser.add_argument(
        "--prompt-ids",
        nargs="+",
        default=None,
        help="Generate videos only for these prompt IDs.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip videos that already exist in the manifest.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    parser.add_argument(
        "--cleanup-after-each",
        action="store_true",
        help="Release GPU memory after each video (slower but safer).",
    )

    parser.add_argument(
        "--lora-weights",
        default=None,
        help=(
            "Path to a LoRA checkpoint directory to load on top of the base model. "
            "Produced by scripts/finetune_lora.py."
        ),
    )

    parser.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help=(
            "Run only shard I of N (0-indexed). "
            "Example: --shard 0/3 runs the first third of prompts, "
            "--shard 1/3 the second third, --shard 2/3 the last. "
            "Combine with --resume for parallel multi-GPU runs."
        ),
    )

    args = parser.parse_args()

    # Check CUDA availability
    if not torch.cuda.is_available():
        logger.error("CUDA not available. These models require a GPU.")
        logger.info("For CPU testing, use the dummy generator instead.")
        sys.exit(1)

    logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
    logger.info(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Load model configuration
    try:
        config = load_model_config(args.model)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        sys.exit(1)

    # Load prompts
    try:
        dataset = load_prompt_files(args.files)
    except Exception as error:
        logger.error(f"Failed to load prompts: {error}")
        sys.exit(1)

    records = dataset.records

    # Filter prompts
    if args.prompt_ids:
        requested_ids = set(args.prompt_ids)
        records = [record for record in records if record.id in requested_ids]

    if args.limit is not None:
        records = records[:args.limit]

    # Shard: slice this worker's portion of the prompt list
    if args.shard is not None:
        try:
            i_str, n_str = args.shard.split("/")
            shard_i, shard_n = int(i_str), int(n_str)
            if not (0 <= shard_i < shard_n):
                raise ValueError
        except (ValueError, AttributeError):
            logger.error(
                f"Invalid --shard value '{args.shard}'. "
                "Format: I/N where 0 <= I < N (e.g. --shard 0/3)."
            )
            sys.exit(1)
        total = len(records)
        # Assign records to shards by index modulo N (round-robin)
        # This distributes evenly even when len(records) % N != 0
        records = [r for idx, r in enumerate(records) if idx % shard_n == shard_i]
        logger.info(
            f"Shard {shard_i}/{shard_n}: processing {len(records)}/{total} prompts"
        )

    if not records:
        logger.error("No prompts selected.")
        sys.exit(1)

    logger.info(f"Selected {len(records)} prompts")

    # Prepare output directory
    output_directory = Path(args.output_dir) / args.model
    output_directory.mkdir(parents=True, exist_ok=True)

    manifest_path = output_directory / "manifest.jsonl"

    # Initialize adapter
    adapter_class = ADAPTER_REGISTRY[args.model]
    
    # Extract adapter-specific params from config
    adapter_params = {
        k: v for k, v in config.items() 
        if k not in ["adapter_class", "default_seed"]
    }
    
    try:
        adapter = adapter_class(**adapter_params)
        logger.info(f"Initialized {adapter_class.__name__}")
    except Exception as e:
        logger.error(f"Failed to initialize adapter: {e}")
        sys.exit(1)

    # Load LoRA weights if provided
    if args.lora_weights:
        lora_path = Path(args.lora_weights)
        if not lora_path.exists():
            logger.error(f"LoRA checkpoint not found: {lora_path}")
            sys.exit(1)
        logger.info(f"Will load LoRA weights from: {lora_path}")
        adapter._lora_weights = str(lora_path)
    else:
        adapter._lora_weights = None

    # Generate videos
    success_count = 0
    skipped_count = 0
    failed_count = 0

    logger.info(f"Starting generation (resume={args.resume})...")

    for index, record in enumerate(records, start=1):
        prompt_id = record.id
        video_filename = f"{prompt_id}.mp4"
        output_path = output_directory / video_filename

        logger.info(f"[{index}/{len(records)}] Processing {prompt_id}")

        # Resume logic
        if args.resume and adapter.should_skip(output_path, manifest_path):
            skipped_count += 1
            logger.info(f"  Skipped (already exists)")
            continue

        # Generate video
        try:
            manifest = adapter.generate(
                prompt=record.prompt,
                output_path=output_path,
                seed=args.seed,
            )
            
            # Fill in prompt_id
            manifest.prompt_id = prompt_id
            
            # Write to manifest
            adapter.write_manifest(manifest, manifest_path)
            
            if manifest.success:
                success_count += 1
                logger.info(f"  Success: {output_path} ({manifest.duration_seconds:.2f}s)")
            else:
                failed_count += 1
                logger.error(f"  Failed: {manifest.error}")

        except Exception as e:
            # Catch any unexpected errors to prevent aborting entire run
            failed_count += 1
            logger.exception(f"  Unexpected error: {e}")
            
            # Still write a failure record to manifest
            from eduboard_bench.generators import GenerationManifest
            from datetime import datetime, timezone
            
            failure_manifest = GenerationManifest(
                prompt_id=prompt_id,
                model=config["model_id"],
                seed=args.seed,
                timestamp=datetime.now(timezone.utc).isoformat(),
                params={},
                video_path=str(output_path),
                success=False,
                error=str(e),
            )
            adapter.write_manifest(failure_manifest, manifest_path)

        # Cleanup GPU memory after each generation if requested
        if args.cleanup_after_each:
            adapter.cleanup()

    # Final cleanup
    adapter.cleanup()

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("GENERATION COMPLETE")
    logger.info(f"Total prompts: {len(records)}")
    logger.info(f"Successful: {success_count}")
    logger.info(f"Failed: {failed_count}")
    logger.info(f"Skipped (resume): {skipped_count}")
    logger.info(f"Manifest: {manifest_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
