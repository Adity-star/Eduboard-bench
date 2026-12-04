"""
Tests for model adapters (CogVideoX, LTX-Video).

Note: These tests verify instantiation and manifest logic only.
Actual video generation requires GPU and is tested on Colab/Kaggle.
"""

import json
import pytest
from pathlib import Path
from datetime import datetime

from eduboard_bench.generators import (
    ModelAdapter,
    GenerationManifest,
    CogVideoXAdapter,
    LTXVideoAdapter,
)


class TestGenerationManifest:
    """Test manifest serialization/deserialization."""

    def test_manifest_to_dict(self):
        manifest = GenerationManifest(
            prompt_id="test_001",
            model="THUDM/CogVideoX-2b",
            seed=42,
            timestamp="2024-11-28T10:00:00Z",
            params={"num_frames": 49, "height": 480},
            video_path="/tmp/test_001.mp4",
            success=True,
            error=None,
            duration_seconds=120.5,
        )

        data = manifest.to_dict()

        assert data["prompt_id"] == "test_001"
        assert data["model"] == "THUDM/CogVideoX-2b"
        assert data["seed"] == 42
        assert data["success"] is True
        assert data["duration_seconds"] == 120.5

    def test_manifest_from_dict(self):
        data = {
            "prompt_id": "test_002",
            "model": "Lightricks/LTX-Video",
            "seed": 123,
            "timestamp": "2024-11-28T11:00:00Z",
            "params": {"num_frames": 121},
            "video_path": "/tmp/test_002.mp4",
            "success": False,
            "error": "CUDA out of memory",
            "duration_seconds": 15.2,
        }

        manifest = GenerationManifest.from_dict(data)

        assert manifest.prompt_id == "test_002"
        assert manifest.success is False
        assert manifest.error == "CUDA out of memory"

    def test_manifest_jsonl_roundtrip(self, tmp_path):
        """Test writing and reading manifest from JSONL."""
        manifest_path = tmp_path / "test_manifest.jsonl"

        # Write manifests
        manifests = [
            GenerationManifest(
                prompt_id=f"test_{i:03d}",
                model="test-model",
                seed=i,
                timestamp=datetime.utcnow().isoformat() + "Z",
                params={},
                video_path=f"/tmp/test_{i:03d}.mp4",
                success=i % 2 == 0,
                error=None if i % 2 == 0 else "Test error",
            )
            for i in range(5)
        ]

        with open(manifest_path, "w") as f:
            for m in manifests:
                f.write(json.dumps(m.to_dict()) + "\n")

        # Read back
        loaded = []
        with open(manifest_path, "r") as f:
            for line in f:
                loaded.append(GenerationManifest.from_dict(json.loads(line)))

        assert len(loaded) == 5
        assert loaded[0].prompt_id == "test_000"
        assert loaded[0].success is True
        assert loaded[1].success is False
        assert loaded[1].error == "Test error"


class TestAdapterInstantiation:
    """Test that adapters can be instantiated without loading models."""

    def test_cogvideox_adapter_init(self):
        adapter = CogVideoXAdapter(
            model_id="THUDM/CogVideoX-2b",
            device="cpu",  # Avoid GPU requirement
            dtype="fp32",
            enable_cpu_offload=False,
        )

        assert adapter.model_id == "THUDM/CogVideoX-2b"
        assert adapter.device == "cpu"
        assert adapter.dtype == "fp32"
        assert adapter.num_frames == 49
        assert adapter.fps == 8

    def test_cogvideox_adapter_custom_params(self):
        adapter = CogVideoXAdapter(
            model_id="THUDM/CogVideoX-2b",
            device="cpu",
            num_frames=25,
            height=360,
            width=640,
            num_inference_steps=30,
        )

        assert adapter.num_frames == 25
        assert adapter.height == 360
        assert adapter.width == 640
        assert adapter.num_inference_steps == 30

    def test_ltx_video_adapter_init(self):
        adapter = LTXVideoAdapter(
            model_id="Lightricks/LTX-Video",
            device="cpu",
            dtype="fp32",
            enable_cpu_offload=False,
        )

        assert adapter.model_id == "Lightricks/LTX-Video"
        assert adapter.device == "cpu"
        assert adapter.dtype == "fp32"
        assert adapter.num_frames == 121
        assert adapter.fps == 24

    def test_ltx_video_adapter_custom_params(self):
        adapter = LTXVideoAdapter(
            model_id="Lightricks/LTX-Video",
            device="cpu",
            num_frames=49,
            height=512,
            width=768,
            num_inference_steps=15,
        )

        assert adapter.num_frames == 49
        assert adapter.height == 512
        assert adapter.width == 768
        assert adapter.num_inference_steps == 15


class TestResumeLogic:
    """Test resume/skip logic for manifests."""

    def test_should_skip_nonexistent_video(self, tmp_path):
        adapter = CogVideoXAdapter(device="cpu")
        
        video_path = tmp_path / "nonexistent.mp4"
        manifest_path = tmp_path / "manifest.jsonl"

        # Video doesn't exist → should not skip
        assert adapter.should_skip(video_path, manifest_path) is False

    def test_should_skip_existing_success(self, tmp_path):
        adapter = CogVideoXAdapter(device="cpu")
        
        video_path = tmp_path / "existing.mp4"
        manifest_path = tmp_path / "manifest.jsonl"

        # Create video file
        video_path.write_text("fake video content")

        # Write successful manifest entry
        manifest = GenerationManifest(
            prompt_id="test_001",
            model="test-model",
            seed=42,
            timestamp=datetime.utcnow().isoformat() + "Z",
            params={},
            video_path=str(video_path),
            success=True,
        )
        with open(manifest_path, "w") as f:
            f.write(json.dumps(manifest.to_dict()) + "\n")

        # Should skip because video exists and manifest shows success
        assert adapter.should_skip(video_path, manifest_path) is True

    def test_should_not_skip_existing_failure(self, tmp_path):
        adapter = CogVideoXAdapter(device="cpu")
        
        video_path = tmp_path / "existing.mp4"
        manifest_path = tmp_path / "manifest.jsonl"

        # Create video file
        video_path.write_text("fake video content")

        # Write FAILED manifest entry
        manifest = GenerationManifest(
            prompt_id="test_001",
            model="test-model",
            seed=42,
            timestamp=datetime.utcnow().isoformat() + "Z",
            params={},
            video_path=str(video_path),
            success=False,
            error="Previous failure",
        )
        with open(manifest_path, "w") as f:
            f.write(json.dumps(manifest.to_dict()) + "\n")

        # Should NOT skip because previous attempt failed
        assert adapter.should_skip(video_path, manifest_path) is False

    def test_write_manifest_creates_directory(self, tmp_path):
        adapter = CogVideoXAdapter(device="cpu")
        
        # Nested directory that doesn't exist
        manifest_path = tmp_path / "subdir" / "nested" / "manifest.jsonl"
        
        manifest = GenerationManifest(
            prompt_id="test_001",
            model="test-model",
            seed=42,
            timestamp=datetime.utcnow().isoformat() + "Z",
            params={},
            video_path="/tmp/test.mp4",
            success=True,
        )

        adapter.write_manifest(manifest, manifest_path)

        # Directory should be created
        assert manifest_path.exists()
        
        # Content should be valid JSON
        with open(manifest_path, "r") as f:
            data = json.loads(f.read())
            assert data["prompt_id"] == "test_001"


@pytest.mark.skip(reason="Requires GPU and model downloads")
class TestActualGeneration:
    """
    These tests require GPU and are skipped by default.
    Run manually on Colab/Kaggle with: pytest -v -k TestActualGeneration
    """

    def test_cogvideox_generation(self, tmp_path):
        adapter = CogVideoXAdapter(
            device="cuda",
            dtype="fp16",
            num_frames=25,  # Small for speed
            num_inference_steps=10,  # Very fast
        )

        output_path = tmp_path / "cogvideox_test.mp4"

        manifest = adapter.generate(
            prompt="A teacher writing '2+2=4' on a whiteboard",
            output_path=output_path,
            seed=42,
        )

        assert manifest.success is True
        assert output_path.exists()

    def test_ltx_video_generation(self, tmp_path):
        adapter = LTXVideoAdapter(
            device="cuda",
            dtype="bf16",
            num_frames=49,  # Minimum 8n+1
            num_inference_steps=10,
        )

        output_path = tmp_path / "ltx_test.mp4"

        manifest = adapter.generate(
            prompt="A teacher writing '2+2=4' on a whiteboard",
            output_path=output_path,
            seed=42,
        )

        assert manifest.success is True
        assert output_path.exists()
