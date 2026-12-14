"""Disk cache for the frozen encoder outputs of a sampled video."""

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


@dataclass(frozen=True)
class VideoFeatures:
    visual: torch.Tensor
    spatial: torch.Tensor
    camera: torch.Tensor

    def to(self, device):
        return VideoFeatures(self.visual.to(device), self.spatial.to(device), self.camera.to(device))


class VideoFeatureCache:
    def __init__(self, root, signature, max_gib, reserve_gib):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.signature = signature
        self.limit = int(max_gib * 2**30)
        self.reserve = int(reserve_gib * 2**30)
        self.bytes = sum(path.stat().st_size for path in self.root.glob("*.pt"))
        self.video_checksums = {}
        self.hits = 0
        self.misses = 0
        self.last_entry_size = 0

    def key(self, video_path, frames):
        path = Path(video_path).resolve()
        stat = path.stat()
        source = (path, stat.st_size, stat.st_mtime_ns)
        checksum = self.video_checksums.get(source)
        if checksum is None:
            with path.open("rb") as file:
                checksum = hashlib.file_digest(file, "sha256").hexdigest()
            self.video_checksums[source] = checksum
        metadata = {
            **self.signature,
            "video_sha256": checksum,
            "frames": frames,
        }
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        metadata["video_path"] = path.as_posix()
        return self.root / f"{digest}.pt", metadata

    def read(self, path):
        if not path.is_file():
            self.misses += 1
            return None
        entry = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.hits += 1
        return VideoFeatures(entry["visual"], entry["spatial"], entry["camera"])

    def can_store(self, size):
        return (
            self.bytes + size <= self.limit
            and shutil.disk_usage(self.root).free >= self.reserve + size
        )

    def write(self, path, metadata, frame_ids, features):
        tensors = (features.visual, features.spatial, features.camera)
        # A small margin covers the metadata and the tensor archive headers.
        size = sum(tensor.nbytes for tensor in tensors) + 8192
        self.last_entry_size = size
        if not self.can_store(size):
            return

        entry = {
            "metadata": metadata,
            "frame_ids": frame_ids,
            "valid_frames": [True] * len(frame_ids),
            "visual": features.visual.to(device="cpu", copy=True, memory_format=torch.contiguous_format),
            "spatial": features.spatial.to(device="cpu", copy=True, memory_format=torch.contiguous_format),
            "camera": features.camera.to(device="cpu", copy=True, memory_format=torch.contiguous_format),
        }
        with NamedTemporaryFile(dir=self.root, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
        try:
            torch.save(entry, temporary)
            actual_size = temporary.stat().st_size
            previous_size = path.stat().st_size if path.is_file() else 0
            temporary.replace(path)
            self.bytes += actual_size - previous_size
        finally:
            temporary.unlink(missing_ok=True)

    def summary(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "size_gib": round(self.bytes / 2**30, 3),
        }
