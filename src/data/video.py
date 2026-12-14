"""Chronological frame sampling and preprocessing for InternVL and VGGT."""

import cv2
import numpy as np
import torch
from PIL import Image


def sample_clip(path, frames):
    """Sample the midpoint of each equal segment, in chronological order."""
    capture = cv2.VideoCapture(str(path))
    selected = []
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_ids = ((2 * np.arange(frames) + 1) * frame_count) // (2 * frames)
        for index in frame_ids:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            _, frame = capture.read()
            selected.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    return selected, frame_ids.tolist()


def read_frames(path, frames):
    images, _ = sample_clip(path, frames)
    return images


def internvl_pixels(frames, image_size):
    resized = [
        np.asarray(frame.resize((image_size, image_size), Image.Resampling.BICUBIC))
        for frame in frames
    ]
    pixels = torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2).float() / 255
    mean = pixels.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = pixels.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (pixels - mean) / std


def vggt_pixels(frames, image_size, patch_size):
    width, height = frames[0].size
    scale = image_size / max(width, height) / patch_size
    width = round(width * scale) * patch_size
    height = round(height * scale) * patch_size
    offset = ((image_size - width) // 2, (image_size - height) // 2)
    padded = []
    for frame in frames:
        square = Image.new("RGB", (image_size, image_size), (255, 255, 255))
        square.paste(frame.resize((width, height), Image.Resampling.BICUBIC), offset)
        padded.append(np.asarray(square))
    return torch.from_numpy(np.stack(padded)).permute(0, 3, 1, 2).float() / 255


def load_clip(path, frames, image_size):
    return internvl_pixels(read_frames(path, frames), image_size)
