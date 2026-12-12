"""Chronological frame sampling and single-tile InternVL preprocessing."""

import cv2
import numpy as np
import torch
from PIL import Image


def load_clip(path, frames, image_size):
    """Sample the midpoint of each equal segment, in chronological order."""
    capture = cv2.VideoCapture(str(path))
    selected = []
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_ids = ((2 * np.arange(frames) + 1) * frame_count) // (2 * frames)
        for index in frame_ids:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            _, frame = capture.read()
            rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            rgb = rgb.resize((image_size, image_size), Image.Resampling.BICUBIC)
            selected.append(np.asarray(rgb))
    finally:
        capture.release()
    pixels = torch.from_numpy(np.stack(selected)).permute(0, 3, 1, 2).float() / 255
    mean = pixels.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = pixels.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (pixels - mean) / std
