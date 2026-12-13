"""Frame preprocessing shared by nnU-Net training-data conversion and inference.

Training images and inference frames must pass through the exact same transform,
otherwise the network sees a different intensity distribution at test time.
"""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Min-max stretch, CLAHE and light Gaussian blur on a grayscale view of the frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    low, high = float(gray.min()), float(gray.max())
    if high > low:
        gray = np.clip((gray.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0, sigmaY=1.0)
