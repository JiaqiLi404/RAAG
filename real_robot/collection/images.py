from __future__ import annotations

import cv2
import numpy as np


def image_to_uint8_hwc(value: object, size: int) -> np.ndarray:
    """Convert a LeRobot image tensor/array to resized RGB uint8 HWC."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    image = np.asarray(value)
    if image.ndim != 3:
        raise ValueError(f"Expected a 3D image, got shape {image.shape}")
    if image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = np.moveaxis(image, 0, -1)
    if np.issubdtype(image.dtype, np.floating):
        if image.size and float(np.nanmax(image)) <= 1.5:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    else:
        image = np.clip(image, 0, 255).astype(np.uint8, copy=False)
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got shape {image.shape}")
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
