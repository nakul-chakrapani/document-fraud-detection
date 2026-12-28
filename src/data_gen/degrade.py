"""Pure Pillow/NumPy adversarial capture degradation (zero faker/playwright deps)."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


def create_adversarial_copy(
    img: Image.Image,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply realistic scan/mobile capture degradation (50% office_scan, 50% mobile_photo).

    Never applies horizontal flips.
    """
    profile = "office_scan" if rng.random() < 0.5 else "mobile_photo"
    if profile == "office_scan":
        angle = rng.uniform(0.5, 2.5) * rng.choice([-1.0, 1.0])
        blur_radius = round(rng.uniform(0.4, 1.0), 3)
        noise_sigma = round(rng.uniform(1.5, 3.2), 3)
        jpeg_quality = rng.randint(60, 75)
        lighting_applied = False
    else:
        angle = rng.uniform(0.8, 3.0) * rng.choice([-1.0, 1.0])
        blur_radius = round(rng.uniform(0.6, 1.25), 3)
        noise_sigma = round(rng.uniform(2.5, 4.8), 3)
        jpeg_quality = rng.randint(45, 65)
        lighting_applied = True

    rotated = img.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(245, 245, 245),
    )
    blurred = rotated.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    arr = np.asarray(blurred, dtype=np.float32)

    if lighting_applied:
        h, w, _ = arr.shape
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        # Smooth uneven illumination / directional phone shadow gradient
        wx = rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.14)
        wy = rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.12)
        grad = 1.0 + wx * (xx - 0.5) + wy * (yy - 0.5)
        grad = np.clip(grad, 0.84, 1.04)
        arr = arr * grad[:, :, None]

    noisy = np.clip(arr + np_rng.normal(0.0, noise_sigma, size=arr.shape), 0, 255).astype(np.uint8)
    degraded = Image.fromarray(noisy, mode="RGB")

    params = {
        "capture_profile": profile,
        "rotation_deg": round(angle, 3),
        "gaussian_blur_radius": blur_radius,
        "noise_sigma": noise_sigma,
        "lighting_gradient": lighting_applied,
        "jpeg_quality": jpeg_quality,
    }
    return degraded, params
