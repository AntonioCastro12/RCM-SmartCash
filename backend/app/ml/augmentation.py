"""Realistic training-only data augmentation for Mexican banknotes and coins.
Never applied to validation or test sets. Preserves bounding boxes and avoids
distortions that destroy essential denomination features.
"""
from __future__ import annotations

from random import Random

import cv2
import numpy as np

from ..cash.models import Annotation, Box


def augment_cash_sample(
    frame: np.ndarray,
    labels: list[Annotation],
    seed: int,
) -> tuple[np.ndarray, list[Annotation]]:
    """Apply realistic camera/environment augmentations for cash in motion."""
    rng = Random(seed)
    np_rng = np.random.default_rng(seed)
    height, width = frame.shape[:2]
    if min(height, width) < 24:
        return frame.copy(), list(labels)

    # 1. Rotation, scale, and perspective (moderate to preserve denomination legibility)
    angle = rng.uniform(-14.0, 14.0)
    scale = rng.uniform(0.82, 1.08)
    transform = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
    persp_x = rng.uniform(-0.025, 0.025) / max(1, width)
    persp_y = rng.uniform(-0.025, 0.025) / max(1, height)
    matrix = np.vstack([transform, [persp_x, persp_y, 1.0]])

    # Background variation (neutral commercial counter/floor tones)
    bg_color = tuple(rng.randint(32, 200) for _ in range(3))
    image = cv2.warpPerspective(frame, matrix, (width, height), borderValue=bg_color).astype(np.float32)

    # 2. Moderate lighting / brightness / contrast shift (no extreme hue shifts)
    alpha = rng.uniform(0.82, 1.18)
    beta = rng.uniform(-16.0, 16.0)
    image = np.clip(image * alpha + beta, 0, 255)

    # 3. Directional shadow gradient
    if rng.random() < 0.45:
        yy, xx = np.mgrid[0:height, 0:width]
        if rng.random() < 0.5:
            grad = xx / max(1.0, float(width))
        else:
            grad = yy / max(1.0, float(height))
        if rng.random() < 0.5:
            grad = 1.0 - grad
        shadow_strength = rng.uniform(0.68, 0.88)
        mask = shadow_strength + (1.0 - shadow_strength) * grad
        image = np.clip(image * mask[..., None], 0, 255)

    # 4. Specular reflection / glare spot (common on polymer banknotes and metallic coins)
    if rng.random() < 0.35:
        cx = rng.randint(width // 5, max(width // 5 + 1, 4 * width // 5))
        cy = rng.randint(height // 5, max(height // 5 + 1, 4 * height // 5))
        radius = max(12, int(min(width, height) * rng.uniform(0.08, 0.20)))
        yy, xx = np.ogrid[:height, :width]
        dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / float(radius * radius)
        glare = np.exp(-dist2 * 1.8) * rng.uniform(22.0, 52.0)
        image = np.clip(image + glare[..., None], 0, 255)

    # 5. Sensor noise
    noise_sigma = rng.uniform(1.0, 4.5)
    noise = np_rng.normal(0.0, noise_sigma, image.shape[:2])[..., None]
    image = np.clip(image + noise, 0, 255).astype(np.uint8)

    # 6. Motion blur (employee walking / moving hands) or mild defocus
    blur_choice = rng.random()
    if blur_choice < 0.45:
        ksize = rng.choice([3, 5, 7])
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[ksize // 2, :] = 1.0 / ksize
        else:
            np.fill_diagonal(kernel, 1.0 / ksize)
        image = cv2.filter2D(image, -1, kernel)
    elif blur_choice < 0.75:
        image = cv2.GaussianBlur(image, (3, 3), 0)

    # 7. Partial occlusion patch (simulating fingers or counter edge)
    obstruction: tuple[int, int, int, int] | None = None
    if rng.random() < 0.30:
        ow = max(8, int(width * rng.uniform(0.06, 0.14)))
        oh = max(8, int(height * rng.uniform(0.06, 0.14)))
        ox = rng.randint(0, max(0, width - ow))
        oy = rng.randint(0, max(0, height - oh))
        obstruction = (ox, oy, ox + ow, oy + oh)
        occ_color = tuple(rng.randint(40, 185) for _ in range(3))
        image[oy : oy + oh, ox : ox + ow] = occ_color

    # 8. Reproject bounding boxes accurately
    new_labels: list[Annotation] = []
    for item in labels:
        box = item.box
        corners = np.float32([[box.x1, box.y1], [box.x2, box.y1], [box.x2, box.y2], [box.x1, box.y2]])
        quad = cv2.perspectiveTransform(corners[None, ...], matrix)[0]
        lo, hi = quad.min(axis=0), quad.max(axis=0)
        x1 = max(0.0, float(lo[0]))
        y1 = max(0.0, float(lo[1]))
        x2 = min(float(width), float(hi[0]))
        y2 = min(float(height), float(hi[1]))
        orig_area = max(1.0, (hi[0] - lo[0]) * (hi[1] - lo[1]))
        clipped_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if x2 - x1 < 4.0 or y2 - y1 < 4.0 or clipped_area < 0.45 * orig_area:
            continue
        occluded_by_patch = bool(
            obstruction is not None
            and x1 < obstruction[2]
            and x2 > obstruction[0]
            and y1 < obstruction[3]
            and y2 > obstruction[1]
        )
        clipped = bool(lo[0] < 0 or lo[1] < 0 or hi[0] > width or hi[1] > height)
        new_labels.append(
            item.model_copy(
                update={
                    "box": Box(x1=x1, y1=y1, x2=x2, y2=y2),
                    "occluded": bool(item.occluded or occluded_by_patch or clipped),
                }
            )
        )

    # 9. Video/JPEG compression artifacts
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(62, 92)])
    if ok:
        decoded = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        if decoded is not None:
            image = decoded

    return image, new_labels
