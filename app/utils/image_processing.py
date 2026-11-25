"""Small, explainable OpenCV helpers for flat-garment prototype processing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class GarmentRegion:
    """Largest plausible foreground contour and its axis-aligned bounds."""

    contour: np.ndarray
    x: int
    y: int
    width: int
    height: int
    area_ratio: float


def detect_flat_garment_region(bgr_image: np.ndarray) -> GarmentRegion | None:
    """Find a high-contrast foreground garment against its border background.

    This deliberately modest heuristic is suitable only for uncluttered flat-lay
    images. It does not claim to segment every fabric, background, or category.
    """
    if bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR garment image.")
    height, width = bgr_image.shape[:2]
    if height < 20 or width < 20:
        return None

    border = np.concatenate(
        (bgr_image[0, :, :], bgr_image[-1, :, :], bgr_image[:, 0, :], bgr_image[:, -1, :])
    ).astype(np.float32)
    background_colour = np.median(border, axis=0)
    distance = np.linalg.norm(bgr_image.astype(np.float32) - background_colour, axis=2)
    distance_u8 = np.clip(distance, 0, 255).astype(np.uint8)
    otsu_threshold, _ = cv2.threshold(
        distance_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = max(20, int(otsu_threshold))
    mask = np.where(distance_u8 > threshold, 255, 0).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    area_ratio = area / float(height * width)
    if area_ratio < 0.02:
        return None
    x, y, box_width, box_height = cv2.boundingRect(contour)
    return GarmentRegion(
        contour=contour,
        x=x,
        y=y,
        width=box_width,
        height=box_height,
        area_ratio=area_ratio,
    )
