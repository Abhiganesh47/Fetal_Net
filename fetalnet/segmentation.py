"""Illustrative Chan-Vese active contour.

The contour is a classical region-based demonstration on pixel intensity.
It is not trained, it is not a ground-truth mask, and it may not trace anatomy.
"""

from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray
from skimage.filters import gaussian
from skimage.measure import find_contours
from skimage.morphology import binary_dilation, disk
from skimage.segmentation import morphological_chan_vese


def _as_rgb_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("Expected a grayscale or RGB image")
    array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        peak = float(np.max(array)) if array.size else 0.0
        if peak <= 1:
            array = array * 255.0
        array = np.clip(array, 0, 255)
    return array.astype(np.uint8)


def illustrate_active_contour(image: np.ndarray, iterations: int = 25) -> tuple[np.ndarray, bool]:
    """Draw a Chan-Vese contour on a copy of ``image``.

    Returns the RGB illustration and whether a contour was produced.
    """
    rgb = _as_rgb_uint8(image)
    gray = gaussian(rgb2gray(rgb), sigma=1.0)
    mask = morphological_chan_vese(gray, num_iter=iterations, smoothing=3, init_level_set="disk")
    contours = find_contours(mask.astype(float), level=0.5)
    if not contours:
        return rgb.copy(), False
    height, width = mask.shape
    trace = np.zeros((height, width), dtype=bool)
    for contour in contours:
        rows = np.clip(np.round(contour[:, 0]).astype(int), 0, height - 1)
        cols = np.clip(np.round(contour[:, 1]).astype(int), 0, width - 1)
        trace[rows, cols] = True
    trace = binary_dilation(trace, disk(1))
    painted = rgb.copy()
    painted[trace] = (0, 210, 210)
    return painted, True
