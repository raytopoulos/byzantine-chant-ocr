"""
Hand-painted page masks.

A mask is a uint8 image with one value per pixel:

- MASK_NONE: process normally.
- MASK_FAINT: also threshold locally here, so faint or thin strokes that the
  page-wide threshold drops are kept.
- MASK_IGNORE: erase before OCR (stains, artifacts, anything to skip).

Masks can be painted at a different resolution than the OCR uses (e.g. on a
150 DPI preview of a PDF rendered at 300 DPI for OCR); they are scaled to fit.
"""

import cv2
import numpy as np

MASK_NONE = 0
MASK_FAINT = 1
MASK_IGNORE = 2


def fit_mask(mask, shape):
    """Scales `mask` to `shape` (height, width) without blending values."""
    h, w = shape[:2]
    if mask.shape[:2] == (h, w):
        return mask
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_page_mask(image, mask):
    """
    Erases the MASK_IGNORE areas of a greyscale `image` (filling them with the
    page's paper tone) and returns (image, faint), where `faint` is a 0/255
    mask of the MASK_FAINT areas in the same size as the image, or None.
    """
    if mask is None:
        return image, None

    mask = fit_mask(mask, image.shape)

    ignore = mask == MASK_IGNORE
    if ignore.any():
        rest = image[~ignore]
        # Paper tone, as for the crop: pure white would skew the global
        # threshold on photos with grey paper.
        paper = np.median(rest) if rest.size else 255
        image = image.copy()
        image[ignore] = paper

    faint = mask == MASK_FAINT
    if not faint.any():
        return image, None

    return image, faint.astype(np.uint8) * 255
