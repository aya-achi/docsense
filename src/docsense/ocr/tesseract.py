"""Read the text of a document image with Tesseract."""

from pathlib import Path

import numpy as np
import pytesseract
from PIL import Image


def otsu_threshold(gray):
    """Gray level that best separates dark pixels (ink) from light pixels (paper).

    Otsu's method: try the 256 levels and keep the one with the largest variance between
    the two groups.
    """
    hist = np.bincount(np.asarray(gray).ravel(), minlength=256).astype(float)
    levels = np.arange(256)
    dark = np.cumsum(hist)  # number of pixels <= each level
    light = hist.sum() - dark
    dark_sum = np.cumsum(hist * levels)
    light_sum = dark_sum[-1] - dark_sum
    # max(..., 1) avoids a division by zero when a group is empty (its variance is then 0)
    gap = dark_sum / np.maximum(dark, 1) - light_sum / np.maximum(light, 1)
    return int(np.argmax(dark * light * gap**2))


def preprocess(image, scale=1, binarize=False):
    """Convert to grayscale, then optionally enlarge and turn to pure black and white."""
    gray = image.convert("L")
    if scale != 1:
        size = (round(gray.width * scale), round(gray.height * scale))
        gray = gray.resize(size, Image.Resampling.LANCZOS)
    if binarize:
        threshold = otsu_threshold(gray)
        gray = gray.point(lambda p: 255 if p > threshold else 0)
    return gray


def image_to_text(image, lang="eng", psm=4, scale=1, binarize=False):
    """Return the text of an image (PIL image or path).

    psm is Tesseract's page segmentation mode: 3 = automatic (Tesseract's default),
    4 = one column of text of variable sizes, 6 = one uniform block of text.
    The default values are the settings used to build aya-achi/sroie-ocr (see docs/ocr.md):
    the LLM must receive the same kind of text in the service as during its training.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return image_to_text(opened, lang, psm, scale, binarize)
    prepared = preprocess(image, scale, binarize)
    try:
        return pytesseract.image_to_string(prepared, lang=lang, config=f"--psm {psm}").strip()
    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError(
            "Tesseract is not installed or not in the PATH. "
            "Windows: winget install UB-Mannheim.TesseractOCR, then add its folder to the PATH. "
            "Linux: apt install tesseract-ocr."
        ) from e
