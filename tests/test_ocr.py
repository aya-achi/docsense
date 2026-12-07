"""OCR on an image drawn with Pillow (nothing is downloaded)."""

import pytesseract
import pytest
from PIL import Image, ImageDraw, ImageFont

from docsense.ocr import image_to_text
from docsense.ocr.tesseract import preprocess

LINES = ["BOOK STORE", "DATE 25/12/2018", "TOTAL 19.00"]


@pytest.fixture
def receipt():
    img = Image.new("RGB", (600, 260), "white")
    font = ImageFont.load_default(size=40)
    for i, line in enumerate(LINES):
        ImageDraw.Draw(img).text((40, 30 + 70 * i), line, fill="black", font=font)
    return img


@pytest.mark.parametrize("options", [{}, {"psm": 6}, {"psm": 4, "scale": 2}, {"binarize": True}])
def test_reads_pil_image(receipt, options):
    text = image_to_text(receipt, **options)
    for line in LINES:
        assert line in text


def test_reads_path(receipt, tmp_path):
    receipt.save(tmp_path / "receipt.png")
    assert "TOTAL 19.00" in image_to_text(tmp_path / "receipt.png")
    assert "TOTAL 19.00" in image_to_text(str(tmp_path / "receipt.png"))


def test_preprocess():
    img = Image.new("RGB", (10, 20), (200, 200, 200))
    img.paste((60, 60, 60), (0, 0, 5, 20))
    assert preprocess(img).mode == "L"
    assert preprocess(img, scale=2).size == (20, 40)
    black_white = preprocess(img, binarize=True)
    assert black_white.getpixel((0, 0)) == 0
    assert black_white.getpixel((9, 0)) == 255


def test_clear_error_without_tesseract(receipt, monkeypatch):
    monkeypatch.setattr(pytesseract.pytesseract, "tesseract_cmd", "missing-tesseract")
    with pytest.raises(RuntimeError, match="Tesseract is not installed"):
        image_to_text(receipt)
