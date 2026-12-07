# OCR with Tesseract and SROIE data

Step 2 of the DocSense AI pipeline: read the text of a receipt image. The same OCR is applied to the
SROIE receipts to build the training data of the extraction LLM (step 3), published as the private
dataset `aya-achi/sroie-ocr`.

## OCR module

`src/docsense/ocr/tesseract.py`, function `image_to_text(image, lang, psm, scale, binarize)`:

- `image`: PIL image or path;
- `lang`: Tesseract language, `eng` by default (the receipts are in English);
- `psm`: page segmentation mode, i.e. how Tesseract looks for text blocks. 3 = automatic,
  4 = one column of text of variable sizes, 6 = one uniform block of text;
- `scale`: enlarges the image before the OCR (small characters are harder to read);
- `binarize`: turns the image to pure black and white with Otsu's threshold.

The image is always converted to grayscale: color carries no useful information for reading text.
Enlarging and binarizing are **not** applied by principle. Tesseract already thresholds the image
itself, and a hard threshold can erase faint characters, so both options are measured first.

### Choice of the settings

12 combinations (psm 3, 4, 6; scale 1, 2; with or without binarization) are compared on 50 receipts
of the **train** split. The combination with the best average percentage of fields found is kept, and
the simplest one on an exact tie. Validation and test receipts are not used for this choice. With
50 receipts, a small gap between two settings is not significant.

### Versions

| machine | Tesseract |
|---|---|
| PC (Windows, winget `UB-Mannheim.TesseractOCR`) | 5.4.0.20240606 |
| Colab | _to be filled in_ |

The notebook requires the same major version on both. If Colab's `apt` provides Tesseract 4, version 5
is installed from the `alex-p/tesseract-ocr5` PPA.

## SROIE data

| | |
|---|---|
| source | [`jsdnrs/ICDAR2019-SROIE`](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) |
| revision | `bffe40c26759f3376ec2b3ae9031dbba54cd587c` |
| license | CC-BY-4.0 (according to the dataset card) |
| size | 510 MB, Parquet |
| source splits | train 626, test 361 |

Original work: Huang et al., *ICDAR2019 Competition on Scanned Receipt OCR and Information
Extraction*, 2019. This version adds 14 annotations that were missing from the original test split
(347 receipts) and some corrections, so our scores are not strictly comparable with published ones.

What we change:

- **Duplicates** (identical pixels): a train receipt that is also in test, or repeated in train, is
  removed from train. The test split is never modified.
- **Validation**: 10% of train, drawn with seed 42, never from test.
- Columns kept: `key`, `image`, `company`, `date`, `address`, `total`, plus our `ocr_text`. A field
  that is not annotated is stored as an empty string.

## Why the LLM will be trained on Tesseract output and not on clean text

SROIE also provides a clean transcription of each receipt. We do not use it. In the real service the
LLM will receive text read by Tesseract, with its mistakes: confused characters (`0`/`O`, `1`/`I`),
missing spaces, broken lines. A model trained on clean text would meet these errors for the first
time in production, and its test score on clean text would be too optimistic. Training and
evaluating on the output of the **same OCR, with the same settings**, as in the service keeps the
training data close to the real input.

## Measure

For each field, we count the receipts where the expected value is written in the OCR text, among the
receipts where the field is annotated. Before comparing, both texts are put in upper case and any run
of spaces or line breaks becomes one space: an address is on one line in the annotations but on
several lines on the receipt.

The total must stand alone: `9.00` is not counted as found inside `19.00`, nor `193.00` inside `1,193.00`. Otherwise the
percentage would be too high.

**How to read it.** The percentage is an upper bound for a model that only **copies** text from the
OCR output. It is not an absolute limit: an LLM may fix a small OCR mistake. A value that is
present is not always easy to pick either: a receipt shows several dates or amounts.

## Reproduce

Runs in Google Colab (CPU) with `notebooks/03_ocr_sroie.ipynb`.

```bash
export HF_TOKEN=...
python scripts/prepare_sroie.py --push-to-hub aya-achi/sroie-ocr
```

Local tests on images drawn with Pillow, without any download:
`pytest tests/test_ocr.py tests/test_prepare_sroie.py`.

## Results

_To be filled in with the numbers from the Colab run (`stats.json`)._

Settings kept: _to be filled in_. Duplicates removed from train: _to be filled in_.

| field | train | validation | test |
|---|---|---|---|
| company | | | |
| date | | | |
| address | | | |
| total | | | |

OCR time per image: _to be filled in_. Total OCR time: _to be filled in_ (2 CPU cores).

Examples of totals that are not found: _to be filled in_.

## Limits

- **The comparison is strict.** One wrong character is enough to count a value as not found. Long
  fields such as the address are the most affected, including by a simple comma or period.
- **Date formats are not converted**: if the annotation says `25/12/2018` and the OCR text
  `25-12-2018`, the date counts as not found.
- Only exact duplicates are detected. Receipts from the same shop, with the same layout, can be in
  both train and test.
- The receipts are mostly from Malaysia (2016-2018, according to the dataset card): company names,
  addresses and currency are not representative of other countries.
- The reading time per image is measured while one OCR process runs per core.
