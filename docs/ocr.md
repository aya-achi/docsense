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

**Settings kept: psm 4, scale 1, no binarization.** They are the default values of `image_to_text`.
psm 4 (one column of text of variable sizes) matches the layout of a receipt. The table of the 12
combinations is in [Results](#results).

### Versions

| where | Tesseract |
|---|---|
| Colab: OCR texts of `aya-achi/sroie-ocr` (training data of the LLM) | **5.3.4** |
| PC (Windows, winget `UB-Mannheim.TesseractOCR`): development and tests | 5.4.0 (5.4.0.20240606) |
| final service (Docker, later step) | **must use 5.3.4** |

The major version is the same, but two minor versions can read some characters differently. The
service must therefore use 5.3.4, the version that produced the training texts, with the same settings.

The notebook requires the same major version in Colab as on the PC. If Colab's `apt` provides
Tesseract 4, version 5 is installed from the `alex-p/tesseract-ocr5` PPA.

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

## Measures

For each field, we count the receipts where the expected value is found in the OCR text, among the
receipts where the field is annotated.

**Strict measure** (`scripts/prepare_sroie.py`): the value is written as is. Both texts are put in
upper case and any run of spaces or line breaks becomes one space: an address is on one line in the
annotations but on several lines on the receipt. The total must stand alone: `9.00` is not counted as
found inside `19.00`, nor `193.00` inside `1,193.00`.

**Soft measure** (`scripts/measure_ocr.py`): also accepts differences that do not change the meaning.

| field | rule added to the strict measure |
|---|---|
| total | comma and point are equivalent, spaces inside the amount are ignored (`33,90` = `33.90`); the amount must still stand alone |
| company, address | punctuation and spaces are ignored, then fuzzy similarity: rapidfuzz `partial_ratio` >= 90 with the best passage of the text |
| date | same date in another format (`25/12/2018`, `25-12-2018`, `25.12.18`, `25 DEC 2018`); day first, month first only when day first is impossible |

A misread digit is never accepted in a total or a date: `60.90` is not `80.90`.

**How the rules are chosen.** Only on train and validation: the script shows the values accepted by
the soft measure only and the effect of the similarity threshold. It also looks for each value in the
text of **another** receipt, to count how often it is found by chance. A looser rule always finds
more values, so this control is needed to see when it becomes too loose. Test is measured once, with
`--final`, when the rules are fixed.
_Status: first version of the rules, to be confirmed with the train and validation output of
notebook 03b._

**How to read the two bounds.**

- The **strict** percentage is an upper bound for a model that only copies text exactly.
- The **soft** percentage is closer to what an LLM can reach: it can rewrite `33,90` as `33.90`,
  change a date format or fix a wrong letter in a company name.
- The gap between the two is the part of the errors that are only a matter of form. What is missing
  from the soft measure is information that the OCR lost or misread.
- Neither is an absolute limit. An LLM may guess a value better than our rules, and a value that is
  present is not always easy to pick: a receipt shows several dates and amounts.

## Reproduce

Runs in Google Colab (CPU) with `notebooks/03_ocr_sroie.ipynb`.

```bash
export HF_TOKEN=...
python scripts/prepare_sroie.py --push-to-hub aya-achi/sroie-ocr
```

The strict and soft measures run in Colab with `notebooks/03b_measure_ocr.ipynb`. They read the text
columns of the published dataset, without running the OCR again.

```bash
python scripts/measure_ocr.py            # train and validation, with examples
python scripts/measure_ocr.py --final    # the three splits, when the rules are fixed
```

Local tests without any download:
`pytest tests/test_ocr.py tests/test_prepare_sroie.py tests/test_measure_ocr.py`.

## Results

### OCR run

- Receipts: train 552, validation 61, test 361. 13 duplicates were removed from train.
- OCR time: 2.21 s per image, 18.4 min in total with 2 workers (Colab CPU).

### Comparison of the settings (50 train receipts)

_To be filled in: table of the 12 combinations (`settings_comparison` in `stats.json`, printed by
section 3 of notebook 03b)._

### Fields found: strict and soft

_To be filled in with the output of notebook 03b._

| field | train strict | train soft | validation strict | validation soft | test strict | test soft |
|---|---|---|---|---|---|---|
| company | | | | | | |
| date | | | | | | |
| address | | | | | | |
| total | | | | | | |

### Three totals that are not found, three types of error

Train receipts, strict measure:

| receipt | expected total | in the OCR text | type of error | recoverable? |
|---|---|---|---|---|
| X00016469619 | 60.30 | the amounts of the right column are missing | **lost text** (probably skipped by the layout analysis, not checked) | no, the information is not in the text |
| X00016469620 | 33.90 | `33,90` | **format**: comma instead of point | yes, accepted by the soft measure |
| X00016469622 | 80.90 | `60.90`, `8091` | **misread digit** | not reliably: nothing says which digit is wrong |

### "tan woon yann"

The OCR text of many receipts starts with `tan woon yann`. This name is written on the images but has
nothing to do with the receipt: it is neither the company nor another expected field. We keep it in
the text, because removing it by hand would be a rule made for this dataset only. Two consequences:

- the LLM has to learn that the first line is not always the company;
- it is a particularity of SROIE that will not appear on other receipts, so our scores partly
  measure how well the model deals with it.

## Limits

- **The strict measure counts a value as not found for a single different character.** Long fields
  such as the address are the most affected, including by a simple comma or period.
- **The strict measure does not convert date formats**: `25/12/2018` and `25-12-2018` are different.
  The soft measure does, except for dates written without separator (`20180304`).
- **The soft measure can accept a wrong value**: in a long address, one wrong digit in the street
  number or postal code stays above the similarity threshold.
- Only exact duplicates are detected. Receipts from the same shop, with the same layout, can be in
  both train and test.
- The receipts are mostly from Malaysia (2016-2018, according to the dataset card): company names,
  addresses and currency are not representative of other countries.
- The reading time per image is measured while one OCR process runs per core.
