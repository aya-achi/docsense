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
| total | comma and point are equivalent, spaces inside the amount and the currency are ignored (`33,90` = `33.90` = `RM33.90`); the amount must still stand alone |
| company, address | punctuation and spaces are ignored, then fuzzy similarity: rapidfuzz `partial_ratio` >= 90 with the best passage of the text |
| date | same date in another format (`25/12/2018`, `25-12-2018`, `25.12.18`, `25 DEC 2018`); day first, month first only when day first is impossible |

For company and address, the **whole expected value** is searched in the **whole OCR text**, line breaks
ignored, never a short OCR line inside the expected value. `AIK HUAT HARDWARE` alone does not validate
`AIK HUAT HARDWARE ENTERPRISE (SETIA ALAM) SDN BHD` (tested).

A misread digit is never accepted in a total or a date: `60.90` is not `80.90`.

**How the rules are chosen.** Only on train and validation: the script shows the values accepted by
the soft measure only, with the exact passage that was accepted, and the effect of the similarity threshold. It also looks for each value in the
text of **another** receipt, to count how often it is found by chance. A looser rule always finds
more values, so this control is needed to see when it becomes too loose. Test is measured once, with
`--final`, when the rules are fixed.
The rules were fixed (threshold 90) after reading the train and validation output, and only then was
the soft measure run on test.

**How to read the two bounds.**

- **Strict** = a model that only **copies** the OCR text.
- **Soft** = a model that also **fixes small errors**: it rewrites `33,90` as `33.90`, changes a date
  format or repairs a wrong letter in a company name.
- The real ceiling is expected **between the two**. The strict bound is pessimistic, because an LLM can
  fix small errors. The soft bound is optimistic, above all for the address (see
  [below](#the-soft-bound-is-optimistic-for-the-address)).
- These are estimates, not absolute limits: a value that is present is not always easy to pick, since a
  receipt shows several dates and amounts.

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

Percentage of receipts where the field is found (strict measure), and OCR time per image in Colab:

| psm | scale | binarize | company | date | address | total | mean | seconds per image |
|---|---|---|---|---|---|---|---|---|
| 3 | 1 | no | 60.0 | 72.0 | 24.0 | 70.0 | 56.5 | 2.56 |
| **4** | **1** | **no** | **62.0** | **76.0** | **24.0** | **70.0** | **58.0** | **2.47** |
| 6 | 1 | no | 54.0 | 72.0 | 14.0 | 80.0 | 55.0 | 2.3 |
| 3 | 2 | no | 52.0 | 74.0 | 24.0 | 74.0 | 56.0 | 7.05 |
| 4 | 2 | no | 52.0 | 72.0 | 24.0 | 72.0 | 55.0 | 7.2 |
| 6 | 2 | no | 42.0 | 76.0 | 16.0 | 76.0 | 52.5 | 5.45 |
| 3 | 1 | yes | 54.0 | 72.0 | 16.0 | 60.0 | 50.5 | 2.5 |
| 4 | 1 | yes | 54.0 | 64.0 | 16.0 | 62.0 | 49.0 | 2.37 |
| 6 | 1 | yes | 46.0 | 66.0 | 4.0 | 76.0 | 48.0 | 2.15 |
| 3 | 2 | yes | 46.0 | 54.0 | 14.0 | 66.0 | 45.0 | 5.8 |
| 4 | 2 | yes | 44.0 | 60.0 | 16.0 | 68.0 | 47.0 | 5.95 |
| 6 | 2 | yes | 44.0 | 64.0 | 6.0 | 70.0 | 46.0 | 4.89 |

- Binarization lowers the mean in every case; enlarging does not raise the best mean and takes more than
  twice as long. Neither is used.
- psm 4 has the best mean, but its lead over psm 3 is small (58.0 against 56.5 on 50 receipts).
- psm 6 finds the total more often (80% against 70%) but loses on company and address. The choice is
  a compromise over the four fields, not the best setting for each one.

### Fields found, strict measure (full run)

| field | train | validation | test |
|---|---|---|---|
| company | 51.3% (283/552) | 54.1% (33/61) | 57.1% (206/361) |
| date | 72.6% (401/552) | 65.6% (40/61) | 72.3% (261/361) |
| address | 30.7% (169/551) | 44.3% (27/61) | 32.1% (116/361) |
| total | 71.3% (393/551) | 73.8% (45/61) | 73.4% (265/361) |

### Strict and soft measures

| field | train strict | train soft | validation strict | validation soft | test strict | test soft |
|---|---|---|---|---|---|---|
| company | 51.3% | 81.3% | 54.1% | 85.2% | 57.1% | 80.3% |
| date | 72.6% | 75.5% | 65.6% | 68.9% | 72.3% | 74.0% |
| address | 30.7% | 86.6% | 44.3% | 86.9% | 32.1% | 85.6% |
| total | 71.3% | 77.3% | 73.8% | 82.0% | 73.4% | 79.5% |

Annotated receipts: 552 in train (551 for address and total), 61 in validation, 361 in test.

- Company and address gain the most: their errors are mostly punctuation or a few wrong letters
  (`SANYO` for `SANYU`, `SON BHD` for `SDN BHD`).
- Date and total gain little: when they are not found, the digits are usually lost or misread, which no
  formatting rule can repair. **They are the fields most limited by the OCR.**
- The soft results on test are close to those on train, although the rules were chosen without test.
- Validation has only 61 receipts: one receipt is worth about 1.6 points.

### Similarity threshold (train + validation)

| threshold | company found | company in another receipt | address found | address in another receipt |
|---|---|---|---|---|
| 80 | 554/613 | 1/591 | 557/612 | 3/590 |
| 85 | 524/613 | 1/591 | 549/612 | 3/590 |
| **90** | **501/613** | **1/591** | **530/612** | **2/590** |
| 95 | 396/613 | 0/591 | 474/612 | 1/590 |
| 100 | 337/613 | 0/591 | 277/612 | 0/590 |

The threshold is fixed at 90: very few values are found by chance in another receipt.

### Values found by chance

| field | found in another receipt |
|---|---|
| date | 0/611 |
| total | 9/607 |

The 9 totals are amounts that are really written on the other receipts: change, cash given, prices of
items. The rule reads them correctly, but they are not the total of these receipts. The same thing can
happen **inside the right receipt**: the total line may be misread while another line shows the same
amount. "Total found" therefore means "this amount is written somewhere in the text", not "the total
line was read correctly".

### The soft bound is optimistic for the address

The fuzzy similarity looks at the whole string, so a few wrong digits in a long address weigh little:

- two neighbouring addresses in Permas that differ only by their numbers are accepted as the same;
- misread postal codes are accepted (`53200` read as `63200`).

For a reader, these addresses are wrong. The real share of correct addresses is therefore lower than
the soft percentage.

### Seller and customer on the same document

X51006556825 is an invoice from Gardenia addressed to Makassar Fresh Market: the text contains **two
companies**, the seller and the customer. The expected `company` is the seller. The LLM will have to
learn to extract the seller, and finding a company name in the text is not enough to be right.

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
