# RVL-CDIP subset (document classification)

A small, class-balanced subset of RVL-CDIP used to fine-tune the document-type classifier
(step 1 of the DocSense AI pipeline).

## Source

- Hugging Face dataset: [`chainyo/rvl-cdip`](https://huggingface.co/datasets/chainyo/rvl-cdip),
  pinned at revision `66f430a1252ea1732413a80a56a1b6e8bc74264e`
- Format: Parquet, official splits `train` (319,999 images, 119 files), `val` (40,000, 15 files),
  `test` (40,000, 15 files)
- Original dataset: A. W. Harley, A. Ufkes, K. G. Derpanis, "Evaluation of Deep Convolutional
  Nets for Document Image Classification and Retrieval", ICDAR 2015

## License

The source repository declares `license: other`. RVL-CDIP is a subset of IIT-CDIP, which comes
from the Legacy Tobacco Document Library (UCSF); see the
[UCSF copyright page](https://www.industrydocuments.ucsf.edu/help/copyright/) for terms.

## Classes

Ids and names are read from the dataset features (`features["label"].names`). They differ from
the order used in the original paper.

| id | class | id | class |
|---|---|---|---|
| 0 | advertisement | 8 | memo |
| 1 | budget | 9 | news article |
| 2 | email | 10 | presentation |
| 3 | file folder | 11 | questionnaire |
| 4 | form | 12 | resume |
| 5 | handwritten | 13 | scientific publication |
| 6 | invoice | 14 | scientific report |
| 7 | letter | 15 | specification |

## Sampling method

1. **Index**: read only the `label` column of every Parquet file of the split.
2. **Balanced sampling**: for each class, pick at random one file that contains enough images of
   that class, then pick the requested number of rows at random inside it. A separate random
   generator, seeded with `--seed`, is used for each split.
3. **No mixing between splits**: train images come only from the official `train` split,
   val from `val`, test from `test`.
4. **Preprocessing**: images stay grayscale and are resized so the longest side is 512 px
   (aspect ratio kept), then saved as PNG.
5. Unreadable or corrupt images are skipped and counted in `stats.json`.
6. **Deduplication between splits** (see below).

Output layout (ImageFolder):

```
rvlcdip_subset/
├── train/<class name>/<source file>_<row>.png
├── val/<class name>/...
├── test/<class name>/...
├── manifest.csv   # file, split, label_id, label_name
└── stats.json     # counts per split and class, skipped images, removed duplicates,
                   # seed, source, date, time
```

## Duplicates between splits

The source contains identical images in different official splits. On the first full run
(before deduplication existed), `check_dataset.py` reported **2** duplicates between splits.

Rule applied by `prepare_rvlcdip.py`, after writing the images and before publishing:

- the content of each image is hashed (SHA-256 of mode, size and pixels, the same hash as
  `check_dataset.py`);
- an image of val or test that also exists in train is removed from val/test;
- an image that exists in both val and test is removed from test;
- no replacement image is drawn, so some classes can have 99 images instead of 100.

The removed files and the file each one duplicates are listed under `removed_duplicates` in
`stats.json`. A duplicate between train and an evaluation split would let the model be tested
on an image it was trained on, which inflates the measured accuracy.

Result of the published run: **3 images removed** (1 from val, 2 from test). Final counts:
**8,000 / 1,599 / 1,598** (train / val / test), and `check_dataset.py` then reports 0 duplicates
between splits.

| removed | duplicate of |
|---|---|
| `val/form/val-00003-of-00015_02073.png` | `train/advertisement/train-00001-of-00119_00128.png` |
| `test/advertisement/test-00000-of-00015_01003.png` | `train/advertisement/train-00001-of-00119_00128.png` |
| `test/presentation/test-00009-of-00015_02221.png` | `train/advertisement/train-00001-of-00119_01732.png` |

Why 3 images removed when 2 duplicates were reported: the first version of `check_dataset.py`
counted distinct duplicated *images* (hashes), not files. The image
`train/advertisement/..._00128.png` appeared in all three splits (train, val and test), so it
counted once but required removing two files; the image `..._01732.png` appeared in train and
test, and required removing one file. `check_dataset.py` now lists every pair of files instead.

**Label noise.** Two of these duplicates carry different labels for the same pixels:
`advertisement` (train) vs `form` (val), and `advertisement` (train) vs `presentation` (test).
The source therefore contains labelling errors: some images cannot be classified correctly
whatever the model, which limits the reachable accuracy.

## Size

Requested: 500 images per class for train, 100 for val, 100 for test
(8,000 / 1,600 / 1,600 images before deduplication, **8,000 / 1,599 / 1,598** after).
The actual counts, skipped images,
removed duplicates and run time are recorded in `stats.json` of the published subset.

Measured run time in Colab (CPU runtime): **17.7 min**, the total printed by the notebook for the
published run, against about 70 min estimated locally (about 14 GB to download at the
3.4 MB/s measured on the local connection).

## Publication

The subset is published as a **private** dataset on the Hugging Face Hub:
`aya-achi/rvlcdip-subset`.

## Reproduce

The full run is done in Google Colab with `notebooks/01_prepare_data.ipynb`. Command line:

```bash
export HF_TOKEN=...   # write access, needed only for --push-to-hub
python scripts/prepare_rvlcdip.py --train-per-class 500 --val-per-class 100 \
    --test-per-class 100 --seed 42 --out data/processed/rvlcdip_subset \
    --push-to-hub aya-achi/rvlcdip-subset
python scripts/check_dataset.py --data data/processed/rvlcdip_subset
```

Small local test (one Parquet file read):

```bash
python scripts/prepare_rvlcdip.py --splits train --classes 0 --train-per-class 20 \
    --out data/processed/mini_test
```

## Limits

- Each Parquet file of the source holds a single row group, so reading even one image downloads
  the whole file (about 300 MB). To limit downloads, all images of one class in one split come
  from **a single Parquet file**, i.e. a block of consecutive images of that class.
- The original order of the images inside the source files was not checked, so this block may
  not be a uniform random sample of the class.
- Deduplication only finds **exact** duplicates (identical pixels). Near-duplicates, such as the
  same page scanned again or slightly shifted, are not detected.
