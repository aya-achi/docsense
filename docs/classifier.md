# Document type classifier

Step 1 of the DocSense AI pipeline: predict the type of a document image among the 16 RVL-CDIP
classes. Data: the private subset `aya-achi/rvlcdip-subset` (8,000 / 1,599 / 1,598 images,
see [data.md](data.md)).

## Models

Two ImageNet-pretrained models, compared under the same protocol:

| model | type | ImageNet head |
|---|---|---|
| `microsoft/resnet-50` | convolutional network (CNN) | replaced by a 16-class head |
| `google/vit-base-patch16-224` | Vision Transformer | replaced by a 16-class head |

The 1,000-class ImageNet head does not match our 16 classes, so it is dropped and a new head is
initialised (`ignore_mismatched_sizes=True`); the rest of the network keeps its pretrained weights.

### Why no DiT and no model already fine-tuned on RVL-CDIP

Document models such as DiT were pretrained on IIT-CDIP, a large collection of scanned documents,
and most public checkpoints already fine-tuned on RVL-CDIP are built on such models. RVL-CDIP is a
subset of IIT-CDIP, so these models have already seen our **test** images during pretraining
(even without labels). Their test score would be optimistic and would not measure how well the
model generalises to new documents. A checkpoint already fine-tuned on RVL-CDIP would also skip the
work this step is meant to show. ResNet-50 and ViT were pretrained on ImageNet (natural photos),
which does not contain our images.

## Preprocessing

- Grayscale page converted to RGB by copying the gray channel 3 times (the pretrained models
  expect 3 channels).
- **The whole page is resized to 224x224 without keeping its aspect ratio.** A portrait page is
  therefore squeezed horizontally. Why: the ResNet-50 image processor would resize the short side
  and then cut a central square, which removes the top and bottom of the page (header, footer),
  i.e. the parts that best identify an invoice, a letter or a memo. Squeezing keeps the whole page
  layout, which matters more for document type than the exact proportions. Both models get the
  same input, which keeps the comparison fair.
- Normalisation with the mean and standard deviation of each base model's image processor.

### Augmentation (train only)

- rotation of at most 3 degrees, with white fill (paper background): scans are often slightly tilted;
- light random crop keeping 90-100% of the area: small shifts and margins;
- **no horizontal flip**: a mirrored document does not exist in real life and its text would be
  unreadable, so it would teach the model something false.

Validation and test images get no augmentation.

## Training and model selection

- Hugging Face `Trainer`, AdamW, 5 epochs, linear schedule with 10% warmup, weight decay 0.01,
  batch size 32, seed 42, fp16 on GPU.
- Learning rate: 2e-4 for ResNet-50, 5e-5 for ViT. These are common starting values (a CNN usually
  accepts a higher rate than a transformer), **not tuned**.
- The model is evaluated on the validation split after each epoch; the checkpoint with the best
  validation accuracy is kept, then reloaded and checked (see below).
- The **test split is used once**, at the very end, on the selected checkpoint: accuracy, macro F1,
  per-class report and confusion matrix. Choosing epochs or hyperparameters on the test split would
  make its score optimistic.
- Baseline: always predicting the most frequent training class.
- Tracking: MLflow, in the local folder `mlruns/` (SQLite backend `mlruns/mlflow.db`, files in
  `mlruns/artifacts/`; MLflow 3 no longer accepts the old plain-folder backend by default).
  View with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

### Reloading the best checkpoint

We do not use the Trainer's `load_best_model_at_end`. In transformers 5.x the ViT layers were renamed
(`vit.encoder.layer.0.attention.attention.query` became `vit.layers.0.attention.q_proj`), but
checkpoints are still saved with the old names. `from_pretrained` converts the names when loading;
the Trainer (5.26) loads the file directly with `strict=False`, so the 192 encoder tensors of
ViT-base do not match any name and are skipped with only a warning. The encoder would stay at the
last epoch while the rest of the model (embeddings, final norm, head) comes from the best epoch.
ResNet-50 was not renamed and is not affected, but both models use the same code.

The script therefore:

1. reloads the best checkpoint with `from_pretrained` and stops if any weight is missing or unexpected;
2. evaluates it again on validation and stops if the accuracy differs by more than 0.001 from the
   best one recorded during training;
3. saves `best_model/`, reloads it and checks the weights and the class names.

These checks run before the test split is used.

## Reproduce

Training runs in Google Colab on a T4 GPU with `notebooks/02_train_classifier.ipynb`.

```bash
export HF_TOKEN=...
python scripts/train_classifier.py --model microsoft/resnet-50 --lr 2e-4 --epochs 5 \
    --out outputs/resnet50 --push-to-hub aya-achi/docsense-classifier-resnet50
python scripts/train_classifier.py --model google/vit-base-patch16-224 --lr 5e-5 --epochs 5 \
    --out outputs/vit --push-to-hub aya-achi/docsense-classifier-vit
```

Local test without heavy download (tiny random model, fake images): `pytest tests/test_train_classifier.py`.

## Results

Run in Google Colab, 5 epochs per model, with the checked checkpoint reloading described above.

| model | val accuracy | val F1 macro | test accuracy | test F1 macro | train time | GPU |
|---|---|---|---|---|---|---|
| ResNet-50 | 0.6742 | 0.6720 | 0.6990 | 0.6982 | 5.8 min | T4 |
| **ViT-base (selected)** | **0.7642** | **0.7651** | **0.7822** | **0.7833** | 8.0 min | T4 |

Majority-class baseline (test accuracy): 0.062.

Total notebook time: 23.7 min (installation, mini-run, both trainings, comparison).

### Interpretation

- **ViT-base is selected for the pipeline**: it has the best validation accuracy, and the test split
  confirms the ranking. Both models are far above the baseline.
- A possible explanation is that self-attention lets ViT relate distant parts of the page from the
  first layers, which may help it capture the global layout. This was not tested separately.
- **The gap cannot be attributed to the architecture alone**: the learning rates (2e-4 for ResNet-50,
  5e-5 for ViT) are common starting values that were not tuned. ResNet-50 might do better with
  another setting.
- Label noise in RVL-CDIP (identical images with different labels, see [data.md](data.md)) limits
  the reachable accuracy for any model.

Per-class results and confusion matrices are in the `results.json` and `confusion_matrix.png` files
of each published model.

Published models (private): `aya-achi/docsense-classifier-resnet50`, `aya-achi/docsense-classifier-vit`.
