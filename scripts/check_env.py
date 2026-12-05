"""Print the versions of the main tools so we know the environment is ready."""

import sys

import datasets
import mlflow
import peft
import pytesseract
import torch
import transformers

print(f"Python       : {sys.version.split()[0]}")
print(f"torch        : {torch.__version__}")
print(f"transformers : {transformers.__version__}")
print(f"datasets     : {datasets.__version__}")
print(f"peft         : {peft.__version__}")
print(f"mlflow       : {mlflow.__version__}")

cuda = torch.cuda.is_available()
print(f"CUDA         : {cuda}")
if cuda:
    print(f"GPU          : {torch.cuda.get_device_name(0)}")

try:
    print(f"Tesseract    : {pytesseract.get_tesseract_version()}")
except pytesseract.TesseractNotFoundError:
    print("Tesseract    : NOT FOUND (install the tesseract binary and add it to PATH)")
