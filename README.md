# Assignment 2 — Movie Review Sentiment Classification

This Stage 1 notebook uses TF-IDF and a small PyTorch neural network to classify movie reviews. Label `0` means negative and label `1` means positive.

## Run the notebook

1. Install the dependencies with `python -m pip install -r requirements.txt`.
2. Download `train.csv` and `public_test.csv` from the [assignment folder](https://github.com/judyzhu-gmu/GMU-CYSE-499-004/tree/main/Fall2026/assignment2).
3. Open `stage1_notebook.ipynb` in Jupyter or Google Colab. Put both CSVs in the notebook's working directory. In Colab, upload them through the Files panel.
4. To reproduce training, run all cells in order in a separate working copy. This regenerates the checkpoint and public predictions. CPU is sufficient.
5. To evaluate the submitted model without training, keep the two checkpoint files in
   `model_checkpoint/`. In a fresh session, run the setup below, then run only the
   public evaluation cell (Cell 8).

```python
from pathlib import Path

import joblib
import pandas as pd
import torch
from IPython.display import display
from sklearn.metrics import accuracy_score, confusion_matrix
from torch import nn

checkpoint_dir = Path("model_checkpoint")
```

The public evaluation writes `public_test_predictions.csv` with the columns `id` and `predicted_label`. The submitted public test accuracy is 58.75% (235 of 400 reviews).

## Checkpoint files

- `model_checkpoint/model_weights.pt` contains the trained network weights.
- `model_checkpoint/tfidf_vectorizer.joblib` contains the fitted text vectorizer.

Keep the submitted Stage 1 checkpoint for Stage 2 evaluation.
