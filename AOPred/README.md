# AOPred: Antioxidant Peptide Predictor

AOPred is a deep learning framework for antioxidant peptide prediction based on fused physicochemical features and one-hot encoding features. The model integrates CNN, BiLSTM, and attention mechanisms for binary classification of antioxidant peptides.

## Overview

This project implements a 5-fold cross-validation training pipeline for antioxidant peptide prediction. Each peptide sequence is encoded into a fixed-length feature matrix by combining:

- 5-dimensional physicochemical features
- 20-dimensional one-hot amino acid features

The encoded sequence is then fed into a hybrid neural network consisting of:

- a CNN branch for local pattern extraction
- a BiLSTM + Attention branch for contextual sequence modeling
- a fusion classifier for final prediction

## Features

- Peptide sequence validity checking
- Fixed-length sequence encoding
- CNN + BiLSTM + Attention hybrid model
- 5-fold stratified cross-validation
- Early stopping
- Learning rate scheduling
- Best-model saving based on validation AUC

## Environment

- Python 3.9 or above
- PyTorch
- NumPy
- scikit-learn

Install dependencies:

```bash
pip install -r requirements.txt

Input format

Two text files are required:

positive.txt: positive peptide samples
negative.txt: negative peptide samples

Each line should contain one peptide sequence, for example:
SAGFAPYRPLLP
CSCILHHCTW
FCMHMECME
Notes:

FASTA headers beginning with > will be skipped automatically
only standard 20 amino acids are accepted
invalid or empty sequences will be ignored
Model settings

Default settings in the current implementation:

Maximum sequence length: 30
Feature dimension per residue: 25
Batch size: 128
Learning rate: 1e-3
Weight decay: 1e-4
Early stopping patience: 15
Optimal threshold: 0.519
Number of folds: 5
Training

Run the training script as follows:

python train.py --positive data/positive.txt --negative data/negative.txt --epochs 100 --save_model checkpoints/best_aopred_5fold.pth
Output

The script will output:

fold-wise evaluation metrics
mean ± standard deviation across 5 folds
best model checkpoint saved to the specified path

Metrics include:

Accuracy
Precision
Recall
Specificity
F1-score
MCC
AUC
Project structure
AOPred/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ LICENSE
├─ train.py
├─ data/
│  └─ README.md
├─ examples/
│  ├─ positive_example.txt
│  └─ negative_example.txt
└─ checkpoints/
Notes
Please rename the main training script to train.py before uploading.
It is recommended to keep only one copy of the duplicated scripts in the repository.
Large datasets and trained model weights should not be directly committed to GitHub unless necessary.
Citation

If you use this code in your research, please cite your corresponding paper or thesis.

Example:

@misc{aopred,
  title={AOPred: Antioxidant Peptide Predictor},
  author={Your Name},
  year={2026},
  note={GitHub repository}
}
Contact

For academic use or collaboration, please contact: your_email@example.com


---

# 2）requirements.txt

你的脚本里明确用了 `numpy`、`torch`、`scikit-learn`。:contentReference[oaicite:4]{index=4}

保存为 `requirements.txt`：

```txt
numpy>=1.23
torch>=2.0
scikit-learn>=1.2