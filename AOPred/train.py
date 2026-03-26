#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AOPred: Antioxidant Peptide Predictor
"""

import os
import copy
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score
)

# ======================
# 配置参数
# ======================
MAX_LEN = 30
FEATURE_DIM = 25
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 15
OPTIMAL_THRESHOLD = 0.519
N_SPLITS = 5
RANDOM_SEED = 42

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)

# 5维理化特征
PHYS_ARRAY = np.array([
    [0.62, 0.0, 0.47, 0.0, 0.0],    # A
    [0.29, 0.0, 0.58, 0.33, 0.0],   # C
    [-0.90, -1.0, 0.59, 1.0, 0.0],  # D
    [-0.74, -1.0, 0.74, 1.0, 0.0],  # E
    [1.19, 0.0, 0.95, 0.0, 1.0],    # F
    [0.48, 0.0, 0.0, 0.0, 0.0],     # G
    [-0.40, 0.5, 0.82, 0.33, 0.0],  # H
    [1.38, 0.0, 0.94, 0.0, 0.0],    # I
    [-1.50, 1.0, 0.92, 1.0, 0.0],   # K
    [1.06, 0.0, 0.92, 0.0, 0.0],    # L
    [0.64, 0.0, 0.85, 0.33, 0.0],   # M
    [-0.78, 0.0, 0.63, 1.0, 0.0],   # N
    [0.12, 0.0, 0.62, 0.0, 0.0],    # P
    [-0.85, 0.0, 0.74, 1.0, 0.0],   # Q
    [-2.53, 1.0, 0.93, 1.0, 0.0],   # R
    [-0.18, 0.0, 0.38, 1.0, 0.0],   # S
    [-0.05, 0.0, 0.53, 1.0, 0.0],   # T
    [1.08, 0.0, 0.77, 0.0, 0.0],    # V
    [0.81, 0.0, 1.08, 0.0, 1.0],    # W
    [0.26, 0.0, 0.96, 0.33, 1.0]    # Y
], dtype=np.float32)

ONE_HOT_MATRIX = np.eye(len(AA_ORDER), dtype=np.float32)
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_specificity(y_true, y_pred):
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return 0.0 if (tn + fp) == 0 else tn / (tn + fp)


def read_sequences(txt_file):
    if not os.path.exists(txt_file):
        raise FileNotFoundError(f"文件不存在: {txt_file}")

    valid_seqs = []
    with open(txt_file, 'r', encoding='utf-8') as f:
        for line in f:
            seq = line.strip().upper()
            if not seq or seq.startswith(">"):
                continue
            if len(seq) >= 2 and all(c in VALID_AA for c in seq):
                valid_seqs.append(seq)

    print(f"从 {txt_file} 读取到 {len(valid_seqs)} 条有效序列")
    return valid_seqs


def encode_sequence(seq):
    if not seq:
        return None

    features = []
    for aa in seq[:MAX_LEN]:
        if aa not in VALID_AA:
            return None
        idx = AA_TO_IDX[aa]
        phys = PHYS_ARRAY[idx].tolist()
        one_hot = ONE_HOT_MATRIX[idx].tolist()
        features.append(phys + one_hot)

    padded = features + [[0.0] * FEATURE_DIM] * (MAX_LEN - len(features))
    return padded


def build_dataset(pos_file, neg_file):
    pos = read_sequences(pos_file)
    neg = read_sequences(neg_file)

    seqs = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)

    X, y = [], []
    for seq, label in zip(seqs, labels):
        encoded = encode_sequence(seq)
        if encoded is not None:
            X.append(encoded)
            y.append(label)

    if len(X) == 0:
        raise ValueError("没有可用的有效样本。")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    print(f"最终数据集大小: {len(X)}")
    print(f"正样本数: {np.sum(y == 1)}")
    print(f"负样本数: {np.sum(y == 0)}")
    return X, y


class AntioxidantPeptideClassifier(nn.Module):
    def __init__(self, feature_dim=25, embed_dim=64, lstm_hidden=64):
        super().__init__()

        self.embedding = nn.Linear(feature_dim, embed_dim)

        # CNN branch
        self.conv1 = nn.Conv1d(embed_dim, 128, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(128, 64, kernel_size=3, padding=1)

        # BiLSTM + Attention branch
        self.lstm = nn.LSTM(
            embed_dim,
            lstm_hidden,
            batch_first=True,
            bidirectional=True
        )
        self.attention_lstm = nn.Linear(lstm_hidden * 2, 1)

        # Fusion classifier
        self.fc_fusion = nn.Sequential(
            nn.Linear(64 + lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x_emb = self.embedding(x)  # [B, L, 64]

        # CNN branch
        x_cnn = x_emb.transpose(1, 2)         # [B, 64, L]
        x_cnn = F.relu(self.conv1(x_cnn))     # [B, 128, L]
        x_cnn = F.relu(self.conv2(x_cnn))     # [B, 64, L]
        x_cnn = torch.mean(x_cnn, dim=2)      # [B, 64]

        # BiLSTM + Attention branch
        x_lstm, _ = self.lstm(x_emb)          # [B, L, 128]
        attn_weights = F.softmax(self.attention_lstm(x_lstm), dim=1)  # [B, L, 1]
        x_lstm_att = torch.sum(x_lstm * attn_weights, dim=1)          # [B, 128]

        # Fusion
        x_fused = torch.cat([x_cnn, x_lstm_att], dim=1)               # [B, 192]
        logits = self.fc_fusion(x_fused).squeeze(-1)                  # [B]
        return logits


def evaluate_model(model, X_val, y_val, device, threshold=OPTIMAL_THRESHOLD):
    model.eval()

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(X_val_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()

    preds = (probs >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_val, preds),
        "precision": precision_score(y_val, preds, zero_division=0),
        "recall": recall_score(y_val, preds, zero_division=0),
        "specificity": calculate_specificity(y_val, preds),
        "f1": f1_score(y_val, preds, zero_division=0),
        "mcc": matthews_corrcoef(y_val, preds),
        "auc": roc_auc_score(y_val, probs)
    }
    return metrics


def train_one_fold(X_train, y_train, X_val, y_val, device, epochs):
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = AntioxidantPeptideClassifier().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5
    )

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).to(device)

    best_state = None
    best_val_loss = float("inf")
    early_stop_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = criterion(val_logits, y_val_tensor).item()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        if early_stop_counter >= EARLY_STOPPING_PATIENCE:
            print("早停触发。")
            break

    model.load_state_dict(best_state)
    metrics = evaluate_model(model, X_val, y_val, device, OPTIMAL_THRESHOLD)
    return model, metrics


def main():
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    parser = argparse.ArgumentParser(description="AOPred 5-fold only")
    parser.add_argument("--positive", type=str, required=True, help="正样本文件")
    parser.add_argument("--negative", type=str, required=True, help="负样本文件")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--save_model", type=str, default="best_aopred_5fold.pth", help="最佳模型保存路径")
    args = parser.parse_args()

    X, y = build_dataset(args.positive, args.negative)

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    all_metrics = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "specificity": [],
        "f1": [],
        "mcc": [],
        "auc": []
    }

    best_fold_auc = -1.0
    best_model_state = None

    print("\n开始五折交叉验证训练...\n")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"========== Fold {fold}/{N_SPLITS} ==========")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model, metrics = train_one_fold(
            X_train, y_train,
            X_val, y_val,
            device=device,
            epochs=args.epochs
        )

        for k in all_metrics:
            all_metrics[k].append(metrics[k])

        print("当前fold结果：")
        print(f"  Accuracy:    {metrics['accuracy']:.4f}")
        print(f"  Precision:   {metrics['precision']:.4f}")
        print(f"  Recall:      {metrics['recall']:.4f}")
        print(f"  Specificity: {metrics['specificity']:.4f}")
        print(f"  F1-score:    {metrics['f1']:.4f}")
        print(f"  MCC:         {metrics['mcc']:.4f}")
        print(f"  AUC:         {metrics['auc']:.4f}\n")

        if metrics["auc"] > best_fold_auc:
            best_fold_auc = metrics["auc"]
            best_model_state = copy.deepcopy(model.state_dict())

    print("========== 五折交叉验证平均结果 ==========")
    for k, v in all_metrics.items():
        print(f"{k.capitalize():<12}: {np.mean(v):.4f} ± {np.std(v):.4f}")

    torch.save(best_model_state, args.save_model)
    print(f"\n最佳fold模型已保存到: {args.save_model}")


if __name__ == "__main__":
    main()