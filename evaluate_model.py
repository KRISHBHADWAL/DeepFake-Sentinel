"""
evaluate_model.py
-----------------
Evaluates the trained DeepFake Sentinel model on the validation split.
Produces: AUC-ROC, Accuracy, Precision, Recall, F1, Confusion Matrix.

Run:
    conda activate deepfake
    cd Deepfake_app-main
    python evaluate_model.py

These numbers go directly into the final report.
"""

import os
import sys
import json
import torch
import numpy as np
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Add src to path so we can import project modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from dataset import DeepfakeDataset
from model import DeepfakeClassifier

# ── Configuration (must match train.py) ──────────────────────────
TRAIN_DIR    = os.path.join('processed_data', 'train')
MODEL_PATH   = os.path.join('models', 'best_deepfake_model.pth')
MODEL_NAME   = 'tf_efficientnetv2_s'
IMAGE_SIZE   = 300
DROPOUT_RATE = 0.4
VAL_SPLIT    = 0.15
BATCH_SIZE   = 10
NUM_WORKERS  = 2
SEED         = 42          # fixed seed for reproducible train/val split
# ─────────────────────────────────────────────────────────────────


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"{'='*60}")
    print(f"  DEEPFAKE SENTINEL — Model Evaluation")
    print(f"{'='*60}")
    print(f"  Device:     {device}")
    print(f"  Model:      {MODEL_NAME}")
    print(f"  Weights:    {MODEL_PATH}")
    print(f"  Image Size: {IMAGE_SIZE}")
    print(f"{'='*60}\n")

    # Verify paths
    if not os.path.exists(TRAIN_DIR):
        print(f"ERROR: Data directory not found: {os.path.abspath(TRAIN_DIR)}")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model weights not found: {os.path.abspath(MODEL_PATH)}")
        return

    # Load full dataset
    full_ds = DeepfakeDataset(TRAIN_DIR, is_train=False, image_size=IMAGE_SIZE)
    print(f"Total images: {len(full_ds)}")

    # Reproduce the exact same train/val split used during training
    # We use a fixed seed to ensure the val set is truly the same holdout
    generator = torch.Generator().manual_seed(SEED)
    val_size   = int(len(full_ds) * VAL_SPLIT)
    train_size = len(full_ds) - val_size
    _, val_ds  = random_split(full_ds, [train_size, val_size], generator=generator)

    print(f"Validation set: {len(val_ds)} images")
    print(f"(Train set was: {train_size} images — not evaluated here)\n")

    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    # Load model
    model = DeepfakeClassifier(
        model_name=MODEL_NAME,
        pretrained=False,
        num_classes=1,
        dropout_rate=DROPOUT_RATE,
    )
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    total_params, trainable_params = model.get_param_count()
    print(f"[Model] {MODEL_NAME}")
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}\n")

    # ── Inference on validation set ──────────────────────────────
    all_probs   = []
    all_targets = []

    print("Running evaluation...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(val_loader):
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_targets.extend(labels.numpy().flatten())

            if (batch_idx + 1) % 100 == 0:
                print(f"  Processed {(batch_idx+1) * BATCH_SIZE} / {len(val_ds)} images")

    all_probs   = np.array(all_probs)
    all_targets = np.array(all_targets).astype(int)
    all_preds   = (all_probs > 0.5).astype(int)

    # ── Compute Metrics ──────────────────────────────────────────
    auc       = roc_auc_score(all_targets, all_probs)
    acc       = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, zero_division=0)
    recall    = recall_score(all_targets, all_preds, zero_division=0)
    f1        = f1_score(all_targets, all_preds, zero_division=0)
    cm        = confusion_matrix(all_targets, all_preds)

    # ── Display Results ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  EVALUATION RESULTS — Validation Set ({len(val_ds)} images)")
    print(f"{'='*60}")
    print(f"  AUC-ROC:   {auc:.4f}")
    print(f"  Accuracy:  {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted Real  Predicted Fake")
    print(f"  Actual Real:    {cm[0][0]:>12}   {cm[0][1]:>12}")
    print(f"  Actual Fake:    {cm[1][0]:>12}   {cm[1][1]:>12}")
    print(f"{'='*60}")

    print(f"\n  Classification Report:")
    print(classification_report(all_targets, all_preds, target_names=['Real', 'Fake']))

    # ── Save results to JSON for report generation ───────────────
    results = {
        'val_size':  int(len(val_ds)),
        'auc_roc':   round(float(auc), 4),
        'accuracy':  round(float(acc), 4),
        'precision': round(float(precision), 4),
        'recall':    round(float(recall), 4),
        'f1_score':  round(float(f1), 4),
        'confusion_matrix': {
            'true_negative':  int(cm[0][0]),
            'false_positive': int(cm[0][1]),
            'false_negative': int(cm[1][0]),
            'true_positive':  int(cm[1][1]),
        },
        'model_name': MODEL_NAME,
        'image_size': IMAGE_SIZE,
        'threshold':  0.5,
    }

    output_json = os.path.join('models', 'evaluation_results.json')
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {os.path.abspath(output_json)}")
    print("Use these numbers in your final report!")


if __name__ == '__main__':
    main()
