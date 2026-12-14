"""
train.py
--------
Training script for the DeepFake Sentinel classifier.

Run from the src/ directory:
    conda activate deepfake
    cd src
    python train.py

=== CONFIGURATION GUIDE ===
When changing datasets or models, update the config section below.
All tunable parameters are grouped at the top for easy modification.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm
from config import IMAGE_SIZE, MODEL_NAME, TRAIN_DIR, WEIGHTS
from splits import training_sets, save_manifest
from model import DeepfakeClassifier

# ══════════════════════════════════════════════════════════════════
# ▼▼▼  CONFIGURATION — CHANGE THESE WHEN SWITCHING DATASETS  ▼▼▼
# ══════════════════════════════════════════════════════════════════

DROPOUT_RATE = 0.4                         # ← 0.2-0.3 for small data, 0.4-0.6 for large data

# --- Training Hyperparameters ---
EPOCHS        = 10                         # ← Increase to 20-30 for large datasets
BATCH_SIZE    = 10                         # ← reduced from 16 for 300px images on 8GB VRAM
LEARNING_RATE = 1e-4                       # ← 5e-5 for fine-tuning after freeze phase
WEIGHT_DECAY  = 1e-5                       # ← L2 regularization

# --- Advanced Options ---
VAL_SPLIT        = 0.15                    # ← Fraction for validation holdout
NUM_WORKERS      = 2                       # ← 4-8 for faster loading on SSD
USE_CLASS_WEIGHTS = True                   # ← Enable WeightedRandomSampler for imbalanced data
FREEZE_EPOCHS    = 0                       # ← Set to 2-3 to freeze backbone first (recommended for large datasets)
SAVE_PATH        = WEIGHTS

# ══════════════════════════════════════════════════════════════════
# ▲▲▲  END CONFIGURATION  ▲▲▲
# ══════════════════════════════════════════════════════════════════


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    for images, labels in tqdm(loader, desc="Processing Batches", leave=False):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1) # shape (B, 1)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
        # Convert logits to probabilities
        probs = torch.sigmoid(outputs).detach().cpu().numpy()
        all_preds.extend(probs)
        all_targets.extend(labels.cpu().numpy())
        
    epoch_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, (np.array(all_preds) >= 0.5).astype(int))
    try:
        auc = roc_auc_score(all_targets, all_preds)
    except ValueError:
        auc = 0.0 # If only one class is present in batch
        
    return epoch_loss, acc, auc

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            
            probs = torch.sigmoid(outputs).detach().cpu().numpy()
            all_preds.extend(probs)
            all_targets.extend(labels.cpu().numpy())
            
    epoch_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, (np.array(all_preds) >= 0.5).astype(int))
    try:
        auc = roc_auc_score(all_targets, all_preds)
    except ValueError:
        auc = 0.0
        
    return epoch_loss, acc, auc

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"{'='*60}")
    print(f"  DEEPFAKE SENTINEL — Training Pipeline")
    print(f"{'='*60}")
    print(f"  Device:     {device}")
    print(f"  Model:      {MODEL_NAME}")
    print(f"  Image Size: {IMAGE_SIZE}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Epochs:     {EPOCHS}")
    print(f"  LR:         {LEARNING_RATE}")
    print(f"  Dropout:    {DROPOUT_RATE}")
    print(f"  Val Split:  {VAL_SPLIT}")
    print(f"{'='*60}\n")
    
    # Check data paths
    if not os.path.exists(TRAIN_DIR):
        print("ERROR: Processed data not found! Please run extract_faces.py first.")
        print(f"Expected directory: {os.path.abspath(TRAIN_DIR)}")
        return
        
    train_ds, val_ds, manifest = training_sets(TRAIN_DIR, VAL_SPLIT)
    print(f"[Split] Train: {len(train_ds)}  |  Validation: {len(val_ds)}")
    sampler = None
    if USE_CLASS_WEIGHTS:
        labels = [train_ds.dataset.labels[i] for i in train_ds.indices]
        counts = np.bincount(labels)
        sampler = WeightedRandomSampler([1 / counts[label] for label in labels], len(labels))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=sampler is None,
                              sampler=sampler, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # Initialize Model, Loss, Optimizer
    model = DeepfakeClassifier(
        model_name=MODEL_NAME,
        pretrained=True,
        num_classes=1,
        dropout_rate=DROPOUT_RATE
    )
    model = model.to(device)
    
    total_params, trainable_params = model.get_param_count()
    print(f"\n[Model] {MODEL_NAME}")
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  Feature dim:      {model.in_features}")
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # Learning Rate Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    # Create models directory
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    best_metric = float('inf')  # Track best val_loss (or train_loss as fallback)
    
    print("\nStarting Training Loop...")
    print("-" * 60)
    
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # Optional backbone freezing for initial epochs
        if FREEZE_EPOCHS > 0:
            if epoch < FREEZE_EPOCHS:
                model.freeze_backbone(True)
                phase = "HEAD-ONLY"
            elif epoch == FREEZE_EPOCHS:
                model.freeze_backbone(False)
                # Reset optimizer with lower LR for full fine-tuning
                optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE * 0.1, weight_decay=WEIGHT_DECAY)
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
                phase = "FULL (unfrozen)"
            else:
                phase = "FULL"
        else:
            phase = "FULL"
        
        train_loss, train_acc, train_auc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        end_time = time.time()
        
        # Validation
        val_loss, val_acc, val_auc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        metric_to_track = val_loss
        
        print(f"Epoch {epoch+1}/{EPOCHS} [{phase}] | Time: {end_time - start_time:.1f}s")
        print(f"  Train → Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | AUC: {train_auc:.4f}")
        print(f"  Val   → Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | AUC: {val_auc:.4f}")

        # Save best model
        if metric_to_track < best_metric:
            best_metric = metric_to_track
            torch.save(model.state_dict(), SAVE_PATH)
            save_manifest(SAVE_PATH, manifest)
            print(f"  ✓ Saved best model to {SAVE_PATH}  (metric: {best_metric:.4f})")
        print()
    
    print("=" * 60)
    print(f"Training complete. Best metric: {best_metric:.4f}")
    print(f"Model saved to: {os.path.abspath(SAVE_PATH)}")
    print("=" * 60)

if __name__ == '__main__':
    main()
