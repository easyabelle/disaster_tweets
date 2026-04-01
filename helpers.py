from torchmetrics.classification import BinaryF1Score, BinaryAccuracy

import torch, torch.nn as nn, torch.utils.data as tud
import matplotlib.pyplot as plt
import pandas as pd
import random
import numpy as np

def set_seed(seed=12):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def f1_sweep(probs, labels, device):
    max_F1 = 0
    optimal_threshold = 0.25
    F1_metric = BinaryF1Score().to(device)

    for threshold in np.arange(0.0, 1.0, 0.05):
        preds = probs > threshold
        F1_metric.reset()
        current_F1 = F1_metric(preds, labels)
        if current_F1 > max_F1:
            max_F1 = current_F1
            optimal_threshold = threshold

    for threshold in np.arange(max(0, optimal_threshold-0.1), min(1.0, optimal_threshold+0.1), 0.01):
        preds = probs > threshold
        F1_metric.reset()
        current_F1 = F1_metric(preds, labels)
        if current_F1 > max_F1:
            max_F1 = current_F1
            optimal_threshold = threshold

    return (max_F1.item(), optimal_threshold)

def train_epoch(model, train_loader, loss_function, optimizer, device):
    model.train()
    running_loss = 0.0

    for batch, labels in train_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = labels.to(device, dtype=torch.float32)
        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask)
        loss = loss_function(outputs.squeeze(1), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * input_ids.size(0)
    epoch_loss = running_loss / len(train_loader.dataset)
    return epoch_loss

def validation_epoch(model, val_loader, loss_function, device):
    model.eval()
    running_val_loss = 0.0
    preds = []
    targets = []

    with torch.no_grad():
        for batch, labels in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = labels.to(device, dtype=torch.float32)
            logits = model(input_ids, attention_mask).squeeze(1)

            val_loss = loss_function(logits, labels)
            running_val_loss += val_loss.item() * input_ids.size(0)
            preds.append(torch.sigmoid(logits))
            targets.append(labels.int())

    preds = torch.cat(preds)
    targets = torch.cat(targets)
    epoch_f1, thr = f1_sweep(preds, targets, device)
    acc = BinaryAccuracy(threshold=thr).to(device)
    epoch_accuracy = acc(preds, targets).item()
    epoch_loss = running_val_loss / len(val_loader.dataset)
    return epoch_loss, epoch_f1, epoch_accuracy, thr

def get_val_preds(model, val_loader, device):
    model.eval()
    preds = []
    targets = []

    with torch.no_grad():
        for batch, labels in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = labels.to(device, dtype=torch.float32)
            logits = model(input_ids, attention_mask).squeeze(1)
            preds.append(torch.sigmoid(logits))
            targets.append(labels.int())

    preds = torch.cat(preds)
    targets = torch.cat(targets)
    return preds, targets

def plot_losses(train_losses: list, val_losses: list):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker='o', linewidth=2, markersize=6, label='Train Loss')
    plt.plot(range(1, len(val_losses) + 1), val_losses, marker='s', linewidth=2, markersize=6, label='Val Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss Over Epochs', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def plot_val_metrics(f1_scores: list, accuracies:list):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # F1 Score subplot
    ax1.plot(range(1, len(f1_scores) + 1), f1_scores, marker='o', linewidth=2, markersize=6, color='green', label='F1 Score')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('F1 Score', fontsize=12)
    ax1.set_title('F1 Score Over Epochs', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Accuracy subplot
    ax2.plot(range(1, len(accuracies) + 1), accuracies, marker='s', linewidth=2, markersize=6, color='blue', label='Accuracy')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Accuracy Over Epochs', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def create_submission(models, test, test_loader, device, best_threshold, suffix = ''):
    # Generate predictions for test set
    pred_vectors = []
    for model in models:
        model = model.to(device)
        model.eval()
        test_preds = []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                logits = model(input_ids, attention_mask).squeeze(1)
                probs = torch.sigmoid(logits)
                test_preds.append(probs)

        test_preds = torch.cat(test_preds).cpu().numpy()
        pred_vectors.append(test_preds)

    
    # Apply best threshold from validation
    preds = np.column_stack(pred_vectors)
    print(preds[:4])
    preds = np.average(preds, axis=1)
    print(preds[:4])
    test_predictions = (preds > best_threshold).astype(int)

    # Create submission file
    submission = pd.DataFrame({
        'id': test['id'],
        'target': test_predictions
    })

    submission_path = f'./sub/submission_{suffix}.csv'
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to {submission_path}")
    print(f"Predictions distribution: {pd.Series(test_predictions).value_counts().to_dict()}")
    submission.head()