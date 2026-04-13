from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchmetrics.classification import BinaryAccuracy, BinaryF1Score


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

    for threshold in np.arange(max(0, optimal_threshold - 0.1), min(1.0, optimal_threshold + 0.1), 0.01):
        preds = probs > threshold
        F1_metric.reset()
        current_F1 = F1_metric(preds, labels)
        if current_F1 > max_F1:
            max_F1 = current_F1
            optimal_threshold = threshold

    return (max_F1.item(), optimal_threshold)


def get_logits(outputs):
    return outputs.logits if hasattr(outputs, "logits") else outputs


def train_epoch(model, train_loader, loss_function, optimizer, device):
    model.train()
    running_loss = 0.0

    for batch, labels in train_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = labels.to(device, dtype=torch.float32)
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = get_logits(outputs).squeeze(-1)
        loss = loss_function(logits, labels)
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
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = labels.to(device, dtype=torch.float32)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = get_logits(outputs).squeeze(-1)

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
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = labels.to(device, dtype=torch.float32)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = get_logits(outputs).squeeze(-1)
            preds.append(torch.sigmoid(logits))
            targets.append(labels.int())

    preds = torch.cat(preds)
    targets = torch.cat(targets)
    return preds, targets


def plot_losses(train_losses: list, val_losses: list):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker="o", linewidth=2, markersize=6, label="Train Loss")
    plt.plot(range(1, len(val_losses) + 1), val_losses, marker="s", linewidth=2, markersize=6, label="Val Loss")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title("Training and Validation Loss Over Epochs", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_val_metrics(f1_scores: list, accuracies: list):
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # F1 Score subplot
    ax1.plot(
        range(1, len(f1_scores) + 1), f1_scores, marker="o", linewidth=2, markersize=6, color="green", label="F1 Score"
    )
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("F1 Score", fontsize=12)
    ax1.set_title("F1 Score Over Epochs", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Accuracy subplot
    ax2.plot(
        range(1, len(accuracies) + 1), accuracies, marker="s", linewidth=2, markersize=6, color="blue", label="Accuracy"
    )
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("Accuracy Over Epochs", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def log_experiment_result(
    stats,
    seed,
    oof_f1,
    oof_threshold,
    num_models,
    submission_suffix="base",
    csv_path="results/experiment_results.csv",
    tolerance=0.001,
    model_name="SimpleMeanEmb",
    n_splits=5,
    max_epochs=200,
    patience=20,
    min_improvement=0.001,
    batch_size=64,
    learning_rate=0.0003,
    weight_decay=0.0001,
):
    if not stats:
        message = "stats is empty"
        raise ValueError(message)

    setup = {
        "model_name": model_name,
        "seed": seed,
        "n_splits": n_splits,
        "max_epochs": max_epochs,
        "patience": patience,
        "min_improvement": min_improvement,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "submission_suffix": submission_suffix,
    }
    timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    fold_stats = [stats[i] for i in sorted(stats)]
    epochs_ran = [fold["epochs_ran"] for fold in fold_stats]
    row = {
        "run_id": uuid4().hex[:12],
        "setup_key": sha256(json.dumps(setup, sort_keys=True).encode("utf-8")).hexdigest()[:12],
        "first_logged_at": timestamp,
        "timestamp": timestamp,
        **setup,
        "avg_best_f1": float(np.mean([fold["best_f1"] for fold in fold_stats])),
        "avg_best_accuracy": float(np.mean([fold["best_accuracy"] for fold in fold_stats])),
        "avg_best_threshold": float(np.mean([fold["best_threshold"] for fold in fold_stats])),
        "avg_best_epoch": float(np.mean([fold["best_epoch"] for fold in fold_stats])),
        "avg_epochs_ran": float(np.mean(epochs_ran)),
        "min_epochs_ran": int(min(epochs_ran)),
        "max_epochs_ran": int(max(epochs_ran)),
        "oof_f1": oof_f1,
        "oof_threshold": oof_threshold,
        "num_models": num_models,
    }

    results_path = Path(csv_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    metric_cols = ["avg_best_f1", "avg_best_accuracy", "avg_best_threshold", "oof_f1", "oof_threshold"]

    if not results_df.empty:
        candidates = results_df.copy()
        for column, value in setup.items():
            candidates = candidates[candidates[column] == value]

        for _, existing in candidates.iterrows():
            if all(abs(float(existing[column]) - row[column]) <= tolerance for column in metric_cols):
                return results_df, {
                    "action": "skipped_duplicate",
                    "run_id": existing["run_id"],
                    "first_logged_at": existing["first_logged_at"],
                }

    results_df = pd.concat([results_df, pd.DataFrame([row])], ignore_index=True)
    results_df.to_csv(results_path, index=False)
    return results_df, {
        "action": "created" if len(results_df) == 1 else "appended",
        "run_id": row["run_id"],
        "first_logged_at": row["first_logged_at"],
    }


def apply_text_label_overrides(train_df, overrides_path="./data/train_text_overrides.csv"):
    overrides_path = Path(overrides_path)
    if not overrides_path.exists():
        return train_df.copy(), {
            "applied": 0,
            "matched_rows": 0,
            "matched_texts": 0,
            "overrides_path": str(overrides_path),
            "status": "missing_file",
        }

    overrides_df = pd.read_csv(overrides_path, dtype=str).fillna("")
    required_columns = {"text", "override_target", "enabled"}
    missing_columns = required_columns - set(overrides_df.columns)
    if missing_columns:
        message = f"Missing required override columns: {sorted(missing_columns)}"
        raise ValueError(message)

    enabled_values = {"1", "true", "yes", "y"}
    active_overrides = overrides_df[
        overrides_df["enabled"].str.strip().str.lower().isin(enabled_values)
        & overrides_df["override_target"].str.strip().isin({"0", "1"})
    ].copy()

    if active_overrides.empty:
        return train_df.copy(), {
            "applied": 0,
            "matched_rows": 0,
            "matched_texts": 0,
            "overrides_path": str(overrides_path),
            "status": "no_active_overrides",
        }

    if active_overrides["text"].duplicated().any():
        duplicate_texts = active_overrides.loc[active_overrides["text"].duplicated(), "text"].tolist()
        message = f"Duplicate active override texts found: {duplicate_texts[:3]}"
        raise ValueError(message)

    override_lookup = active_overrides.set_index("text")["override_target"].astype(int)
    updated_train_df = train_df.copy()
    override_mask = updated_train_df["text"].isin(override_lookup.index)
    updated_train_df.loc[override_mask, "target"] = updated_train_df.loc[override_mask, "text"].map(override_lookup)

    return updated_train_df, {
        "applied": int(len(active_overrides)),
        "matched_rows": int(override_mask.sum()),
        "matched_texts": int(updated_train_df.loc[override_mask, "text"].nunique()),
        "overrides_path": str(overrides_path),
        "status": "applied",
    }


def create_submission(
    models,
    test,
    test_loader,
    device,
    best_threshold,
    suffix="",
    train_df=None,
    train_path="./data/train.csv",
    use_answered_overrides=True,
):
    # Generate predictions for test set
    if not isinstance(models, (list, tuple)):
        models = [models]

    pred_vectors = []
    for model in models:
        model = model.to(device)
        model.eval()
        test_preds = []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = get_logits(outputs).squeeze(-1)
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
    submission = pd.DataFrame({"id": test["id"], "target": test_predictions})

    if use_answered_overrides and "text" in test.columns:
        if train_df is not None:
            reference_train_df = train_df.loc[:, ["text", "target"]].copy()
            override_source = "provided train_df"
        else:
            train_path = Path(train_path)
            if not train_path.exists():
                print(f"Skipped exact-text overrides because {train_path} was not found.")
                reference_train_df = None
            else:
                reference_train_df = pd.read_csv(train_path, usecols=["text", "target"])
                override_source = str(train_path)

        if reference_train_df is not None:
            label_counts = reference_train_df.groupby("text")["target"].nunique()
            unanimous_texts = label_counts[label_counts == 1].index
            conflicting_texts = label_counts[label_counts > 1].index

            unanimous_lookup = (
                reference_train_df[reference_train_df["text"].isin(unanimous_texts)]
                .drop_duplicates(subset=["text"])
                .set_index("text")["target"]
            )

            override_mask = test["text"].isin(unanimous_lookup.index)
            submission.loc[override_mask, "target"] = test.loc[override_mask, "text"].map(unanimous_lookup)

            conflicting_match_count = int(test["text"].isin(conflicting_texts).sum())
            print(
                "Applied exact-text overrides "
                f"for {int(override_mask.sum())} test rows with unanimous labels from {override_source}."
            )
            print(f"Skipped {conflicting_match_count} exact-text matches with conflicting train labels.")

    submission_path = f"./sub/submission_{suffix}.csv"
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to {submission_path}")
    print(f"Predictions distribution: {submission['target'].value_counts().to_dict()}")
    submission.head()
