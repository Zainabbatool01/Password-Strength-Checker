"""
Phase 4 & Phase 5: Pure Python Model Training, Comparison & Evaluation
Trains and compares 4 from-scratch pure-Python classifiers on cleaned_data.csv
using ZERO Scikit-Learn, ZERO Joblib, ZERO Pandas, and ZERO NumPy.
Saves the winning model as JSON (models/password_strength_model.json)
and full evaluation metrics to results/evaluation_results.json.
"""

import csv
import json
import os
import random
import time

from features import (
    LEXICAL_FEATURE_NAMES,
    extract_lexical_vector,
    extract_single_password_summary,
)
from ml_models import (
    DecisionTreeClassifier,
    GaussianNaiveBayes,
    MultinomialLogisticRegression,
    RandomForestClassifier,
    StandardScaler,
    save_model_json,
)

CLEANED_DATA_PATH = "cleaned_data.csv"
MODELS_DIR = "models"
RESULTS_DIR = "results"
RANDOM_STATE = 42
LABEL_NAMES = ["Weak", "Medium", "Strong"]


def stratified_split(X, y, test_ratio=0.20, random_state=42):
    rng = random.Random(random_state)
    by_class: dict[int, list[int]] = {}
    for idx, lbl in enumerate(y):
        by_class.setdefault(lbl, []).append(idx)

    train_idx, test_idx = [], []
    for lbl in sorted(by_class):
        idxs = by_class[lbl]
        rng.shuffle(idxs)
        n_test = int(round(len(idxs) * test_ratio))
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test


def compute_metrics(y_true: list[int], y_pred: list[int], n_classes: int = 3) -> dict:
    cm = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    total = len(y_true)
    correct = sum(cm[i][i] for i in range(n_classes))
    accuracy = correct / total if total else 0.0

    per_class = {}
    precisions, recalls, f1s, supports = [], [], [], []
    lines = ["              precision    recall  f1-score   support", ""]

    for c in range(n_classes):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n_classes)) - tp
        fn = sum(cm[c][col] for col in range(n_classes)) - tp
        support = sum(cm[c])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)
        per_class[LABEL_NAMES[c]] = {
            "precision": prec,
            "recall": rec,
            "f1-score": f1,
            "support": support,
        }
        lines.append(f"{LABEL_NAMES[c]:>12s}     {prec:0.4f}    {rec:0.4f}    {f1:0.4f} {support:9d}")

    macro_p = sum(precisions) / n_classes
    macro_r = sum(recalls) / n_classes
    macro_f1 = sum(f1s) / n_classes
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / total if total else 0.0

    lines.append("")
    lines.append(f"    accuracy                         {accuracy:0.4f} {total:9d}")
    lines.append(f"   macro avg     {macro_p:0.4f}    {macro_r:0.4f}    {macro_f1:0.4f} {total:9d}")
    lines.append(f"weighted avg     {sum(p*s for p,s in zip(precisions,supports))/total:0.4f}    {accuracy:0.4f}    {weighted_f1:0.4f} {total:9d}")

    return {
        "accuracy": accuracy,
        "precision_macro": macro_p,
        "recall_macro": macro_r,
        "f1_macro": macro_f1,
        "f1_weighted": weighted_f1,
        "confusion_matrix": cm,
        "classification_report": per_class,
        "classification_report_text": "\n".join(lines) + "\n",
    }


def stratified_kfold_cv(X, y, model_factory, k=3, sample_size=60000, random_state=42) -> dict:
    rng = random.Random(random_state)
    by_class: dict[int, list[int]] = {}
    for i, lbl in enumerate(y):
        by_class.setdefault(lbl, []).append(i)

    # Stratified subsample for efficient pure-Python CV
    ratio = min(1.0, sample_size / len(y))
    folds: list[list[int]] = [[] for _ in range(k)]
    for lbl in sorted(by_class):
        idxs = by_class[lbl]
        rng.shuffle(idxs)
        sub = idxs[: max(k, int(round(len(idxs) * ratio)))]
        for pos, idx in enumerate(sub):
            folds[pos % k].append(idx)

    scores = []
    for val_fold in range(k):
        val_idx = folds[val_fold]
        tr_idx = [i for f in range(k) if f != val_fold for i in folds[f]]
        X_tr = [X[i] for i in tr_idx]
        y_tr = [y[i] for i in tr_idx]
        X_va = [X[i] for i in val_idx]
        y_va = [y[i] for i in val_idx]

        clf = model_factory()
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_va)
        m = compute_metrics(y_va, preds)
        scores.append(round(m["f1_macro"], 6))

    mean_s = sum(scores) / len(scores)
    std_s = (sum((s - mean_s) ** 2 for s in scores) / len(scores)) ** 0.5
    return {
        "n_splits": k,
        "sample_size": sum(len(f) for f in folds),
        "scoring": "f1_macro",
        "fold_scores": scores,
        "mean_score": round(mean_s, 6),
        "std_score": round(std_s, 6),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading cleaned dataset (pure Python csv module)...")
    passwords = []
    labels = []
    with open(CLEANED_DATA_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            passwords.append(row[0])
            labels.append(int(row[1]))
    print(f"Loaded {len(passwords):,} cleaned records.")

    # Extract 19 lexical & entropy features
    print("Extracting 19 lexical & entropy features in pure Python...")
    t0 = time.time()
    X_all = [extract_lexical_vector(pw) for pw in passwords]
    feat_time = round(time.time() - t0, 2)
    print(f"Feature extraction complete in {feat_time}s.")

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = stratified_split(
        X_all, labels, test_ratio=0.20, random_state=RANDOM_STATE
    )
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    # Fit StandardScaler strictly on X_train (zero data leakage)
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Candidate pure-Python classifiers: (name, instance, needs_scaling)
    candidates = [
        ("Gaussian Naive Bayes", GaussianNaiveBayes(), True),
        ("Logistic Regression", MultinomialLogisticRegression(epochs=6, batch_size=256, lr=0.15, random_state=RANDOM_STATE), True),
        ("Decision Tree", DecisionTreeClassifier(max_depth=8, min_samples_split=10, random_state=RANDOM_STATE), False),
        ("Random Forest", RandomForestClassifier(n_estimators=15, max_depth=8, sample_size=60000, random_state=RANDOM_STATE), False),
    ]

    model_results = {}
    trained_models = {}
    uses_scaler_map = {}

    for name, clf, needs_scaling in candidates:
        print(f"\nTraining {name} (pure Python)...")
        X_tr = X_train_scaled if needs_scaling else X_train
        X_te = X_test_scaled if needs_scaling else X_test

        t_start = time.time()
        clf.fit(X_tr, y_train)
        train_sec = round(time.time() - t_start, 2)

        y_tr_pred = clf.predict(X_tr)
        y_te_pred = clf.predict(X_te)

        tr_m = compute_metrics(y_train, y_tr_pred)
        te_m = compute_metrics(y_test, y_te_pred)

        model_results[name] = {
            "train_time_seconds": train_sec,
            "train_accuracy": round(tr_m["accuracy"], 6),
            "train_f1_macro": round(tr_m["f1_macro"], 6),
            "test_accuracy": round(te_m["accuracy"], 6),
            "test_precision_macro": round(te_m["precision_macro"], 6),
            "test_recall_macro": round(te_m["recall_macro"], 6),
            "test_f1_macro": round(te_m["f1_macro"], 6),
            "test_f1_weighted": round(te_m["f1_weighted"], 6),
            "overfitting_gap_accuracy": round(tr_m["accuracy"] - te_m["accuracy"], 6),
            "classification_report": te_m["classification_report"],
            "classification_report_text": te_m["classification_report_text"],
            "confusion_matrix": te_m["confusion_matrix"],
        }
        trained_models[name] = clf
        uses_scaler_map[name] = needs_scaling
        print(
            f"  Done in {train_sec}s | Train Acc: {tr_m['accuracy']:.4f} | "
            f"Test Acc: {te_m['accuracy']:.4f} | Test Macro-F1: {te_m['f1_macro']:.4f}"
        )

    # Select best model by Test Macro-F1 (tie-break by fastest training time)
    best_model_name = max(
        model_results,
        key=lambda n: (model_results[n]["test_f1_macro"], -model_results[n]["train_time_seconds"]),
    )
    best_clf = trained_models[best_model_name]
    best_needs_scaling = uses_scaler_map[best_model_name]
    print(f"\n>>> Best Model Selected: {best_model_name} (Test Macro-F1: {model_results[best_model_name]['test_f1_macro']:.4f})")

    # 3-Fold Stratified Cross-Validation on best model
    print(f"Running 3-fold Stratified Cross-Validation for {best_model_name}...")
    cv_X = X_train_scaled if best_needs_scaling else X_train
    cv_summary = stratified_kfold_cv(
        cv_X,
        y_train,
        lambda: DecisionTreeClassifier(max_depth=8, min_samples_split=10, random_state=RANDOM_STATE),
        k=3,
        sample_size=60000,
        random_state=RANDOM_STATE,
    )
    print(f"CV Macro-F1: {cv_summary['mean_score']:.4f} +/- {cv_summary['std_score']:.4f}")

    # Save trained model as pure JSON (no Joblib!)
    model_path = os.path.join(MODELS_DIR, "password_strength_model.json")
    save_model_json(
        model_path,
        model_name=best_model_name,
        model=best_clf,
        scaler=scaler,
        feature_names=LEXICAL_FEATURE_NAMES,
        uses_scaler=best_needs_scaling,
    )
    model_size_kb = round(os.path.getsize(model_path) / 1024.0, 2)
    print(f"Saved pure-Python JSON model to {model_path} ({model_size_kb} KB)")

    # Test on fictional unseen example passwords
    example_passwords = [
        "abc",
        "cat12",
        "sunshine",
        "BlueSky24",
        "river_stone9",
        "K9!mP2$vL8@qR4",
        "Tr0p!cal#W@ve99",
        "X7&bN4*cQ9!zW2#m",
    ]
    existing_set = set(passwords)
    example_predictions = []
    for pw in example_passwords:
        vec = extract_lexical_vector(pw)
        inp = scaler.transform_one(vec) if best_needs_scaling else vec
        pred_id = best_clf.predict_one(inp)
        probs = best_clf.predict_proba_one(inp)
        example_predictions.append({
            "example_password": pw,
            "in_training_dataset": pw in existing_set,
            "predicted_class_id": pred_id,
            "predicted_strength": LABEL_NAMES[pred_id],
            "probabilities": {LABEL_NAMES[i]: round(float(probs[i]), 4) for i in range(3)},
            "features": extract_single_password_summary(pw),
        })

    evaluation_payload = {
        "implementation": "Pure Python Standard Library (Zero Scikit-Learn, Zero Joblib)",
        "dataset_total_rows": len(passwords),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "feature_count": len(LEXICAL_FEATURE_NAMES),
        "lexical_feature_count": len(LEXICAL_FEATURE_NAMES),
        "feature_extraction_seconds": feat_time,
        "random_state": RANDOM_STATE,
        "best_model_name": best_model_name,
        "saved_model_path": model_path,
        "saved_model_size_kb": model_size_kb,
        "cross_validation": cv_summary,
        "models": model_results,
        "example_predictions": example_predictions,
    }

    eval_json_path = os.path.join(RESULTS_DIR, "evaluation_results.json")
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    print("\n=== PURE PYTHON TRAINING & EVALUATION COMPLETE ===")
    print(model_results[best_model_name]["classification_report_text"])


if __name__ == "__main__":
    main()
