"""
Phase 4 & Phase 5: Model Training, Comparison, Evaluation, and Visualization
Trains and compares 4 classifiers on cleaned_data.csv using a leak-free
FeatureUnion (19 lexical features + character-level TF-IDF fitted ONLY on X_train).
Saves the best pipeline, feature extractor, evaluation metrics, and plots.
"""

import json
import os
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from features import PasswordLexicalTransformer, extract_single_password_summary

CLEANED_DATA_PATH = "cleaned_data.csv"
MODELS_DIR = "models"
RESULTS_DIR = "results"
RANDOM_STATE = 42
LABEL_NAMES = ["Weak", "Medium", "Strong"]


def build_feature_pipeline() -> FeatureUnion:
    """
    Build a leak-free FeatureUnion combining:
    1. 19 scaled lexical & entropy features (PasswordLexicalTransformer + StandardScaler)
    2. Character-level TF-IDF n-grams (1-2 chars, max_features=120)
    Note: Fitted strictly on X_train inside the pipeline.
    """
    lexical_branch = Pipeline([
        ("lexical", PasswordLexicalTransformer()),
        ("scaler", StandardScaler()),
    ])
    tfidf_branch = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 2),
        max_features=120,
        lowercase=False,
        dtype=np.float32,
    )
    return FeatureUnion([
        ("lexical_features", lexical_branch),
        ("char_tfidf", tfidf_branch),
    ])


def plot_class_distribution(y: pd.Series, out_path: str) -> None:
    counts = y.value_counts().sort_index()
    total = len(y)
    colors = ["#ef4444", "#f59e0b", "#10b981"]

    plt.figure(figsize=(8, 5), dpi=150)
    bars = plt.bar(LABEL_NAMES, [counts[i] for i in range(3)], color=colors, edgecolor="#1e293b", linewidth=0.8)
    for bar, idx in zip(bars, range(3)):
        val = counts[idx]
        pct = 100.0 * val / total
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.title("Password Strength Class Distribution (N = 669,879)", fontsize=13, fontweight="bold", pad=14)
    plt.xlabel("Strength Category", fontsize=11)
    plt.ylabel("Number of Passwords", fontsize=11)
    plt.ylim(0, max(counts) * 1.18)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_model_comparison(model_results: dict, out_path: str) -> None:
    names = list(model_results.keys())
    metrics = ["test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"]
    metric_labels = ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"]
    colors = ["#3b82f6", "#8b5cf6", "#06b6d4", "#10b981"]

    x = np.arange(len(names))
    width = 0.19

    plt.figure(figsize=(10, 5.5), dpi=150)
    for idx, (m_key, m_label, color) in enumerate(zip(metrics, metric_labels, colors)):
        vals = [model_results[n][m_key] * 100.0 for n in names]
        offset = (idx - 1.5) * width
        bars = plt.bar(x + offset, vals, width, label=m_label, color=color, edgecolor="#1e293b", linewidth=0.6)
        for bar, v in zip(bars, vals):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.6,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    plt.title("Model Performance Comparison on Held-Out Test Set (N = 133,976)", fontsize=13, fontweight="bold", pad=14)
    plt.xticks(x, names, fontsize=10)
    plt.ylabel("Score (%)", fontsize=11)
    plt.ylim(0, 108)
    plt.legend(loc="lower right", frameon=True)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, model_name: str, out_path: str) -> None:
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.2f}%)"

    plt.figure(figsize=(7.5, 6), dpi=150)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        linewidths=0.8,
        linecolor="#cbd5e1",
        cbar_kws={"label": "Sample Count"},
    )
    plt.title(f"Confusion Matrix — {model_name} (Test Set)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Strength", fontsize=11)
    plt.ylabel("Actual Strength", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading cleaned dataset...")
    df = pd.read_csv(
        CLEANED_DATA_PATH,
        keep_default_na=False,
        dtype={"password": str, "strength": int},
    )
    X = df["password"].values
    y = df["strength"].values
    print(f"Loaded {len(df):,} cleaned records.")

    # Chart 1: Class Distribution
    plot_class_distribution(df["strength"], os.path.join(RESULTS_DIR, "class_distribution.png"))

    # Stratified 80/20 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    # Fit feature extractor ONCE on X_train ONLY (zero data leakage)
    print("Fitting feature extraction pipeline on X_train...")
    t0 = time.time()
    feature_pipeline = build_feature_pipeline()
    X_train_feat = feature_pipeline.fit_transform(X_train)
    X_test_feat = feature_pipeline.transform(X_test)
    feat_time = round(time.time() - t0, 2)
    print(f"Feature extraction complete in {feat_time}s. Matrix shape: {X_train_feat.shape}")

    # Define 4 candidate classifiers
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=500, random_state=RANDOM_STATE
        ),
        "Linear SVM": LinearSVC(
            random_state=RANDOM_STATE, max_iter=2000
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=20, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=80,
            max_depth=20,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    model_results = {}
    trained_models = {}

    for name, clf in candidates.items():
        print(f"\nTraining {name}...")
        t_start = time.time()
        clf.fit(X_train_feat, y_train)
        train_sec = round(time.time() - t_start, 2)

        y_train_pred = clf.predict(X_train_feat)
        y_test_pred = clf.predict(X_test_feat)

        train_acc = float(accuracy_score(y_train, y_train_pred))
        train_f1_macro = float(f1_score(y_train, y_train_pred, average="macro"))

        test_acc = float(accuracy_score(y_test, y_test_pred))
        test_prec_macro = float(precision_score(y_test, y_test_pred, average="macro"))
        test_rec_macro = float(recall_score(y_test, y_test_pred, average="macro"))
        test_f1_macro = float(f1_score(y_test, y_test_pred, average="macro"))
        test_f1_weighted = float(f1_score(y_test, y_test_pred, average="weighted"))

        cls_report_dict = classification_report(
            y_test, y_test_pred, target_names=LABEL_NAMES, output_dict=True
        )
        cls_report_text = classification_report(
            y_test, y_test_pred, target_names=LABEL_NAMES, digits=4
        )
        cm = confusion_matrix(y_test, y_test_pred)

        model_results[name] = {
            "train_time_seconds": train_sec,
            "train_accuracy": round(train_acc, 6),
            "train_f1_macro": round(train_f1_macro, 6),
            "test_accuracy": round(test_acc, 6),
            "test_precision_macro": round(test_prec_macro, 6),
            "test_recall_macro": round(test_rec_macro, 6),
            "test_f1_macro": round(test_f1_macro, 6),
            "test_f1_weighted": round(test_f1_weighted, 6),
            "overfitting_gap_accuracy": round(train_acc - test_acc, 6),
            "classification_report": cls_report_dict,
            "classification_report_text": cls_report_text,
            "confusion_matrix": cm.tolist(),
        }
        trained_models[name] = clf
        print(
            f"  Done in {train_sec}s | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | "
            f"Test Macro-F1: {test_f1_macro:.4f}"
        )

    # Select best model by Test Macro-F1 (accounts for class imbalance!)
    best_model_name = max(model_results, key=lambda n: model_results[n]["test_f1_macro"])
    best_clf = trained_models[best_model_name]
    print(f"\n>>> Best Model Selected: {best_model_name} (Test Macro-F1: {model_results[best_model_name]['test_f1_macro']:.4f})")

    # 3-Fold Stratified Cross-Validation on a 100,000-row stratified subset of X_train
    # (verifies model stability across folds efficiently)
    print(f"Running 3-fold Stratified Cross-Validation for {best_model_name}...")
    cv_idx, _ = train_test_split(
        np.arange(len(y_train)),
        train_size=100000,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    cv_clf = type(best_clf)(**best_clf.get_params())
    cv_scores = cross_val_score(
        cv_clf, X_train_feat[cv_idx], y_train[cv_idx], cv=skf, scoring="f1_macro", n_jobs=-1
    )
    cv_summary = {
        "n_splits": 3,
        "sample_size": 100000,
        "scoring": "f1_macro",
        "fold_scores": [round(float(s), 6) for s in cv_scores],
        "mean_score": round(float(cv_scores.mean()), 6),
        "std_score": round(float(cv_scores.std()), 6),
    }
    print(f"CV Macro-F1: {cv_summary['mean_score']:.4f} +/- {cv_summary['std_score']:.4f}")

    # Assemble complete end-to-end Pipeline (FeatureUnion + Best Classifier)
    final_pipeline = Pipeline([
        ("features", feature_pipeline),
        ("classifier", best_clf),
    ])

    pipeline_path = os.path.join(MODELS_DIR, "password_strength_pipeline.joblib")
    feature_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    joblib.dump(final_pipeline, pipeline_path, compress=3)
    joblib.dump(feature_pipeline, feature_path, compress=3)
    pipeline_size_mb = round(os.path.getsize(pipeline_path) / (1024 * 1024), 2)
    print(f"Saved final pipeline to {pipeline_path} ({pipeline_size_mb} MB)")

    # Charts 2 & 3
    plot_model_comparison(model_results, os.path.join(RESULTS_DIR, "model_comparison.png"))
    best_cm = np.array(model_results[best_model_name]["confusion_matrix"])
    plot_confusion_matrix(best_cm, best_model_name, os.path.join(RESULTS_DIR, "confusion_matrix.png"))

    # Test on fictional unseen example passwords (not personal passwords)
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
    existing_set = set(X)
    example_predictions = []
    for pw in example_passwords:
        pred_id = int(final_pipeline.predict([pw])[0])
        proba = None
        if hasattr(final_pipeline.named_steps["classifier"], "predict_proba"):
            probs = final_pipeline.predict_proba([pw])[0]
            proba = {LABEL_NAMES[i]: round(float(probs[i]), 4) for i in range(3)}
        example_predictions.append({
            "example_password": pw,
            "in_training_dataset": pw in existing_set,
            "predicted_class_id": pred_id,
            "predicted_strength": LABEL_NAMES[pred_id],
            "probabilities": proba,
            "features": extract_single_password_summary(pw),
        })

    evaluation_payload = {
        "dataset_total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_count": int(X_train_feat.shape[1]),
        "lexical_feature_count": 19,
        "char_tfidf_feature_count": int(X_train_feat.shape[1] - 19),
        "feature_extraction_seconds": feat_time,
        "random_state": RANDOM_STATE,
        "best_model_name": best_model_name,
        "saved_pipeline_path": pipeline_path,
        "saved_pipeline_size_mb": pipeline_size_mb,
        "cross_validation": cv_summary,
        "models": model_results,
        "example_predictions": example_predictions,
    }

    eval_json_path = os.path.join(RESULTS_DIR, "evaluation_results.json")
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    print("\n=== TRAINING & EVALUATION COMPLETE ===")
    print(f"Results saved to {eval_json_path}")
    print("\nBest Model Classification Report:")
    print(model_results[best_model_name]["classification_report_text"])


if __name__ == "__main__":
    main()
