"""
Phase 2: Data Preprocessing Script
Cleans data.csv reproducibly without modifying the original dataset,
and saves the cleaned dataset to cleaned_data.csv along with a JSON summary.
"""

import csv
import json
import os
import pandas as pd

RAW_DATA_PATH = "data.csv"
CLEANED_DATA_PATH = "cleaned_data.csv"
SUMMARY_PATH = os.path.join("results", "preprocessing_summary.json")

LABEL_MAP = {0: "Weak", 1: "Medium", 2: "Strong"}


def load_raw_dataset(path: str) -> tuple[pd.DataFrame, dict]:
    """
    Load password dataset robustly by splitting each row on the rightmost comma.
    Why: 239 passwords in data.csv contain commas (','), which causes standard
    pandas.read_csv() to raise a ParserError or silently drop rows.
    """
    records = []
    no_comma_rows = 0
    extra_comma_rows = 0

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().strip()
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if "," not in line:
                no_comma_rows += 1
                records.append((None, None))
                continue
            if line.count(",") > 1:
                extra_comma_rows += 1
            pw, label = line.rsplit(",", 1)
            records.append((pw, label.strip()))

    df = pd.DataFrame(records, columns=["password", "strength"])
    meta = {
        "header": header,
        "raw_row_count": len(df),
        "rows_with_embedded_commas_recovered": extra_comma_rows,
        "rows_without_comma_malformed": no_comma_rows,
    }
    return df, meta


def preprocess_dataset(raw_path: str = RAW_DATA_PATH, out_path: str = CLEANED_DATA_PATH) -> pd.DataFrame:
    os.makedirs("results", exist_ok=True)
    df, meta = load_raw_dataset(raw_path)
    initial_rows = len(df)

    # Step 1: Handle missing values (null / empty password or strength)
    missing_before = int(df["password"].isna().sum() + df["strength"].isna().sum())
    df = df.dropna(subset=["password", "strength"]).copy()
    empty_pw_mask = df["password"].astype(str).str.len() == 0
    empty_pw_removed = int(empty_pw_mask.sum())
    df = df[~empty_pw_mask].copy()

    # Step 2: Normalize and validate strength labels (must be 0, 1, or 2)
    df["strength_str"] = df["strength"].astype(str).str.strip()
    valid_mask = df["strength_str"].isin({"0", "1", "2"})
    invalid_label_removed = int((~valid_mask).sum())
    df = df[valid_mask].copy()
    df["strength"] = df["strength_str"].astype(int)
    df = df.drop(columns=["strength_str"])

    # Step 3: Check for conflicting labels on identical passwords
    pw_label_counts = df.groupby("password")["strength"].nunique()
    conflicting_pws = pw_label_counts[pw_label_counts > 1].index
    conflicting_removed = int(df["password"].isin(conflicting_pws).sum())
    if conflicting_removed > 0:
        df = df[~df["password"].isin(conflicting_pws)].copy()

    # Step 4: Remove exact duplicate passwords (prevents train/test leakage)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["password"], keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    # Step 5: Add human-readable strength label column for interpretability
    df["strength_label"] = df["strength"].map(LABEL_MAP)

    # Step 6: Compute class distribution and imbalance ratio
    class_counts = df["strength"].value_counts().sort_index().to_dict()
    class_dist = {
        LABEL_MAP[int(k)]: {
            "label_id": int(k),
            "count": int(v),
            "percentage": round(100.0 * v / len(df), 2),
        }
        for k, v in class_counts.items()
    }
    imbalance_ratio = round(max(class_counts.values()) / min(class_counts.values()), 2)

    # Step 7: Save cleaned dataset with full CSV quoting so embedded commas and
    # literal strings like "nan" or "null" remain intact when reloaded.
    df.to_csv(out_path, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8")

    summary = {
        "raw_file": raw_path,
        "cleaned_file": out_path,
        "initial_rows": initial_rows,
        "rows_with_embedded_commas_recovered": meta["rows_with_embedded_commas_recovered"],
        "rows_without_comma_malformed": meta["rows_without_comma_malformed"],
        "missing_values_dropped": missing_before,
        "empty_passwords_dropped": empty_pw_removed,
        "invalid_strength_labels_dropped": invalid_label_removed,
        "conflicting_label_rows_dropped": conflicting_removed,
        "duplicate_passwords_dropped": duplicates_removed,
        "final_cleaned_rows": len(df),
        "class_distribution": class_dist,
        "imbalance_ratio_max_to_min": imbalance_ratio,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== PREPROCESSING COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return df


if __name__ == "__main__":
    preprocess_dataset()
