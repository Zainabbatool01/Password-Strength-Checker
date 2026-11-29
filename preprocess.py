"""
Phase 2: Pure Python Data Preprocessing Script (Standard Library Only)
Cleans data.csv reproducibly without Pandas, Scikit-Learn, or any third-party library.
Preserves data.csv untouched and saves cleaned_data.csv + results/preprocessing_summary.json.
"""

import csv
import json
import os
from collections import Counter

RAW_DATA_PATH = "data.csv"
CLEANED_DATA_PATH = "cleaned_data.csv"
SUMMARY_PATH = os.path.join("results", "preprocessing_summary.json")

LABEL_MAP = {0: "Weak", 1: "Medium", 2: "Strong"}


def load_raw_dataset(path: str) -> tuple[list[tuple[str | None, str | None]], dict]:
    """
    Parse data.csv by splitting each row on the rightmost comma.
    Recovers all 239 valid passwords containing embedded commas.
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

    meta = {
        "header": header,
        "raw_row_count": len(records),
        "rows_with_embedded_commas_recovered": extra_comma_rows,
        "rows_without_comma_malformed": no_comma_rows,
    }
    return records, meta


def preprocess_dataset(raw_path: str = RAW_DATA_PATH, out_path: str = CLEANED_DATA_PATH) -> dict:
    os.makedirs("results", exist_ok=True)
    records, meta = load_raw_dataset(raw_path)
    initial_rows = len(records)

    missing_dropped = 0
    empty_dropped = 0
    invalid_label_dropped = 0
    valid_records = []

    for pw, label in records:
        if pw is None or label is None:
            missing_dropped += 1
            continue
        if len(pw) == 0:
            empty_dropped += 1
            continue
        if label not in {"0", "1", "2"}:
            invalid_label_dropped += 1
            continue
        valid_records.append((pw, int(label)))

    # Detect conflicting labels for identical passwords
    pw_labels: dict[str, set[int]] = {}
    for pw, lbl in valid_records:
        pw_labels.setdefault(pw, set()).add(lbl)
    conflicting_pws = {pw for pw, lbls in pw_labels.items() if len(lbls) > 1}

    # Deduplicate and remove conflicts
    seen = set()
    cleaned = []
    conflicting_dropped = 0
    duplicates_dropped = 0

    for pw, lbl in valid_records:
        if pw in conflicting_pws:
            conflicting_dropped += 1
            continue
        if pw in seen:
            duplicates_dropped += 1
            continue
        seen.add(pw)
        cleaned.append((pw, lbl, LABEL_MAP[lbl]))

    # Class distribution
    counts = Counter(row[1] for row in cleaned)
    total = len(cleaned)
    class_dist = {
        LABEL_MAP[k]: {
            "label_id": k,
            "count": counts[k],
            "percentage": round(100.0 * counts[k] / total, 2),
        }
        for k in sorted(counts)
    }
    imbalance_ratio = round(max(counts.values()) / min(counts.values()), 2)

    # Write cleaned_data.csv with QUOTE_ALL so embedded commas stay intact
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["password", "strength", "strength_label"])
        writer.writerows(cleaned)

    summary = {
        "raw_file": raw_path,
        "cleaned_file": out_path,
        "initial_rows": initial_rows,
        "rows_with_embedded_commas_recovered": meta["rows_with_embedded_commas_recovered"],
        "rows_without_comma_malformed": meta["rows_without_comma_malformed"],
        "missing_values_dropped": missing_dropped,
        "empty_passwords_dropped": empty_dropped,
        "invalid_strength_labels_dropped": invalid_label_dropped,
        "conflicting_label_rows_dropped": conflicting_dropped,
        "duplicate_passwords_dropped": duplicates_dropped,
        "final_cleaned_rows": total,
        "class_distribution": class_dist,
        "imbalance_ratio_max_to_min": imbalance_ratio,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== PURE PYTHON PREPROCESSING COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    preprocess_dataset()
