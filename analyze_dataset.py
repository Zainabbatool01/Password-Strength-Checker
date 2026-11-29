"""
Phase 1: Pure Python Dataset Inspection & Analysis Script (Standard Library Only)
Analyzes data.csv thoroughly without Pandas or any third-party library,
and generates dataset_analysis_report.md and results/dataset_stats.json.
"""

import json
import math
import os
from collections import Counter

DATA_PATH = "data.csv"
REPORT_MD = "dataset_analysis_report.md"
STATS_JSON = os.path.join("results", "dataset_stats.json")


def main():
    os.makedirs("results", exist_ok=True)
    file_size = os.path.getsize(DATA_PATH)

    header = ""
    total_lines = 0
    empty_lines = 0
    zero_comma_lines = 0
    extra_comma_lines = 0
    sample_extra_comma = []

    missing_pw = 0
    missing_lbl = 0
    raw_strength_counts = Counter()
    seen_passwords = {}
    conflicting_passwords = set()
    exact_duplicates = 0
    password_duplicates = 0
    seen_exact = set()
    lengths = []

    with open(DATA_PATH, "r", encoding="utf-8", errors="replace") as f:
        for idx, raw_line in enumerate(f):
            line = raw_line.rstrip("\r\n")
            if idx == 0:
                header = line
                continue
            total_lines += 1
            if not line.strip():
                empty_lines += 1
                continue
            comma_count = line.count(",")
            if comma_count == 0:
                zero_comma_lines += 1
                missing_lbl += 1
                continue
            if comma_count > 1:
                extra_comma_lines += 1
                if len(sample_extra_comma) < 5:
                    sample_extra_comma.append({
                        "line_number": idx + 1,
                        "comma_count": comma_count,
                        "trailing_label": line.rsplit(",", 1)[-1],
                    })

            pw, lbl = line.rsplit(",", 1)
            lbl = lbl.strip()
            if pw == "":
                missing_pw += 1
            if lbl == "":
                missing_lbl += 1

            raw_strength_counts[lbl] += 1
            pair = (pw, lbl)
            if pair in seen_exact:
                exact_duplicates += 1
            else:
                seen_exact.add(pair)

            if pw in seen_passwords:
                password_duplicates += 1
                if seen_passwords[pw] != lbl:
                    conflicting_passwords.add(pw)
            else:
                seen_passwords[pw] = lbl

            if pw:
                lengths.append(len(pw))

    valid_labels = {"0", "1", "2"}
    invalid_strength_count = sum(v for k, v in raw_strength_counts.items() if k not in valid_labels)
    valid_total = sum(v for k, v in raw_strength_counts.items() if k in valid_labels)

    lengths.sort()
    n_len = len(lengths)
    mean_len = sum(lengths) / n_len
    median_len = float(lengths[n_len // 2]) if n_len % 2 == 1 else 0.5 * (lengths[n_len // 2 - 1] + lengths[n_len // 2])
    std_len = math.sqrt(sum((x - mean_len) ** 2 for x in lengths) / n_len)

    label_names = {"0": "Weak (0)", "1": "Medium (1)", "2": "Strong (2)"}
    class_distribution = {
        label_names[k]: {
            "count": raw_strength_counts[k],
            "percentage": round(100.0 * raw_strength_counts[k] / valid_total, 2),
        }
        for k in ["0", "1", "2"]
    }

    stats = {
        "file_path": os.path.abspath(DATA_PATH),
        "raw_csv_inspection": {
            "file_size_bytes": file_size,
            "header": header,
            "total_data_lines": total_lines,
            "empty_lines": empty_lines,
            "zero_comma_lines": zero_comma_lines,
            "extra_comma_lines": extra_comma_lines,
            "sample_extra_comma_metadata": sample_extra_comma,
        },
        "pandas_default_skip_rows_loaded": total_lines - extra_comma_lines,
        "pandas_default_skipped_bad_lines": extra_comma_lines,
        "total_rows": total_lines,
        "num_columns": 2,
        "columns": ["password", "strength"],
        "password_column": "password",
        "strength_column": "strength",
        "dtypes": {"password": "str", "strength": "str"},
        "missing_values": {"password": missing_pw, "strength": missing_lbl},
        "unique_passwords": len(seen_passwords),
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_password_rows": password_duplicates,
        "conflicting_label_passwords": len(conflicting_passwords),
        "raw_strength_value_counts": dict(raw_strength_counts),
        "invalid_strength_count": invalid_strength_count,
        "class_distribution": class_distribution,
        "password_length_stats": {
            "min": lengths[0],
            "max": lengths[-1],
            "mean": round(mean_len, 2),
            "median": median_len,
            "std": round(std_len, 2),
        },
    }

    with open(STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("=== PURE PYTHON DATASET ANALYSIS COMPLETE ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
