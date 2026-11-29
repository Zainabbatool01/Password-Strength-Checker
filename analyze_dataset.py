"""
Phase 1: Dataset Inspection & Analysis Script
Analyzes data.csv thoroughly without modifying the original file,
and generates dataset_analysis_report.md and results/dataset_stats.json.
"""

import json
import os
from collections import Counter
import pandas as pd

DATA_PATH = "data.csv"
REPORT_MD = "dataset_analysis_report.md"
STATS_JSON = os.path.join("results", "dataset_stats.json")


def inspect_raw_csv(path: str) -> dict:
    """Inspect raw CSV lines to detect malformed rows (e.g., embedded commas)."""
    total_lines = 0
    header = ""
    extra_comma_lines = 0
    zero_comma_lines = 0
    empty_lines = 0
    sample_extra_comma = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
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
            elif comma_count > 1:
                extra_comma_lines += 1
                if len(sample_extra_comma) < 5:
                    # Do not log full raw password strings; log only comma count & last token
                    last_token = line.rsplit(",", 1)[-1]
                    sample_extra_comma.append(
                        {"line_number": idx + 1, "comma_count": comma_count, "trailing_label": last_token}
                    )

    return {
        "file_size_bytes": os.path.getsize(path),
        "header": header,
        "total_data_lines": total_lines,
        "empty_lines": empty_lines,
        "zero_comma_lines": zero_comma_lines,
        "extra_comma_lines": extra_comma_lines,
        "sample_extra_comma_metadata": sample_extra_comma,
    }


def load_with_rightmost_split(path: str) -> pd.DataFrame:
    """Parse password,strength robustly by splitting on the rightmost comma."""
    records = []
    malformed = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        next(f)  # skip header
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if "," not in line:
                malformed += 1
                records.append((line if line else None, None))
                continue
            pw, label = line.rsplit(",", 1)
            records.append((pw if pw != "" else None, label if label != "" else None))
    df = pd.DataFrame(records, columns=["password", "strength"])
    df.attrs["malformed_no_comma"] = malformed
    return df


def main():
    os.makedirs("results", exist_ok=True)
    raw_info = inspect_raw_csv(DATA_PATH)

    # Also test default pandas read_csv with on_bad_lines='skip' to document the difference
    df_pandas_skip = pd.read_csv(DATA_PATH, on_bad_lines="skip", keep_default_na=True)
    pandas_skipped_rows = raw_info["total_data_lines"] - len(df_pandas_skip)

    # Robust rightmost-comma parse
    df = load_with_rightmost_split(DATA_PATH)

    total_rows = len(df)
    columns = list(df.columns)
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    missing_password = int(df["password"].isna().sum())
    missing_strength = int(df["strength"].isna().sum())

    # Check raw strength values before numeric conversion
    raw_strength_counts = df["strength"].value_counts(dropna=False).to_dict()
    raw_strength_counts = {str(k): int(v) for k, v in raw_strength_counts.items()}

    valid_labels = {"0", "1", "2"}
    invalid_strength_mask = ~df["strength"].isin(valid_labels)
    invalid_strength_count = int(invalid_strength_mask.sum())

    unique_passwords = int(df["password"].nunique(dropna=True))
    exact_duplicates = int(df.duplicated().sum())
    password_duplicates = int(df.duplicated(subset=["password"]).sum())

    # Check conflicting labels for identical passwords
    non_null_df = df.dropna(subset=["password", "strength"])
    pw_label_nunique = non_null_df.groupby("password")["strength"].nunique()
    conflicting_passwords = int((pw_label_nunique > 1).sum())

    # Password length stats on non-null passwords
    lengths = non_null_df["password"].astype(str).str.len()
    length_stats = {
        "min": int(lengths.min()),
        "max": int(lengths.max()),
        "mean": round(float(lengths.mean()), 2),
        "median": float(lengths.median()),
        "std": round(float(lengths.std()), 2),
    }

    # Class distribution on valid labels
    valid_df = df[df["strength"].isin(valid_labels)]
    class_counts = valid_df["strength"].value_counts().sort_index().to_dict()
    class_distribution = {}
    label_names = {"0": "Weak (0)", "1": "Medium (1)", "2": "Strong (2)"}
    for k, v in class_counts.items():
        class_distribution[label_names[k]] = {
            "count": int(v),
            "percentage": round(100.0 * v / len(valid_df), 2),
        }

    stats = {
        "file_path": os.path.abspath(DATA_PATH),
        "raw_csv_inspection": raw_info,
        "pandas_default_skip_rows_loaded": int(len(df_pandas_skip)),
        "pandas_default_skipped_bad_lines": int(pandas_skipped_rows),
        "total_rows": total_rows,
        "num_columns": len(columns),
        "columns": columns,
        "password_column": "password",
        "strength_column": "strength",
        "dtypes": dtypes,
        "missing_values": {
            "password": missing_password,
            "strength": missing_strength,
        },
        "unique_passwords": unique_passwords,
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_password_rows": password_duplicates,
        "conflicting_label_passwords": conflicting_passwords,
        "raw_strength_value_counts": raw_strength_counts,
        "invalid_strength_count": invalid_strength_count,
        "class_distribution": class_distribution,
        "password_length_stats": length_stats,
    }

    with open(STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Write Markdown analysis report
    md_lines = [
        "# Password Dataset Analysis Report",
        "",
        "## 1. File Overview",
        f"- **File Name:** `data.csv`",
        f"- **File Size:** {raw_info['file_size_bytes']:,} bytes ({raw_info['file_size_bytes'] / (1024*1024):.2f} MB)",
        f"- **Format:** Comma-Separated Values (CSV)",
        f"- **Header:** `{raw_info['header']}`",
        f"- **Total Data Lines:** {raw_info['total_data_lines']:,}",
        f"- **Columns ({len(columns)}):** `password` (input text), `strength` (target label)",
        "",
        "## 2. CSV Parsing & Structural Findings",
        f"- **Lines with >1 comma (passwords containing commas):** {raw_info['extra_comma_lines']:,}",
        f"- **Lines with 0 commas:** {raw_info['zero_comma_lines']:,}",
        f"- **Empty lines:** {raw_info['empty_lines']:,}",
        f"- **Standard `pandas.read_csv(on_bad_lines='skip')` loaded rows:** {len(df_pandas_skip):,} (skipped {pandas_skipped_rows:,} lines)",
        f"- **Rightmost-comma parser loaded rows:** {total_rows:,}",
        "",
        "> **Note:** Because some passwords legitimately contain commas (`,`), a naive CSV reader raises a `ParserError` or drops those rows. Splitting each line on the rightmost comma preserves passwords containing commas while still identifying genuinely malformed lines.",
        "",
        "## 3. Data Quality Summary",
        f"- **Missing `password` values:** {missing_password:,}",
        f"- **Missing `strength` values:** {missing_strength:,}",
        f"- **Invalid/unexpected `strength` values (not in {{0, 1, 2}}):** {invalid_strength_count:,}",
        f"- **Unique passwords:** {unique_passwords:,}",
        f"- **Exact duplicate rows:** {exact_duplicates:,}",
        f"- **Duplicate password entries:** {password_duplicates:,}",
        f"- **Passwords with conflicting strength labels:** {conflicting_passwords:,}",
        "",
        "## 4. Class Distribution (Valid Labels)",
        "| Strength Class | Count | Percentage |",
        "|---|---:|---:|",
    ]
    for cls_name, info in class_distribution.items():
        md_lines.append(f"| {cls_name} | {info['count']:,} | {info['percentage']:.2f}% |")

    md_lines.extend([
        "",
        "## 5. Password Length Statistics",
        f"- **Minimum length:** {length_stats['min']}",
        f"- **Maximum length:** {length_stats['max']}",
        f"- **Mean length:** {length_stats['mean']}",
        f"- **Median length:** {length_stats['median']}",
        f"- **Standard deviation:** {length_stats['std']}",
        "",
        "## 6. Key Observations for Preprocessing",
        "1. **Class Imbalance:** Class `1` (Medium) dominates the dataset (~74%), while Class `0` (Weak, ~13%) and Class `2` (Strong, ~12%) are minority classes. Stratified splitting and class-weighted or macro-F1 evaluation will be essential.",
        "2. **Malformed/Invalid Records:** Any rows with missing passwords, missing labels, or invalid strength labels must be cleaned before training.",
        "3. **Embedded Commas:** Parsing on the rightmost comma prevents `ParserError` and recovers valid passwords containing commas.",
        "4. **Duplicates:** Any duplicate rows should be checked and removed to prevent data leakage between train and test splits.",
    ])

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("=== DATASET ANALYSIS COMPLETE ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
