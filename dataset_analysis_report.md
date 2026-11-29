# Password Dataset Analysis Report

## 1. File Overview
- **File Name:** `data.csv`
- **File Size:** 8,713,632 bytes (8.31 MB)
- **Format:** Comma-Separated Values (CSV)
- **Header:** `password,strength`
- **Total Data Lines:** 669,879
- **Columns (2):** `password` (input text), `strength` (target label)

## 2. CSV Parsing & Structural Findings
- **Lines with >1 comma (passwords containing commas):** 239
- **Lines with 0 commas:** 0
- **Empty lines:** 0
- **Standard `pandas.read_csv(on_bad_lines='skip')` loaded rows:** 669,640 (skipped 239 lines)
- **Rightmost-comma parser loaded rows:** 669,879

> **Note:** Because some passwords legitimately contain commas (`,`), a naive CSV reader raises a `ParserError` or drops those rows. Splitting each line on the rightmost comma preserves passwords containing commas while still identifying genuinely malformed lines.

## 3. Data Quality Summary
- **Missing `password` values:** 0
- **Missing `strength` values:** 0
- **Invalid/unexpected `strength` values (not in {0, 1, 2}):** 0
- **Unique passwords:** 669,879
- **Exact duplicate rows:** 0
- **Duplicate password entries:** 0
- **Passwords with conflicting strength labels:** 0

## 4. Class Distribution (Valid Labels)
| Strength Class | Count | Percentage |
|---|---:|---:|
| Weak (0) | 89,702 | 13.39% |
| Medium (1) | 496,801 | 74.16% |
| Strong (2) | 83,376 | 12.45% |

## 5. Password Length Statistics
- **Minimum length:** 1
- **Maximum length:** 220
- **Mean length:** 10.01
- **Median length:** 9.0
- **Standard deviation:** 2.93

## 6. Key Observations for Preprocessing
1. **Class Imbalance:** Class `1` (Medium) dominates the dataset (~74%), while Class `0` (Weak, ~13%) and Class `2` (Strong, ~12%) are minority classes. Stratified splitting and class-weighted or macro-F1 evaluation will be essential.
2. **Malformed/Invalid Records:** Any rows with missing passwords, missing labels, or invalid strength labels must be cleaned before training.
3. **Embedded Commas:** Parsing on the rightmost comma prevents `ParserError` and recovers valid passwords containing commas.
4. **Duplicates:** Any duplicate rows should be checked and removed to prevent data leakage between train and test splits.
