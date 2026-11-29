# Password Strength Checker — Pure Python ML + HTML/CSS/JavaScript Web App

An end-to-end machine learning project and responsive web application built with **pure HTML, CSS, and JavaScript** for the frontend and **pure Python (standard library only)** for both machine learning and the web backend — **without Scikit-Learn, without Joblib, and without Flask**.

## Project Overview

This university Machine Learning assignment implements the entire ML and web stack from scratch:
1. **Pure-Python Dataset Analysis & Preprocessing** ([analyze_dataset.py](analyze_dataset.py), [preprocess.py](preprocess.py)) of 669,879 password records (`data.csv`), recovering all 239 valid passwords containing embedded commas.
2. **Pure-Python Feature Engineering** ([features.py](features.py)) extracting 19 numerical lexical and Shannon-entropy features shared across training, testing, and live inference.
3. **4 From-Scratch Machine Learning Classifiers** ([ml_models.py](ml_models.py), [train_model.py](train_model.py)):
   - Gaussian Naive Bayes
   - Multinomial Logistic Regression (Softmax + Mini-Batch SGD)
   - CART Decision Tree Classifier (Gini Impurity)
   - Random Forest Classifier (Bagged Ensemble of CART Trees)
   - Plus `StandardScaler`, stratified 80/20 splitting, 3-fold Stratified Cross-Validation, and pure JSON model serialization (`models/password_strength_model.json`, 2.3 KB).
4. **Pure-Python HTTP Backend** ([app.py](app.py)) using Python's built-in `http.server` (`ThreadingHTTPServer`) serving the frontend and exposing `GET /health` and `POST /predict`.
5. **Pure HTML / CSS / JavaScript Frontend** ([frontend/index.html](frontend/index.html), [frontend/style.css](frontend/style.css), [frontend/app.js](frontend/app.js)) communicating with Python via `fetch()`.

## Model Performance Summary (Held-Out Test Set, N = 133,975)

| Pure-Python Model | Train Accuracy | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Train Time |
|---|---:|---:|---:|---:|---:|---:|
| **Decision Tree** *(Selected)* | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 11.08 s |
| **Random Forest** | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 13.85 s |
| **Logistic Regression (SGD)** | 99.76% | 99.77% | 99.64% | 99.66% | 99.65% | 7.52 s |
| **Gaussian Naive Bayes** | 98.47% | 98.44% | 98.18% | 97.27% | 97.70% | 1.08 s |

> **Dataset & Security Note:** Inspection of `data.csv` revealed that its ground-truth strength labels partition strictly by password length (`Weak`: 1–7 chars, `Medium`: 8–13 chars, `Strong`: 14–220 chars). Predictions are statistical ML estimates for educational purposes only and do not guarantee cryptographic security.

## Technologies Used

- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`fetch` API) — zero frameworks, zero templates.
- **Backend & Machine Learning:** Python 3.12 Standard Library ONLY (`http.server`, `json`, `csv`, `math`, `random`, `collections`, `re`, `urllib.request`) — **no Flask, no Scikit-Learn, no Joblib, no Pandas, no NumPy**.

## Project Folder Structure

```text
Password-Strength-Checker/
├── analyze_dataset.py                       # Pure-Python dataset analysis
├── preprocess.py                            # Pure-Python data cleaning
├── features.py                              # Pure-Python 19 lexical/entropy features
├── ml_models.py                             # From-scratch ML algorithms + JSON I/O
├── train_model.py                           # Pure-Python training, CV & evaluation
├── app.py                                   # Pure-Python http.server backend API
├── test_app.py                              # Pure-Python automated API test suite
├── generate_report.py                       # Word report generator script
├── dataset_analysis_report.md               # Dataset statistics summary
├── Password_Strength_Checker_Project_Report.docx  # Complete university project report
├── requirements.txt                         # Zero runtime dependencies note
├── README.md                                # Project documentation
├── .gitignore                               # Excludes datasets and caches
├── frontend/
│   ├── index.html                           # Pure HTML5 UI
│   ├── style.css                            # Pure CSS3 responsive styling
│   └── app.js                               # Pure Vanilla JS fetch() integration
├── models/
│   └── password_strength_model.json         # Trained pure-Python JSON ML model (2.3 KB)
├── results/
│   ├── class_distribution.png               # Class distribution chart
│   ├── model_comparison.png                 # 4-model comparison chart
│   ├── confusion_matrix.png                 # Best model confusion matrix heatmap
│   ├── dataset_stats.json                   # Dataset statistics
│   ├── preprocessing_summary.json           # Preprocessing counts
│   ├── evaluation_results.json              # Full metrics & example predictions
│   └── api_test_results.json                # Automated API test log
└── screenshots/
    ├── 01_homepage.png                      # Initial web interface
    ├── 02_weak_result.png                   # Weak password prediction
    ├── 03_medium_result.png                 # Medium password prediction
    └── 04_strong_result.png                 # Strong password prediction
```

## How to Run (Zero `pip install` Required!)

```bash
# 1. Clone the repository
git clone https://github.com/Zainabbatool01/Password-Strength-Checker.git
cd Password-Strength-Checker

# 2. Start the pure-Python backend server directly (Python 3.10+)
python app.py
```

Open your browser at `http://127.0.0.1:5000/`.

## How to Retrain the Model Locally

Place the instructor-supplied `data.csv` in the project root (excluded from GitHub for privacy), then run:

```bash
python analyze_dataset.py
python preprocess.py
python train_model.py
```

## How to Run Automated Tests

```bash
python test_app.py
```

## API Endpoints

- `GET /health` — Returns server status and loaded pure-Python model metadata.
- `POST /predict` — Accepts `{"password": "..."}` and returns the ML predicted strength (`Weak` / `Medium` / `Strong`), class probabilities, 19-feature summary, and suggestions with `Cache-Control: no-store`.

## Privacy & Educational Disclaimer

This project is strictly an educational password-strength estimator. Never enter real personal passwords. No entered passwords are saved, logged, or transmitted externally.
