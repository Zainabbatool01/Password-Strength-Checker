# Password Strength Checker — Machine Learning & Flask Web Application

An end-to-end machine learning project and responsive web application that classifies password strength (**Weak**, **Medium**, **Strong**) using a trained scikit-learn pipeline served via a Python Flask REST API.

## Project Overview

This university Machine Learning assignment demonstrates the full lifecycle of an applied ML web system:
1. **Dataset Inspection & Preprocessing** of 669,879 password records (`data.csv`), including recovery of 239 valid passwords containing embedded commas.
2. **Feature Engineering** combining 19 domain-specific lexical/entropy features with character-level TF-IDF n-grams inside a leak-free scikit-learn `FeatureUnion`.
3. **Model Training & Comparison** across 4 supervised classifiers (Logistic Regression, Linear SVM, Decision Tree, and Random Forest) on an 80/20 stratified split (535,903 train / 133,976 test) plus 3-fold Stratified Cross-Validation.
4. **Full-Stack Web Integration** connecting a responsive HTML/CSS/JavaScript frontend to a Flask `POST /predict` backend running the serialized `.joblib` pipeline.
5. **Privacy-First Design** ensuring user-entered passwords are never logged, stored, or sent externally.

## Key Features

- **Real ML Predictions:** Classifications are produced directly by the trained scikit-learn pipeline (`models/password_strength_pipeline.joblib`), never hardcoded JavaScript rules.
- **Rich Feature Breakdown:** Displays password length, unique character count, character diversity, Shannon entropy (bits), character-class checklist, and actionable improvement tips.
- **Interactive Responsive UI:** Includes Show/Hide password toggle, animated color-coded strength progress bar, class probabilities, Clear/Reset button, and mobile-friendly layout.
- **Privacy & Security Controls:** Zero password logging, zero database storage, `Cache-Control: no-store` API headers, and raw datasets excluded from version control.

## Model Performance Summary (Held-Out Test Set, N = 133,976)

| Model | Train Accuracy | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Train Time |
|---|---:|---:|---:|---:|---:|---:|
| **Decision Tree** *(Selected)* | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 1.80 s |
| **Random Forest** | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 24.62 s |
| **Logistic Regression** | 99.995% | 99.994% | 99.986% | 99.996% | 99.991% | 3.94 s |
| **Linear SVM** | 99.862% | 99.868% | 99.873% | 99.735% | 99.804% | 15.28 s |

> **Important Dataset & Security Note:** Inspection of `data.csv` revealed that its strength labels follow a strict length boundary (`Weak`: 1–7 chars, `Medium`: 8–13 chars, `Strong`: 14+ chars), which explains the 100% test accuracy of tree-based models. Because of this dataset limitation, machine learning predictions here are **educational statistical estimates** and do not guarantee cryptographic security.

## Technologies Used

- **Language:** Python 3.12
- **Data & ML:** Pandas, NumPy, Scikit-Learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web Backend:** Flask
- **Web Frontend:** HTML5, CSS3, Vanilla JavaScript (`fetch` API)
- **Reporting:** `python-docx`

## Project Folder Structure

```text
Password-Strength-Checker/
├── analyze_dataset.py                       # Phase 1: Raw CSV inspection & analysis
├── preprocess.py                            # Phase 2: Reproducible data cleaning
├── features.py                              # Phase 3: Shared lexical feature transformer
├── train_model.py                           # Phase 4-5: Training, comparison & plots
├── app.py                                   # Phase 6-7: Flask REST API & web server
├── test_app.py                              # Phase 8: Automated API integration tests
├── generate_report.py                       # Phase 9: Word report generator script
├── dataset_analysis_report.md               # Dataset statistics summary
├── Password_Strength_Checker_Project_Report.docx  # Complete university project report
├── requirements.txt                         # Python dependencies
├── README.md                                # Project documentation
├── .gitignore                               # Excludes datasets, venv, and caches
├── models/
│   ├── password_strength_pipeline.joblib    # End-to-end trained ML pipeline
│   └── feature_pipeline.joblib              # Fitted feature extraction pipeline
├── results/
│   ├── class_distribution.png               # Class imbalance bar chart
│   ├── model_comparison.png                 # 4-model evaluation comparison chart
│   ├── confusion_matrix.png                 # Best model confusion matrix heatmap
│   ├── dataset_stats.json                   # Raw dataset metrics
│   ├── preprocessing_summary.json           # Preprocessing counts
│   ├── evaluation_results.json              # Full metrics & example predictions
│   └── api_test_results.json                # Automated API test log
├── screenshots/
│   ├── 01_homepage.png                      # Initial web interface
│   ├── 02_weak_result.png                   # Weak password prediction
│   ├── 03_medium_result.png                 # Medium password prediction
│   └── 04_strong_result.png                 # Strong password prediction
├── templates/
│   └── index.html                           # Responsive HTML frontend
└── static/
    ├── style.css                            # Modern responsive styling
    └── app.js                               # Frontend fetch() API integration
```

## Dataset Instructions

For security and privacy reasons, the raw password dataset (`data.csv`) and cleaned dataset (`cleaned_data.csv`) are excluded from this public repository via `.gitignore`.

To re-run preprocessing and training locally:
1. Place the supplied `data.csv` file (columns: `password,strength`) in the project root directory.
2. Run `python analyze_dataset.py`, `python preprocess.py`, and `python train_model.py`.

The pre-trained model (`models/password_strength_pipeline.joblib`) is already included so you can run the web application immediately without needing `data.csv`.

## Installation Instructions

```bash
# 1. Clone the repository
git clone https://github.com/Zainabbatool01/Password-Strength-Checker.git
cd Password-Strength-Checker

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## How to Train the Model

```bash
# Inspect the dataset
python analyze_dataset.py

# Clean and save cleaned_data.csv
python preprocess.py

# Train, compare 4 models, save best pipeline and charts
python train_model.py
```

## How to Run the Web Application

```bash
# Start the Flask backend server
python app.py
```

Then open your browser and navigate to:
`http://127.0.0.1:5000/`

## API Endpoint Documentation

### `GET /health`
Returns server status and loaded model metadata.

### `POST /predict`
Classifies a password string using the trained machine learning pipeline.

**Request (`application/json`):**
```json
{
  "password": "ExamplePassword123!"
}
```

**Response (`200 OK`):**
```json
{
  "strength": "Strong",
  "strength_code": 2,
  "confidence": 1.0,
  "probabilities": {
    "Weak": 0.0,
    "Medium": 0.0,
    "Strong": 1.0
  },
  "model_name": "Decision Tree",
  "features": {
    "length": 19,
    "has_uppercase": true,
    "has_lowercase": true,
    "has_numbers": true,
    "has_special_characters": true,
    "unique_characters": 16,
    "character_diversity": 0.842,
    "shannon_entropy_bits": 74.6
  },
  "recommendations": [
    "Avoid predictable sequences (like '123', 'abc', or 'qwerty')."
  ],
  "disclaimer": "This prediction is a statistical estimate generated by a machine learning model for educational purposes only and does not guarantee password security."
}
```

**Error Responses (`400 Bad Request`):**
Returned for missing `password` field, empty string, non-JSON body, non-string values, or passwords exceeding 256 characters.

## Testing Instructions

Run the automated backend and API integration test suite:

```bash
python test_app.py
```

## Privacy & Educational Disclaimer

This project is strictly an educational password-strength estimator. Never enter real personal passwords. No entered passwords are saved, logged, or transmitted to external services.
