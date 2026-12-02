# Password Strength Classifier (Machine Learning Web Application)

A complete, reproducible end-to-end Machine Learning project that classifies password strength into three categories (**Weak**, **Medium**, **Strong**). The model is cleaned, engineered, trained, cross-validated, and exported in **Google Colab**, then served through a **Flask REST API** connected to a responsive **HTML5 / CSS3 / JavaScript** frontend.

**GitHub Repository:** https://github.com/Zainabbatool01/Password-Strength-Checker

---

## Project Objectives

1. Inspect and clean a large real-world password dataset (`669,879` raw records) with full row-by-row accounting.
2. Engineer **15 numerical password features** using a single reusable module (`features.py`) shared across training, testing, and web inference.
3. Train and compare four machine learning classifiers (**Logistic Regression**, **Decision Tree**, **Random Forest**, and **Linear SVM**) in **Google Colab** using stratified 80/20 splitting and 3-fold stratified cross-validation.
4. Evaluate the selected model on a held-out test set (`133,922` unseen passwords) and investigate why accuracy reaches `100%` (deterministic length-based dataset labeling).
5. Export the Colab-trained model (`model/password_strength_model.joblib`) and attach it directly to a privacy-preserving Flask web application.

---

## Key Features

- **15 Engineered Password Features**: length, lowercase/uppercase/digit/special counts and ratios, character class count (0–4), unique character count & ratio, Shannon character entropy, longest consecutive repeat run, and 3-character sequential alphanumeric pattern count.
- **Google Colab Training Pipeline**: Executed notebook (`notebooks/password_strength_colab.ipynb`) with saved outputs, evaluation metrics, and high-resolution plots.
- **Real-Time Web UI**: Password input with Show/Hide toggle, strength progress bar, model confidence & class probability pills, character composition cards, engineered ML feature cards, loading indicator, and validation error handling.
- **Privacy by Design**: Entered passwords are never saved to a database, never written to disk, and never printed in Flask server logs.

---

## Technologies Used

- **Machine Learning & Data Science**: Python 3.12, Pandas, NumPy, Scikit-learn (`1.6.1`), Joblib, Matplotlib, Seaborn, Google Colab
- **Backend**: Flask (`3.1.3`), REST JSON API
- **Frontend**: HTML5, CSS3, Vanilla JavaScript (`fetch()`)
- **Documentation & Version Control**: `python-docx`, Git, GitHub

---

## Dataset Information

- **Dataset File**: `data.csv` (Kaggle Password Strength Classifier Dataset — excluded from this public repository via `.gitignore` to avoid publishing raw password lists).
- **Columns**: `password`, `strength` (`0 = Weak`, `1 = Medium`, `2 = Strong`).
- **Original Rows**: `669,879`
- **Rows Removed**: `269` (`239` malformed multi-column CSV rows + `30` non-printable ASCII control-character entries).
- **Cleaned Rows**: `669,610` (`Weak`: `89,680` / `13.39%`, `Medium`: `496,794` / `74.19%`, `Strong`: `83,136` / `12.42%`).
- **How to Supply Locally**: Download `data.csv` from Kaggle and place it at `dataset/original_dataset.csv` (or root `data.csv`) before re-running the notebook.

---

## Model Training in Google Colab & Model Download

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/password_strength_colab.ipynb`.
2. Upload `data.csv` to `/content/data.csv` (or mount Google Drive at `MyDrive/Password_Strength_Project/data.csv`).
3. Run all cells (`Runtime -> Run all`).
4. Download the generated `colab_artifacts.zip` and extract `model/` and `results/` into the project root so `model/password_strength_model.joblib` is available to `app.py`.

### Summary of Colab Results

| Model | 3-Fold CV Accuracy | 3-Fold CV Macro F1 | Balanced Accuracy | CV Time (s) |
| --- | ---: | ---: | ---: | ---: |
| **Decision Tree (Selected)** | **1.000000** | **1.000000** | **1.000000** | **2.74** |
| Random Forest | 1.000000 | 1.000000 | 1.000000 | 31.92 |
| Logistic Regression | 0.999737 | 0.999595 | 0.999882 | 10.16 |
| Linear SVM | 0.998378 | 0.997588 | 0.998552 | 23.75 |

- **Selected Model**: `Decision Tree` (`max_depth=10`, `class_weight="balanced"`) — selected for tying the highest Macro F1 (`1.0000`) while being the fastest (`1.025s` fit), most compact, and most interpretable classifier with `predict_proba` support.
- **Held-Out Test Set (`133,922` passwords)**: Accuracy `1.0000`, Macro F1 `1.0000`, Confusion Matrix `[[17936, 0, 0], [0, 99359, 0], [0, 0, 16627]]`.
- **Critical Finding**: Inspection confirmed `100.00%` agreement between dataset labels and a deterministic password-length rule (`<= 7 -> Weak`, `8–13 -> Medium`, `>= 14 -> Strong`). Consequently, high test accuracy reflects faithful learning of the dataset's labeling rule rather than a complete guarantee of real-world cryptographic security.

---

## Project Folder Structure

```text
Password-Strength-Checker/
├── app.py                              # Flask backend API server
├── features.py                         # Shared 15-feature extraction module
├── test_app.py                         # Automated unit and API integration tests
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Excludes datasets, caches, and archives
├── notebooks/
│   └── password_strength_colab.ipynb   # Executed Google Colab notebook with outputs
├── model/
│   ├── password_strength_model.joblib  # Colab-trained Decision Tree model
│   ├── feature_config.json             # Feature names, order, and character policy
│   └── model_metadata.json             # Training environment and evaluation metadata
├── results/
│   ├── cleaning_summary.csv
│   ├── model_comparison.csv
│   ├── classification_report.csv
│   ├── feature_importance.csv
│   ├── evaluation_metrics.json
│   ├── class_distribution.png
│   ├── password_length_distribution.png
│   ├── feature_comparison_by_class.png
│   ├── model_comparison.png
│   ├── train_vs_test_performance.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── templates/
│   └── index.html                      # Responsive web UI
├── static/
│   ├── css/style.css                   # Styling
│   └── js/script.js                    # Fetch API integration & UI updates
└── documentation/
    ├── Password_Strength_Checker_Project_Report.docx
    └── screenshots/                    # Diagrams, Colab, web UI, terminal, & GitHub screenshots
```

---

## Installation & Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/Zainabbatool01/Password-Strength-Checker.git
cd Password-Strength-Checker

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the Flask backend
python app.py
```

Open your browser and visit: **http://127.0.0.1:5000**

---

## API Documentation

### `GET /health`
Verifies that the Flask server is running and the Colab-trained model loaded successfully.

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "Decision Tree",
  "trained_in": "Google Colab",
  "feature_count": 15,
  "error": null
}
```

### `POST /predict`
Request body (`Content-Type: application/json`):
```json
{
  "password": "P@ssw0rd!2026#Sec"
}
```

Response (`200 OK`):
```json
{
  "class_id": 2,
  "label": "Strong",
  "confidence": 1.0,
  "probabilities": {
    "Weak": 0.0,
    "Medium": 0.0,
    "Strong": 1.0
  },
  "counts": {
    "length": 17,
    "lowercase": 7,
    "uppercase": 2,
    "numerical": 5,
    "special": 3
  },
  "features": {
    "length": 17,
    "char_class_count": 4,
    "unique_char_count": 14,
    "unique_char_ratio": 0.823529,
    "entropy": 3.734522,
    "longest_repeat_run": 2,
    "sequential_pattern_count": 0
  },
  "model_info": {
    "model_name": "Decision Tree",
    "trained_in": "Google Colab"
  }
}
```

---

## Running Tests

```bash
python -m unittest test_app.py -v
```

---

## Privacy Notice

This application processes passwords strictly in memory for real-time feature extraction and classification. No passwords are stored in any database or file, and the backend intentionally omits password strings from all console/server logs.
