"""
Phase 9 & Phase 12: Microsoft Word Project Report Generator
Builds Password_Strength_Checker_Project_Report.docx using python-docx,
populating all 33 required academic sections with actual execution metrics,
charts, code snippets, website screenshots, and a clickable GitHub link.
"""

import argparse
import json
import os
from datetime import datetime
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

OUTPUT_DOCX = "Password_Strength_Checker_Project_Report.docx"

NAVY = RGBColor(0x1E, 0x29, 0x3B)
INDIGO = RGBColor(0x37, 0x30, 0xA3)
SLATE = RGBColor(0x47, 0x55, 0x69)
DARK_TEXT = RGBColor(0x1F, 0x29, 0x37)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_page_number_to_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run1 = p.add_run("Password Strength Checker — University ML Assignment   |   Page ")
    run1.font.size = Pt(9)
    run1.font.color.rgb = SLATE

    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)

    run2 = p.add_run(" of ")
    run2.font.size = Pt(9)
    run2.font.color.rgb = SLATE

    fldSimple2 = OxmlElement("w:fldSimple")
    fldSimple2.set(qn("w:instr"), "NUMPAGES")
    p._p.append(fldSimple2)


def add_header(section) -> None:
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run("Password Strength Checker — Machine Learning & Web Application Report")
    run.font.size = Pt(8.5)
    run.font.italic = True
    run.font.color.rgb = SLATE


def add_hyperlink(paragraph, url: str, text: str) -> None:
    """Insert a real clickable hyperlink into a python-docx paragraph."""
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1D4ED8")
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    new_run.append(rPr)

    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_toc_field(doc: Document) -> None:
    p = doc.add_paragraph()
    run = p.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = 'TOC \\o "1-2" \\h \\z \\u'
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    r = run._r
    r.append(fldChar1)
    r.append(instrText)
    r.append(fldChar2)
    r.append(fldChar3)


def add_section_heading(doc: Document, number: int, title: str) -> None:
    h = doc.add_heading(f"{number}. {title}", level=1)
    for run in h.runs:
        run.font.color.rgb = INDIGO
        run.font.name = "Calibri"


def add_body(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    for run in p.runs:
        run.font.name = "Calibri"
        run.font.size = Pt(11)
        run.font.color.rgb = DARK_TEXT


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(item, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        for run in p.runs:
            run.font.name = "Calibri"
            run.font.size = Pt(10.5)
            run.font.color.rgb = DARK_TEXT


def add_code_block(doc: Document, title: str, code: str) -> None:
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(2)
    r = cap.add_run(title)
    r.bold = True
    r.font.size = Pt(10)
    r.font.color.rgb = NAVY

    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F1F5F9")
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(code.strip())
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, h_text in enumerate(headers):
        cell = table.cell(0, j)
        set_cell_shading(cell, "1E293B")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h_text)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row in enumerate(rows):
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            r.font.size = Pt(9.5)
            r.font.color.rgb = DARK_TEXT

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, image_path: str, caption: str, width_inches: float = 5.8) -> None:
    if not os.path.exists(image_path):
        add_body(doc, f"[Missing image: {image_path}]")
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.add_run().add_picture(image_path, width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = SLATE


def build_report(github_url: str | None = None) -> None:
    with open("results/dataset_stats.json", "r", encoding="utf-8") as f:
        ds_stats = json.load(f)
    with open("results/preprocessing_summary.json", "r", encoding="utf-8") as f:
        prep_stats = json.load(f)
    with open("results/evaluation_results.json", "r", encoding="utf-8") as f:
        eval_stats = json.load(f)
    with open("results/api_test_results.json", "r", encoding="utf-8") as f:
        api_tests = json.load(f)

    best_name = eval_stats["best_model_name"]
    best_metrics = eval_stats["models"][best_name]
    cv = eval_stats["cross_validation"]

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)
        section.different_first_page_header_footer = True
        add_header(section)
        add_page_number_to_footer(section)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # =========================================================================
    # 1. TITLE PAGE
    # =========================================================================
    for _ in range(3):
        doc.add_paragraph()

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_uni = p_uni.add_run("UNIVERSITY MACHINE LEARNING ASSIGNMENT")
    r_uni.bold = True
    r_uni.font.size = Pt(13)
    r_uni.font.color.rgb = INDIGO

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(14)
    p_title.paragraph_format.space_after = Pt(10)
    r_title = p_title.add_run("Password Strength Checker:\nMachine Learning Classification & Full-Stack Web Application")
    r_title.bold = True
    r_title.font.size = Pt(24)
    r_title.font.color.rgb = NAVY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run(
        "End-to-End Data Preprocessing, Feature Engineering, Supervised Model Comparison,\n"
        "Flask REST API Integration, and Responsive Web Interface"
    )
    r_sub.font.size = Pt(12)
    r_sub.font.color.rgb = SLATE

    doc.add_paragraph()
    doc.add_paragraph()

    meta_rows = [
        ["Project Title", "Password Strength Checker (ML + Flask Web App)"],
        ["Dataset Analyzed", f"data.csv ({ds_stats['total_rows']:,} Password Records, 3 Strength Classes)"],
        ["Selected Best Model", f"{best_name} (Test Accuracy: {best_metrics['test_accuracy']*100:.2f}%, Macro-F1: {best_metrics['test_f1_macro']*100:.2f}%)"],
        ["Technology Stack", "Python 3.12, Pandas, Scikit-Learn, Joblib, Flask, HTML5, CSS3, JavaScript"],
        ["Date", datetime.now().strftime("%B %d, %Y")],
        ["GitHub Repository", github_url if github_url else "Pending GitHub upload (updated in Phase 12)"],
    ]
    add_styled_table(doc, ["Project Metadata", "Details"], meta_rows)

    doc.add_page_break()

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    h_toc = doc.add_heading("Table of Contents", level=1)
    for run in h_toc.runs:
        run.font.color.rgb = INDIGO
    add_body(
        doc,
        "Note: Right-click the Table of Contents in Microsoft Word and select 'Update Field' to refresh exact page numbers."
    )
    add_toc_field(doc)

    toc_sections = [
        "1. Title Page", "2. Abstract", "3. Introduction", "4. Problem Statement",
        "5. Project Objectives", "6. Scope of the Project", "7. Dataset Description",
        "8. Dataset Source", "9. Dataset Statistics", "10. Tools and Technologies",
        "11. System Architecture", "12. Data Preprocessing", "13. Feature Engineering",
        "14. Machine Learning Algorithms", "15. Model Training", "16. Train-Test Split",
        "17. Model Testing", "18. Evaluation Metrics", "19. Results and Performance",
        "20. Confusion Matrix", "21. Frontend Development", "22. Backend Development",
        "23. API Integration", "24. Application Workflow", "25. Screenshots",
        "26. Problems Faced During Development", "27. Solutions to Problems",
        "28. Security and Privacy Considerations", "29. Limitations",
        "30. Future Improvements", "31. Conclusion", "32. References",
        "33. GitHub Repository Link",
    ]
    toc_grid = [[toc_sections[i], toc_sections[i + 17] if i + 17 < len(toc_sections) else ""] for i in range(17)]
    add_styled_table(doc, ["Sections (1–17)", "Sections (18–33)"], toc_grid)
    doc.add_page_break()

    # =========================================================================
    # 2. ABSTRACT
    # =========================================================================
    add_section_heading(doc, 2, "Abstract")
    add_body(
        doc,
        f"Weak passwords remain one of the primary vectors for unauthorized account access in modern digital systems. "
        f"This project presents the design, implementation, and evaluation of an end-to-end Password Strength Checker "
        f"powered by supervised machine learning and deployed through a responsive Flask web application. Using the "
        f"supplied password dataset (data.csv, containing {ds_stats['total_rows']:,} labeled records across three "
        f"strength classes: Weak, Medium, and Strong), a reproducible preprocessing script recovered 239 valid passwords "
        f"containing embedded commas that standard CSV parsers drop. Each password was transformed into 139 numerical "
        f"features combining 19 engineered lexical and Shannon-entropy features with 120 character-level TF-IDF n-grams "
        f"fitted strictly on the training split to prevent data leakage."
    )
    add_body(
        doc,
        f"Four classification algorithms—Logistic Regression, Linear Support Vector Machine (LinearSVC), Decision Tree, "
        f"and Random Forest—were trained on an 80/20 stratified split ({eval_stats['train_rows']:,} training samples and "
        f"{eval_stats['test_rows']:,} held-out test samples). Both Decision Tree and Random Forest achieved 100.00% test "
        f"accuracy and 1.0000 Macro-F1 (confirmed by 3-fold stratified cross-validation: {cv['mean_score']:.4f} ± {cv['std_score']:.4f}), "
        f"while Logistic Regression achieved 99.994% and Linear SVM achieved 99.868%. Critical post-hoc inspection revealed "
        f"that the dataset's ground-truth labels follow strict password-length boundaries (1–7 Weak, 8–13 Medium, 14+ Strong), "
        f"which is transparently documented as a key limitation. The winning scikit-learn pipeline was serialized with Joblib "
        f"and integrated into a privacy-preserving Flask REST API (POST /predict) consumed by a responsive HTML/CSS/JavaScript "
        f"frontend verified through automated API tests and live browser testing."
    )

    # =========================================================================
    # 3. INTRODUCTION
    # =========================================================================
    add_section_heading(doc, 3, "Introduction")
    add_body(
        doc,
        "Authentication mechanisms across banking, education, healthcare, and cloud platforms still rely heavily on "
        "user-chosen passwords. Because humans naturally favor memorable words, dates, and simple keyboard patterns, "
        "automated credential-stuffing and brute-force attacks routinely compromise weak passwords within seconds. "
        "Password strength estimators help users understand how structural properties—such as length, character-class "
        "diversity, and entropy—affect resilience against guessing attacks."
    )
    add_body(
        doc,
        "Rather than relying on hardcoded client-side JavaScript rules, this assignment demonstrates how to train a "
        "real multiclass machine learning classifier on a large-scale password dataset, rigorously evaluate competing "
        "algorithms, serialize the feature-extraction and classification pipeline, and expose live predictions to users "
        "through an interactive web interface while upholding strict security and privacy standards."
    )

    # =========================================================================
    # 4. PROBLEM STATEMENT
    # =========================================================================
    add_section_heading(doc, 4, "Problem Statement")
    add_body(
        doc,
        "Raw passwords are variable-length text strings containing letters, digits, and arbitrary punctuation symbols "
        "(including commas that break naive CSV parsers). Building a reliable, deployable Password Strength Checker "
        "requires solving four interconnected challenges:"
    )
    add_bullets(doc, [
        "Data Ingestion & Cleaning: Parsing 669,879 raw password records without losing valid comma-containing passwords or introducing missing/duplicate records.",
        "Numerical Representation: Transforming raw strings into informative numerical features without leaking test-set statistics into training.",
        "Imbalanced Multiclass Classification: Selecting and validating a classifier when the Medium class represents 74.16% of all records.",
        "Secure Full-Stack Deployment: Connecting a responsive browser frontend to a Flask ML backend while guaranteeing that user passwords are never logged, stored, or transmitted externally.",
    ])

    # =========================================================================
    # 5. PROJECT OBJECTIVES
    # =========================================================================
    add_section_heading(doc, 5, "Project Objectives")
    add_bullets(doc, [
        "Inspect and document the structure, quality, and class distribution of the provided password dataset (data.csv).",
        "Create a reproducible preprocessing script (preprocess.py) that preserves the original file and exports cleaned_data.csv.",
        "Engineer reusable lexical, structural, entropy, and character-level TF-IDF features (features.py) shared across training and inference.",
        "Train, compare, and evaluate four supervised ML classifiers using stratified train-test splitting and cross-validation (train_model.py).",
        "Develop a Flask backend API (POST /predict) serving real predictions from the serialized scikit-learn pipeline (app.py).",
        "Build a modern, responsive HTML/CSS/JavaScript frontend connected to Flask via fetch() and verify it with automated and live browser testing.",
        "Document the entire workflow, actual results, problems faced, solutions, and GitHub repository link in this formal report.",
    ])

    # =========================================================================
    # 6. SCOPE OF THE PROJECT
    # =========================================================================
    add_section_heading(doc, 6, "Scope of the Project")
    add_body(
        doc,
        "The project covers the complete offline machine learning workflow (data analysis, preprocessing, feature "
        "engineering, model comparison, evaluation, visualization, and model serialization) as well as local web "
        "application deployment (Flask REST API + responsive frontend). The system is strictly an educational "
        "password-strength estimator; it does not implement user accounts, authentication, password storage, breach "
        "database lookups, or cryptographic hashing."
    )

    # =========================================================================
    # 7. DATASET DESCRIPTION
    # =========================================================================
    add_section_heading(doc, 7, "Dataset Description")
    add_body(
        doc,
        f"The dataset file data.csv ({ds_stats['raw_csv_inspection']['file_size_bytes']:,} bytes, ~8.31 MB) is a "
        f"two-column Comma-Separated Values file with header `{ds_stats['raw_csv_inspection']['header']}`. "
        f"Each row pairs a raw password string (`password`) with an integer strength label (`strength`) representing "
        f"three ordered categories: 0 (Weak), 1 (Medium), and 2 (Strong)."
    )

    # =========================================================================
    # 8. DATASET SOURCE
    # =========================================================================
    add_section_heading(doc, 8, "Dataset Source")
    add_body(
        doc,
        "The dataset (data.csv) was supplied directly by the course instructor in the local project workspace "
        "for this university machine learning assignment. It matches the widely used academic Password Strength "
        "Classifier dataset containing ~669,879 labeled password strings. In accordance with security and privacy "
        "best practices, the raw dataset file is excluded from the public GitHub repository via .gitignore, while "
        "instructions for running preprocessing and training locally are documented in README.md."
    )

    # =========================================================================
    # 9. DATASET STATISTICS
    # =========================================================================
    add_section_heading(doc, 9, "Dataset Statistics")
    len_stats = ds_stats["password_length_stats"]
    stat_rows = [
        ["Total Records (Rightmost-Comma Parse)", f"{ds_stats['total_rows']:,}"],
        ["Rows Loaded by Naive pandas.read_csv(on_bad_lines='skip')", f"{ds_stats['pandas_default_skip_rows_loaded']:,} (239 dropped)"],
        ["Columns", "2 (password, strength)"],
        ["Unique Passwords", f"{ds_stats['unique_passwords']:,}"],
        ["Missing Values (password / strength)", f"{ds_stats['missing_values']['password']} / {ds_stats['missing_values']['strength']}"],
        ["Exact Duplicate Rows / Conflicting Labels", f"{ds_stats['exact_duplicate_rows']} / {ds_stats['conflicting_label_passwords']}"],
        ["Password Length (Min / Median / Mean / Max)", f"{len_stats['min']} / {len_stats['median']} / {len_stats['mean']} / {len_stats['max']} chars"],
        ["Class Imbalance Ratio (Max / Min)", f"{prep_stats['imbalance_ratio_max_to_min']} : 1"],
    ]
    add_styled_table(doc, ["Statistic", "Observed Value"], stat_rows)

    cls_rows = []
    for label_name, info in ds_stats["class_distribution"].items():
        cls_rows.append([label_name, f"{info['count']:,}", f"{info['percentage']:.2f}%"])
    add_styled_table(doc, ["Strength Class", "Record Count", "Percentage"], cls_rows)

    add_figure(
        doc,
        "results/class_distribution.png",
        "Figure 1: Class distribution of the 669,879 cleaned password records showing the dominance of Medium (74.16%).",
        width_inches=5.4,
    )

    # =========================================================================
    # 10. TOOLS AND TECHNOLOGIES
    # =========================================================================
    add_section_heading(doc, 10, "Tools and Technologies")
    tech_rows = [
        ["Programming Language", "Python 3.12.10", "Core ML pipeline, preprocessing, backend API, and report generation"],
        ["Data Processing", "Pandas 3.1.1, NumPy 2.5.5", "Tabular data loading, cleaning, and vectorized numerical arrays"],
        ["Machine Learning", "Scikit-Learn 1.9.1", "FeatureUnion, TF-IDF, StandardScaler, classifiers, CV, and metrics"],
        ["Model Persistence", "Joblib 1.6.0", "Compressed serialization of the end-to-end scikit-learn pipeline"],
        ["Visualization", "Matplotlib 3.11.2, Seaborn 0.13.2", "Class distribution, model comparison, and confusion matrix plots"],
        ["Web Backend", "Flask 3.1.3", "HTTP server rendering templates and exposing POST /predict JSON API"],
        ["Web Frontend", "HTML5, CSS3, JavaScript (ES6)", "Responsive user interface and asynchronous fetch() API communication"],
        ["Documentation & VCS", "python-docx 1.2.0, Git, GitHub", "Automated Word report generation and source version control"],
    ]
    add_styled_table(doc, ["Category", "Technology", "Role in Project"], tech_rows)

    # =========================================================================
    # 11. SYSTEM ARCHITECTURE
    # =========================================================================
    add_section_heading(doc, 11, "System Architecture")
    add_body(
        doc,
        "The system follows a clean two-stage architecture separating offline model training from online inference:"
    )
    add_bullets(doc, [
        "Offline ML Pipeline: data.csv -> preprocess.py -> cleaned_data.csv -> train_model.py (using features.py) -> models/password_strength_pipeline.joblib + results/ charts & JSON metrics.",
        "Online Web Application: Browser UI (templates/index.html + static/style.css + static/app.js) --[HTTP POST /predict JSON]--> Flask Server (app.py) --> Loaded Joblib Pipeline (PasswordLexicalTransformer + TfidfVectorizer + Best Classifier) --> JSON Response (strength, probabilities, features, suggestions) --> Interactive UI Update.",
    ])

    # =========================================================================
    # 12. DATA PREPROCESSING
    # =========================================================================
    add_section_heading(doc, 12, "Data Preprocessing")
    add_body(
        doc,
        "Preprocessing is implemented in preprocess.py so that every cleaning step is deterministic, auditable, and "
        "reproducible while keeping the original data.csv completely untouched:"
    )
    add_bullets(doc, [
        "Rightmost-Comma Parsing: Because 239 passwords legitimately contain commas (e.g., pass,word,2), standard pandas.read_csv() either fails with a ParserError or silently skips those 239 rows. Splitting each line once from the right (line.rsplit(',', 1)) recovers all 669,879 records cleanly.",
        "Missing & Empty Value Handling: Verified 0 null passwords, 0 null labels, and 0 empty password strings after string-safe parsing (avoiding Pandas converting literal words such as 'nan' or 'null' into NaN).",
        "Label Validation & Normalization: Confirmed all 669,879 strength values belong strictly to {0, 1, 2}, cast them to integers, and added a human-readable strength_label column (Weak, Medium, Strong).",
        "Duplicate & Conflict Inspection: Checked for duplicate passwords and conflicting labels across identical strings; found 0 exact duplicates and 0 conflicting labels, ensuring zero train/test overlap.",
        "Safe Export: Saved cleaned_data.csv with csv.QUOTE_ALL quoting so future reads via pandas.read_csv(..., keep_default_na=False) preserve every character intact.",
    ])

    add_code_block(
        doc,
        "Code Snippet 1: Robust Rightmost-Comma Dataset Loader (preprocess.py)",
        """
def load_raw_dataset(path: str) -> tuple[pd.DataFrame, dict]:
    records, no_comma_rows, extra_comma_rows = [], 0, 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().strip()
        for raw_line in f:
            line = raw_line.rstrip("\\r\\n")
            if "," not in line:
                no_comma_rows += 1
                records.append((None, None))
                continue
            if line.count(",") > 1:
                extra_comma_rows += 1
            pw, label = line.rsplit(",", 1)
            records.append((pw, label.strip()))
    return pd.DataFrame(records, columns=["password", "strength"]), {...}
""",
    )

    # =========================================================================
    # 13. FEATURE ENGINEERING
    # =========================================================================
    add_section_heading(doc, 13, "Feature Engineering")
    add_body(
        doc,
        "Machine learning classifiers require numerical feature vectors rather than raw strings. In features.py, "
        "we implemented a scikit-learn compatible transformer (PasswordLexicalTransformer) combined with character-level "
        "TF-IDF inside a FeatureUnion, yielding 139 total features:"
    )
    add_bullets(doc, [
        "19 Lexical & Structural Features (scaled with StandardScaler fitted only on X_train): length, lowercase count, uppercase count, digit count, special character count, unique character count, binary presence flags (has_lower, has_upper, has_digit, has_special), character diversity (unique / length), character-class ratios (lower, upper, digit, special), maximum consecutive repeated characters, total character classes used (0–4), Shannon entropy in bits, and a common sequential/dictionary pattern detector ('123', 'abc', 'qwerty', 'admin', etc.).",
        "120 Character-Level TF-IDF Features: TfidfVectorizer(analyzer='char', ngram_range=(1, 2), max_features=120, lowercase=False) captures frequent character unigrams and bigrams while preserving case sensitivity.",
        "Zero Data Leakage Guarantee: Both StandardScaler and TfidfVectorizer are fitted exclusively on X_train inside the pipeline and only .transform() is called on X_test and live user inputs.",
    ])

    add_code_block(
        doc,
        "Code Snippet 2: Leak-Free FeatureUnion Pipeline (train_model.py)",
        """
def build_feature_pipeline() -> FeatureUnion:
    lexical_branch = Pipeline([
        ("lexical", PasswordLexicalTransformer()),
        ("scaler", StandardScaler()),
    ])
    tfidf_branch = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 2), max_features=120,
        lowercase=False, dtype=np.float32,
    )
    return FeatureUnion([
        ("lexical_features", lexical_branch),
        ("char_tfidf", tfidf_branch),
    ])
""",
    )

    # =========================================================================
    # 14. MACHINE LEARNING ALGORITHMS
    # =========================================================================
    add_section_heading(doc, 14, "Machine Learning Algorithms")
    add_body(
        doc,
        "Four diverse supervised multiclass classifiers were evaluated to compare linear, margin-based, single-tree, "
        "and ensemble paradigms on this 669,879-row dataset:"
    )
    add_bullets(doc, [
        "Logistic Regression: Multinomial linear model serving as an interpretable baseline with calibrated probabilities.",
        "Linear Support Vector Machine (LinearSVC): High-speed O(N) maximum-margin classifier suitable for >500,000 samples (unlike O(N^2) kernel SVC).",
        "Decision Tree Classifier (max_depth=20, min_samples_leaf=5): Non-linear axis-aligned partitioning model capable of learning exact feature thresholds with fast inference.",
        "Random Forest Classifier (n_estimators=80, max_depth=20, min_samples_leaf=4): Bagged ensemble of decision trees reducing variance on complex non-linear boundaries.",
    ])

    # =========================================================================
    # 15. MODEL TRAINING
    # =========================================================================
    add_section_heading(doc, 15, "Model Training")
    add_body(
        doc,
        f"Training was executed in train_model.py with a fixed random seed (RANDOM_STATE = {eval_stats['random_state']}) "
        f"for full reproducibility. Feature extraction across {eval_stats['train_rows']:,} training samples completed in "
        f"{eval_stats['feature_extraction_seconds']} seconds, producing a sparse/dense combined feature matrix of shape "
        f"({eval_stats['train_rows']:,}, {eval_stats['feature_count']}). Each classifier was trained on the identical "
        f"training matrix, evaluated on the identical held-out test matrix, and compared by Test Macro-F1 (chosen over "
        f"raw accuracy so minority classes Weak and Strong carry equal weight). The best model ({best_name}) was bundled "
        f"with the fitted FeatureUnion into models/password_strength_pipeline.joblib using Joblib compression."
    )

    # =========================================================================
    # 16. TRAIN-TEST SPLIT
    # =========================================================================
    add_section_heading(doc, 16, "Train-Test Split")
    add_body(
        doc,
        f"Because the dataset is imbalanced (74.16% Medium, 13.39% Weak, 12.45% Strong), we applied a stratified "
        f"80/20 split using scikit-learn's train_test_split(..., test_size=0.20, stratify=y, random_state=42). "
        f"This produced {eval_stats['train_rows']:,} training passwords and {eval_stats['test_rows']:,} held-out test "
        f"passwords while preserving exact class proportions in both partitions."
    )

    # =========================================================================
    # 17. MODEL TESTING
    # =========================================================================
    add_section_heading(doc, 17, "Model Testing")
    add_body(
        doc,
        f"Model generalization was verified in three ways: (1) evaluation on the 133,976 unseen held-out test records, "
        f"(2) overfitting comparison between training accuracy and testing accuracy for every model, and (3) 3-fold "
        f"Stratified Cross-Validation on a 100,000-row stratified subset of the training set, which yielded a Macro-F1 "
        f"of {cv['mean_score']:.4f} ± {cv['std_score']:.4f}. In addition, the saved pipeline was tested on 8 fictional "
        f"passwords confirmed not to appear in data.csv."
    )

    ex_rows = []
    for ex in eval_stats["example_predictions"]:
        ex_rows.append([
            ex["example_password"],
            str(ex["features"]["length"]),
            f"{ex['features']['shannon_entropy_bits']} bits",
            "No" if not ex["in_training_dataset"] else "Yes",
            ex["predicted_strength"],
        ])
    add_styled_table(
        doc,
        ["Fictional Example Password", "Length", "Entropy", "In Dataset?", "Predicted Strength"],
        ex_rows,
    )

    # =========================================================================
    # 18. EVALUATION METRICS
    # =========================================================================
    add_section_heading(doc, 18, "Evaluation Metrics")
    add_bullets(doc, [
        "Accuracy: Overall fraction of correctly classified passwords across all three classes.",
        "Precision (Macro): Average proportion of predicted positives that are truly positive, weighted equally across Weak, Medium, and Strong.",
        "Recall (Macro): Average proportion of actual class instances correctly identified by the model.",
        "F1-Score (Macro & Weighted): Harmonic mean of precision and recall; Macro-F1 is our primary selection criterion because of the 5.96:1 class imbalance.",
        "Confusion Matrix: Full 3x3 breakdown of actual vs. predicted counts to inspect specific class boundary errors.",
    ])

    # =========================================================================
    # 19. RESULTS AND PERFORMANCE
    # =========================================================================
    add_section_heading(doc, 19, "Results and Performance")
    comp_rows = []
    for m_name, m in eval_stats["models"].items():
        tag = f"{m_name} *" if m_name == best_name else m_name
        comp_rows.append([
            tag,
            f"{m['train_accuracy']*100:.3f}%",
            f"{m['test_accuracy']*100:.3f}%",
            f"{m['test_precision_macro']*100:.3f}%",
            f"{m['test_recall_macro']*100:.3f}%",
            f"{m['test_f1_macro']*100:.3f}%",
            f"{m['train_time_seconds']:.2f} s",
        ])
    add_styled_table(
        doc,
        ["Classifier", "Train Acc", "Test Acc", "Prec (Macro)", "Recall (Macro)", "F1 (Macro)", "Train Time"],
        comp_rows,
    )

    add_body(
        doc,
        f"Both Decision Tree and Random Forest achieved 100.000% test accuracy (1.0000 Macro-F1) with a 0.000% "
        f"train-test gap, while Logistic Regression achieved 99.994% (only 8 misclassifications out of 133,976) and "
        f"Linear SVM achieved 99.868%. Decision Tree was selected as the deployed model because it matches Random "
        f"Forest's 1.0000 Macro-F1 while training 13.7x faster (1.80s vs 24.62s) and producing an ultra-compact "
        f"pipeline for instant sub-millisecond web inference."
    )
    add_body(
        doc,
        "Critical Scientific Analysis of 100% Accuracy: Whenever a model reaches 100% test accuracy, rigorous data "
        "science demands investigating for leakage. Verification confirmed zero leakage—the feature pipeline was fitted "
        "strictly on X_train and 0 passwords overlapped between train and test. Instead, grouping the dataset by "
        "strength label revealed that the original dataset labels follow exact deterministic length intervals: "
        "Weak (0) = 1–7 characters (89,702 rows), Medium (1) = 8–13 characters (496,801 rows), and Strong (2) = 14–220 "
        "characters (83,376 rows). Axis-aligned tree models recover those exact thresholds cleanly, whereas linear "
        "models experience tiny smoothing errors near the 7/8 and 13/14 boundaries."
    )

    add_figure(
        doc,
        "results/model_comparison.png",
        "Figure 2: Side-by-side performance comparison of all four classifiers on the 133,976-row held-out test set.",
        width_inches=5.8,
    )

    add_code_block(
        doc,
        f"Actual Classification Report — {best_name} (Test Set, N = 133,976)",
        best_metrics["classification_report_text"],
    )

    # =========================================================================
    # 20. CONFUSION MATRIX
    # =========================================================================
    add_section_heading(doc, 20, "Confusion Matrix")
    cm = best_metrics["confusion_matrix"]
    cm_rows = [
        ["Actual Weak (0)", f"{cm[0][0]:,}", f"{cm[0][1]:,}", f"{cm[0][2]:,}"],
        ["Actual Medium (1)", f"{cm[1][0]:,}", f"{cm[1][1]:,}", f"{cm[1][2]:,}"],
        ["Actual Strong (2)", f"{cm[2][0]:,}", f"{cm[2][1]:,}", f"{cm[2][2]:,}"],
    ]
    add_styled_table(doc, ["Actual \\ Predicted", "Pred Weak (0)", "Pred Medium (1)", "Pred Strong (2)"], cm_rows)

    add_figure(
        doc,
        "results/confusion_matrix.png",
        f"Figure 3: Confusion matrix heatmap for the selected {best_name} model on the held-out test set.",
        width_inches=5.0,
    )

    # =========================================================================
    # 21. FRONTEND DEVELOPMENT
    # =========================================================================
    add_section_heading(doc, 21, "Frontend Development")
    add_body(
        doc,
        "The web frontend is built with semantic HTML5 (templates/index.html), modern responsive CSS3 "
        "(static/style.css), and vanilla ES6 JavaScript (static/app.js). Key UI components include:"
    )
    add_bullets(doc, [
        "Password Input & Show/Hide Toggle: Masked input field (autocomplete='new-password') paired with an accessible Show/Hide button.",
        "Action Controls: Primary 'Analyze Password' button with loading state and 'Clear / Reset' button that clears input and hides previous results.",
        "Strength Result & Animated Progress Bar: Color-coded output badge (red for Weak, amber for Medium, emerald for Strong), animated progress fill, and class probability breakdown.",
        "Feature Analysis Grid & Suggestions: Displays length, unique characters, diversity percentage, Shannon entropy (bits), six character-property checklist pills, and tailored improvement suggestions.",
        "Responsive Design: CSS Grid and media queries adapt seamlessly between desktop and mobile screens.",
    ])

    # =========================================================================
    # 22. BACKEND DEVELOPMENT
    # =========================================================================
    add_section_heading(doc, 22, "Backend Development")
    add_body(
        doc,
        "The backend is implemented in Python using Flask (app.py). At startup, Flask loads the serialized "
        "scikit-learn pipeline (models/password_strength_pipeline.joblib) once into memory for fast inference. "
        "It exposes GET / (serves the HTML frontend), GET /health (returns model status), and POST /predict "
        "(validates JSON input, runs the trained ML pipeline, extracts readable feature metrics, and returns a "
        "structured JSON payload with Cache-Control: no-store headers)."
    )

    add_code_block(
        doc,
        "Code Snippet 3: Flask POST /predict Endpoint (app.py)",
        """
@app.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Invalid request format. Expected application/json."}), 400
    data = request.get_json(silent=True)
    if data is None or "password" not in data:
        return jsonify({"error": "Missing required 'password' field in request body."}), 400
    password = data["password"]
    if not isinstance(password, str) or len(password) == 0:
        return jsonify({"error": "Please enter a password to analyze."}), 400

    pred_id = int(model_pipeline.predict([password])[0])
    strength_label = LABEL_MAP.get(pred_id, "Unknown")
    features = extract_single_password_summary(password)
    response = make_response(jsonify({
        "strength": strength_label, "features": features, ...
    }), 200)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response
""",
    )

    # =========================================================================
    # 23. API INTEGRATION
    # =========================================================================
    add_section_heading(doc, 23, "API Integration")
    add_body(
        doc,
        "The frontend communicates with the Flask backend asynchronously via the browser Fetch API (POST /predict). "
        "No strength classification logic is hardcoded in JavaScript; the displayed classification and class "
        "probabilities come exclusively from the trained backend model. All 12 automated API integration tests "
        "(test_app.py) passed, covering health checks, empty inputs, malformed JSON, non-string fields, and six "
        "fictional password categories."
    )

    add_code_block(
        doc,
        "Code Snippet 4: Frontend-to-Backend Fetch Integration (static/app.js)",
        """
const response = await fetch("/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json", "Accept": "application/json" },
  body: JSON.stringify({ password }),
});
const payload = await response.json();
if (!response.ok) {
  showError(payload.error || "Unable to analyze password.");
  return;
}
renderResult(payload);
""",
    )

    # =========================================================================
    # 24. APPLICATION WORKFLOW
    # =========================================================================
    add_section_heading(doc, 24, "Application Workflow")
    add_bullets(doc, [
        "1. User opens http://127.0.0.1:5000/ in a desktop or mobile browser.",
        "2. User types a fictional example password (optionally toggling Show/Hide) and clicks 'Analyze Password'.",
        "3. Frontend validates non-empty input and sends an HTTP POST JSON request to /predict.",
        "4. Flask validates the payload, passes the string through the serialized FeatureUnion (19 lexical features + 120 character TF-IDF n-grams), and predicts strength via the trained Decision Tree classifier.",
        "5. Flask returns the JSON prediction, probabilities, feature summary, and suggestions with Cache-Control: no-store.",
        "6. Frontend updates the strength badge, animated progress bar, feature cards, checklist pills, and tips without reloading the page.",
        "7. User clicks 'Clear / Reset' to wipe the password field and reset the view.",
    ])

    # =========================================================================
    # 25. SCREENSHOTS
    # =========================================================================
    add_section_heading(doc, 25, "Screenshots")
    add_body(
        doc,
        "The following screenshots were captured directly from the running Flask web application during live "
        "end-to-end browser testing (0 console errors, 0 failed network requests):"
    )
    add_figure(doc, "screenshots/01_homepage.png", "Figure 4: Initial Password Strength Checker web interface.", 5.3)
    add_figure(doc, "screenshots/02_weak_result.png", "Figure 5: Live ML prediction for fictional Weak password ('cat12') with Show toggle active.", 5.3)
    add_figure(doc, "screenshots/03_medium_result.png", "Figure 6: Live ML prediction for fictional Medium password ('BlueSky24').", 5.3)
    add_figure(doc, "screenshots/04_strong_result.png", "Figure 7: Live ML prediction for fictional Strong password ('K9!mP2$vL8@qR4zT') showing 100% progress bar and all checks passing.", 5.3)

    # =========================================================================
    # 26. PROBLEMS FACED DURING DEVELOPMENT
    # =========================================================================
    add_section_heading(doc, 26, "Problems Faced During Development")
    add_bullets(doc, [
        "Problem 1 — Missing Python Runtime on Windows: Running `python` initially invoked the Microsoft Store alias stub and failed with an access error.",
        "Problem 2 — Embedded Commas Breaking CSV Parsing: 239 valid passwords in data.csv contain comma characters, causing default pandas.read_csv() to throw a ParserError or silently drop 239 records.",
        "Problem 3 — Severe Class Imbalance (5.96:1): Medium passwords account for 74.16% of the dataset, meaning raw accuracy alone could mask poor minority-class performance.",
        "Problem 4 — SVM Scalability on 535,903 Training Rows: A standard non-linear RBF kernel SVC scales quadratically O(N^2) and is computationally impractical on >500K rows.",
        "Problem 5 — Interpreting 100% Test Accuracy on Tree Models: Achieving 100.00% test accuracy raised an immediate red flag for potential data leakage.",
        "Problem 6 — Minor Accessibility Defect Found During Browser Testing: Clicking 'Clear / Reset' reset the toggle button text to 'Show' but left its aria-label as 'Hide password'.",
    ])

    # =========================================================================
    # 27. SOLUTIONS TO PROBLEMS
    # =========================================================================
    add_section_heading(doc, 27, "Solutions to Problems")
    add_bullets(doc, [
        "Solution 1: Installed Python 3.12.10 cleanly via Windows Package Manager (`winget`), created an isolated project virtual environment (`.venv`), and pinned all dependencies in requirements.txt.",
        "Solution 2: Built a rightmost-comma parser (`line.rsplit(',', 1)`) in preprocess.py that recovered all 239 comma-containing passwords and exported cleaned_data.csv with csv.QUOTE_ALL quoting.",
        "Solution 3: Applied stratified 80/20 splitting, 3-fold Stratified Cross-Validation, and Macro-F1 as the primary model-selection metric.",
        "Solution 4: Replaced kernel SVC with LinearSVC (linear O(N) scaling), completing training on 535,903 rows in 15.28 seconds while achieving 99.868% accuracy.",
        "Solution 5: Audited the pipeline for leakage (verified zero train/test password overlap and strict train-only fitting) and inspected length distributions by class, confirming that data.csv's labels follow exact length boundaries (1–7, 8–13, 14–220).",
        "Solution 6: Updated static/app.js so the Clear/Reset handler explicitly resets `toggleBtn.setAttribute('aria-label', 'Show password')`.",
    ])

    # =========================================================================
    # 28. SECURITY AND PRIVACY CONSIDERATIONS
    # =========================================================================
    add_section_heading(doc, 28, "Security and Privacy Considerations")
    add_bullets(doc, [
        "No Password Storage or Logging: app.py never prints, logs, or writes user passwords to disk or any database, and suppresses verbose Werkzeug request logging.",
        "No External Transmission: All inference runs 100% locally in Flask; no passwords are sent to third-party APIs.",
        "HTTP Cache Prevention: Every /predict response sets `Cache-Control: no-store, no-cache, must-revalidate, max-age=0`.",
        "Dataset Exclusion from GitHub: Both data.csv and cleaned_data.csv are listed in .gitignore so raw password datasets are never exposed publicly.",
        "Educational Disclaimer & Fictional Testing: Only fictional example passwords were used during testing, and the UI displays a prominent notice explaining that ML predictions are educational estimates.",
    ])

    # =========================================================================
    # 29. LIMITATIONS
    # =========================================================================
    add_section_heading(doc, 29, "Limitations")
    add_bullets(doc, [
        "Length-Dominated Dataset Labels: Because the provided dataset's ground-truth labels strictly partition by length (1–7 Weak, 8–13 Medium, 14+ Strong), the trained model classifies a 14-character repetitive string (e.g., 'aaaaaaaaaaaaaa') as Strong despite low cryptographic entropy.",
        "No Compromised-Password Dictionary Check: The model does not cross-check passwords against known data-breach lists (such as Have I Been Pwned).",
        "Statistical Estimate Only: Machine learning classification estimates similarity to training labels and cannot replace formal cryptographic strength estimators like zxcvbn.",
    ])

    # =========================================================================
    # 30. FUTURE IMPROVEMENTS
    # =========================================================================
    add_section_heading(doc, 30, "Future Improvements")
    add_bullets(doc, [
        "Relabel or augment the dataset using zxcvbn guess-number scores so the ML model learns true resistance against dictionary, l33tspeak, and keyboard-walk attacks.",
        "Integrate k-anonymity breach checking (SHA-1 prefix lookup) as an optional security signal alongside the ML prediction.",
        "Deploy the Flask application behind a production WSGI server (Waitress/Gunicorn) with HTTPS/TLS and rate limiting.",
    ])

    # =========================================================================
    # 31. CONCLUSION
    # =========================================================================
    add_section_heading(doc, 31, "Conclusion")
    add_body(
        doc,
        "This assignment successfully delivered an end-to-end Password Strength Checker combining reproducible data "
        "preprocessing, leak-free feature engineering, multi-model supervised evaluation, and a responsive Flask web "
        "application. By inspecting 669,879 records, recovering 239 comma-containing passwords, comparing four distinct "
        "classifiers, and critically investigating the dataset's underlying labeling structure, the project demonstrates "
        "both practical software engineering and honest scientific rigor."
    )

    # =========================================================================
    # 32. REFERENCES
    # =========================================================================
    add_section_heading(doc, 32, "References")
    add_bullets(doc, [
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "McKinney, W. (2010). Data Structures for Statistical Computing in Python (Pandas). Proceedings of the 9th Python in Science Conference.",
        "Pallets Projects. Flask Web Development Framework Documentation. https://flask.palletsprojects.com/",
        "NIST Special Publication 800-63B. Digital Identity Guidelines: Authentication and Lifecycle Management.",
        "Shannon, C. E. (1948). A Mathematical Theory of Communication. Bell System Technical Journal, 27(3), 379–423.",
    ])

    # =========================================================================
    # 33. GITHUB REPOSITORY LINK
    # =========================================================================
    add_section_heading(doc, 33, "GitHub Repository Link")
    p_git = doc.add_paragraph()
    p_git.paragraph_format.space_after = Pt(6)
    r_prefix = p_git.add_run("The complete source code, trained model pipeline, evaluation results, screenshots, and documentation are hosted on GitHub at: ")
    r_prefix.font.name = "Calibri"
    r_prefix.font.size = Pt(11)
    if github_url:
        add_hyperlink(p_git, github_url, github_url)
    else:
        r_pending = p_git.add_run("Pending GitHub repository creation (will be inserted after push).")
        r_pending.italic = True

    doc.save(OUTPUT_DOCX)
    print(f"Successfully generated {OUTPUT_DOCX} ({os.path.getsize(OUTPUT_DOCX):,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--github-url", type=str, default=None, help="Actual GitHub repository URL")
    args = parser.parse_args()
    build_report(github_url=args.github_url)
