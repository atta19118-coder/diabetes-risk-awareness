# Diabetes Risk Awareness: Machine Learning Classification Project

**Course:** Programming for Artificial Intelligence, Fall 2026
**University:** City University of Science & Information Technology (CUSIT)
**Course Coordinator:** Syed Muhammad Mohuddin
**Team:** [Team name] | Atta ur Rehman (ID 16220, BS AI, 5th Semester), [Member 2], [Member 3], [Member 4]
**Repository:** [GitHub link]

> **Medical disclaimer:** This project is an educational awareness tool built for a university assignment. It is **not** a medical diagnosis, must not replace a blood test or a doctor's advice, and must not be used for clinical, insurance, or other high-stakes decisions.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement and Stakeholder](#2-problem-statement-and-stakeholder)
3. [Success Criteria](#3-success-criteria)
4. [Dataset](#4-dataset)
5. [Repository Structure](#5-repository-structure)
6. [Installation and How to Run](#6-installation-and-how-to-run)
7. [Workflow and Methodology](#7-workflow-and-methodology)
8. [Experiments and Evaluation](#8-experiments-and-evaluation)
9. [Results](#9-results)
10. [Fairness Analysis](#10-fairness-analysis)
11. [Testing and Reliability](#11-testing-and-reliability)
12. [Using the Prediction Function](#12-using-the-prediction-function)
13. [Limitations](#13-limitations)
14. [Privacy, Ethics and Responsible Use](#14-privacy-ethics-and-responsible-use)
15. [Git Workflow and Team Contributions](#15-git-workflow-and-team-contributions)
16. [Milestone Mapping](#16-milestone-mapping)
17. [Troubleshooting](#17-troubleshooting)
18. [Future Work](#18-future-work)
19. [References](#19-references)

---

## 1. Project Overview

This project builds a supervised machine learning workflow in Python that estimates whether a person's lifestyle and health survey answers match a **higher-risk pattern for prediabetes or diabetes**. The goal is early awareness: encouraging at-risk people to get a proper blood sugar test sooner.

The workflow covers the full cycle: dataset audit, cleaning, exploratory data analysis, baseline and improved models, threshold tuning, fairness checks, input validation, and a reusable prediction function.

**Main technologies:** Python, pandas, NumPy, Matplotlib, scikit-learn, joblib, ucimlrepo, Git/GitHub, Google Colab.

## 2. Problem Statement and Stakeholder

**Problem.** Diabetes is a widespread chronic condition, and many people are unaware they are at risk until complications appear. Early lifestyle change and early testing can reduce harm. *(Add 5+ credible sources here, for example WHO and IDF reports, and verify any prevalence figures for Pakistan before quoting them.)*

**Stakeholder.** A community health awareness programme or primary-care clinic that wants a simple way to prioritise awareness messages and checkup reminders.

**Intended use.** Flag people whose answers resemble a higher-risk pattern so they can be encouraged to get tested.

**Not intended for.** Diagnosis, treatment decisions, insurance or employment decisions, or any use without clinical validation.

**ML task.** Binary classification.
- **Target:** `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes)
- **Inputs:** 21 demographic, lifestyle and health-indicator features

## 3. Success Criteria

| # | Criterion | Reason |
|---|---|---|
| 1 | Recall on the test set of at least **0.75** | Missing an at-risk person (false negative) is worse than an unnecessary checkup (false positive). |
| 2 | F1-score on the test set of at least **0.40** | Keeps the balance between catching at-risk people and avoiding too many false alarms. |

The thresholds are configurable (`TARGET_RECALL`, `TARGET_F1`) in the notebook. The notebook reports honestly whether each criterion was **MET** or **NOT MET**.

## 4. Dataset

| Property | Value |
|---|---|
| Name | CDC Diabetes Health Indicators |
| Provider | Centers for Disease Control and Prevention (CDC), from the BRFSS health survey |
| Hosted at | UCI Machine Learning Repository, dataset id 891 |
| Page | https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators |
| Size | About 253,680 rows and 21 features plus the target |
| Missing values | None reported by UCI (verified again in the notebook audit) |
| Licence / access terms | [Copy from the UCI dataset page] |
| Survey year | [Confirm from the UCI page] |
| Date accessed | [DD/MM/2026] |

**Citation:** *CDC Diabetes Health Indicators [Dataset]. (2017). UCI Machine Learning Repository. https://doi.org/10.24432/C53919.* UCI asks users to follow the acknowledgement policy of the original dataset website.

### Data dictionary

| Column | Type | Range | Description |
|---|---|---|---|
| `Diabetes_binary` | Target | 0-1 | 0 = no diabetes, 1 = prediabetes or diabetes |
| `HighBP` | Binary | 0-1 | High blood pressure |
| `HighChol` | Binary | 0-1 | High cholesterol |
| `CholCheck` | Binary | 0-1 | Cholesterol check in last 5 years |
| `BMI` | Numeric | 12-98 | Body Mass Index |
| `Smoker` | Binary | 0-1 | Smoked at least 100 cigarettes in lifetime |
| `Stroke` | Binary | 0-1 | Ever told you had a stroke |
| `HeartDiseaseorAttack` | Binary | 0-1 | Coronary heart disease or heart attack |
| `PhysActivity` | Binary | 0-1 | Physical activity in past 30 days (not job) |
| `Fruits` | Binary | 0-1 | Eats fruit 1+ times per day |
| `Veggies` | Binary | 0-1 | Eats vegetables 1+ times per day |
| `HvyAlcoholConsump` | Binary | 0-1 | Heavy alcohol consumption |
| `AnyHealthcare` | Binary | 0-1 | Has any health coverage |
| `NoDocbcCost` | Binary | 0-1 | Could not see a doctor because of cost (past 12 months) |
| `GenHlth` | Ordinal | 1-5 | General health, 1 = excellent to 5 = poor |
| `MentHlth` | Numeric | 0-30 | Days of poor mental health in past 30 days |
| `PhysHlth` | Numeric | 0-30 | Days of poor physical health in past 30 days |
| `DiffWalk` | Binary | 0-1 | Serious difficulty walking or climbing stairs |
| `Sex` | Binary | 0-1 | 0 = female, 1 = male |
| `Age` | Ordinal | 1-13 | Age bucket, 1 = 18-24 up to 13 = 80+ |
| `Education` | Ordinal | 1-6 | Education level |
| `Income` | Ordinal | 1-8 | Income scale, 1 = lowest to 8 = highest |

The notebook also exports this table as `data_dictionary.csv`, including the observed minimum and maximum of each column.

### Data quality and privacy

- **Privacy:** The dataset contains survey rows with no names, phone numbers or medical records. No private data is uploaded to this repository.
- **Imbalance:** Most people are in class 0, so accuracy alone is misleading. The notebook reports the exact class shares and uses class weights and threshold tuning.
- **Bias risks:** Data covers the US population only, answers are self-reported, and the dataset includes sensitive attributes (sex, income, education). See [Fairness Analysis](#10-fairness-analysis).
- **Dataset comparison (Milestone 2):** Document at least one alternative dataset (for example the Pima Indians Diabetes dataset) and explain why CDC BRFSS was chosen: larger size, lifestyle features suited to awareness, and a realistic class imbalance.

## 5. Repository Structure

```
.
├── README.md                               # This documentation
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Keeps raw data and temp files out of Git
├── GIT_GUIDE.md                            # How to upload and collaborate on GitHub
├── Diabetes_Risk_Awareness_Project.ipynb   # Main notebook (full workflow, run top to bottom)
├── figures/                                # Charts produced by the notebook
│   ├── 01_class_distribution.png
│   ├── 02_bmi_distribution.png
│   ├── 03_rate_by_age.png
│   ├── 04_rate_by_risk_factor.png
│   ├── 05_health_income.png
│   ├── 06_correlation.png
│   ├── 07_confusion_matrix_test.png
│   └── 08_feature_importance.png
├── results/                                # Saved outputs from the reference run
│   ├── experiment_results.csv              # Validation metrics of all experiments
│   ├── data_dictionary.csv                 # Columns, allowed ranges, observed ranges
│   └── diabetes_risk_model.joblib          # Saved model + threshold + feature list
└── report/
    └── Diabetes_Risk_Awareness_Technical_Report.docx
```

When the notebook runs, it writes its outputs (`figures/`, `experiment_results.csv`, `data_dictionary.csv`, `cleaned_data.csv`, `diabetes_risk_model.joblib`) into the working folder. The copies in `figures/` and `results/` come from the reference run described in Section 9. The raw dataset and `cleaned_data.csv` are not committed (see `.gitignore`); the notebook downloads the data itself.

## 6. Installation and How to Run

### Option A: Google Colab (recommended)

1. Open https://colab.research.google.com and choose **File > Upload notebook**.
2. Upload `Diabetes_Risk_Awareness_Project.ipynb`.
3. Click **Runtime > Run all**.

### Option B: Local machine

```bash
git clone [repository-url]
cd [repository-folder]
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Diabetes_Risk_Awareness_Project.ipynb
```

### How the dataset is loaded

`load_dataset()` tries three methods in order and uses the first that works:

1. **Local CSV** named `diabetes_binary_health_indicators_BRFSS2015.csv` in the working folder.
2. **`ucimlrepo` package**, which downloads UCI dataset id 891 directly into pandas.
3. **Direct zip download** from `https://archive.ics.uci.edu/static/public/891/cdc+diabetes+health+indicators.zip`.

If all three fail, download the CSV manually from the UCI page and upload it to the working folder (in Colab, use the Files panel on the left).

### Reproducibility

All random operations use `RANDOM_STATE = 42`. Running the notebook from top to bottom reproduces the same splits and models, assuming the same library versions.

## 7. Workflow and Methodology

| Step | What happens | Why |
|---|---|---|
| 1. Load and validate | Loads data and checks that all expected columns exist. | Fails early with a clear message if the data is wrong. |
| 2. Audit | Reports rows, missing values, duplicates and class balance; builds the data dictionary. | Documents data quality for the report. |
| 3. Clean | Drops missing values, **exact duplicate rows** and out-of-range values; casts to integers. | Duplicates could appear in both train and test and inflate scores. |
| 4. EDA | Six Matplotlib charts with interpretation. | Understand which factors relate to diabetes. |
| 5. Split | Stratified **60% train / 20% validation / 20% test**. | Validation is used to compare models and tune the threshold; test is used once at the end. |
| 6. Preprocess | `StandardScaler` on numeric columns (`BMI`, `GenHlth`, `MentHlth`, `PhysHlth`, `Age`, `Education`, `Income`); binary columns unchanged. Scaling is inside the pipeline. | Needed for Logistic Regression; fitted on training data only to **avoid data leakage**. |
| 7. Experiments | Four documented experiments (see below). | Compare baseline and improved approaches. |
| 8. Select model | Picks the model with the best F1 among those meeting the recall target on validation data. | Matches the stakeholder priority (catching at-risk people). |
| 9. Final test | Evaluates the selected model once on the untouched test set. | Gives an honest estimate of unseen-data performance. |
| 10. Fairness and importance | Group-wise recall and permutation importance. | Checks for unequal performance and explains the model. |
| 11. Save and demo | Saves the model; provides a validated `predict_risk()` function and edge-case tests. | Reusable and reliable. |

### EDA charts

| # | Chart | Question it answers |
|---|---|---|
| 1 | Class distribution | How imbalanced is the target? |
| 2 | BMI by diabetes status | Does BMI separate the two groups? |
| 3 | Diabetes rate by age group | How does risk change with age? |
| 4 | Diabetes rate by risk factor | How much do high blood pressure, cholesterol, difficulty walking, heart disease, smoking and physical activity matter? |
| 5 | General health and income | How do self-rated health and income relate to diabetes? |
| 6 | Correlation with target | Which features are most associated with the target? |

## 8. Experiments and Evaluation

| # | Experiment | Purpose |
|---|---|---|
| Exp1 | Logistic Regression (baseline) | Simple, interpretable reference |
| Exp2 | Logistic Regression with `class_weight="balanced"` | Measures the effect of handling class imbalance |
| Exp3 | Gradient Boosting (`HistGradientBoostingClassifier`) with balanced weights | Tests a non-linear improved model |
| Exp4 | Exp3 with a tuned decision threshold | Raises recall toward the success criterion; threshold chosen on validation data only |

**Threshold tuning.** On the validation set, the threshold with the best precision that still achieves recall of at least 0.75 is chosen. If that recall cannot be reached, the threshold with the best F1 is used.

**Metrics reported:** confusion matrix, accuracy, precision, recall, F1-score and ROC-AUC.

**Which metric matters most?** **Recall.** For an awareness and screening scenario, missing a person who is actually at risk is more harmful than sending someone for an unnecessary checkup. Accuracy is misleading because most people are in class 0. Precision is still tracked because very low precision means many false alarms and wasted effort.

## 9. Results

The numbers below come from the reference run of the notebook (`RANDOM_STATE = 42`) on the cleaned data: 229,474 rows after removing 24,206 exact duplicates, split 60/20/20 into 137,684 train, 45,895 validation and 45,895 test rows. **If you re-run the notebook and your numbers differ slightly, update this section with your own numbers.**

### Validation results (model comparison)

| Experiment | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Exp1 LogReg baseline | 0.500 | 0.852 | 0.556 | 0.151 | 0.237 | 0.809 |
| Exp2 LogReg balanced | 0.500 | 0.719 | 0.321 | 0.754 | 0.450 | 0.809 |
| Exp3 GradBoost balanced | 0.500 | 0.709 | 0.317 | 0.779 | 0.450 | 0.816 |
| Exp4 GradBoost + tuned threshold | 0.529 | 0.727 | 0.328 | 0.750 | 0.457 | 0.816 |

These values are saved in `results/experiment_results.csv`.

### Final test results (selected model: Exp4 GradBoost + tuned threshold)

| Metric | Value | Success criterion |
|---|---|---|
| Recall | 0.761 | at least 0.75: **MET** |
| F1-score | 0.458 | at least 0.40: **MET** |
| Precision | 0.327 | n/a |
| Accuracy | 0.724 | n/a |
| ROC-AUC | 0.818 | n/a |

Confusion matrix on the test set (45,895 people): 27,905 true negatives, 10,971 false positives, 1,677 false negatives and 5,342 true positives.

### Interpretation

- **Accuracy is misleading here.** The baseline reached 85.2% accuracy but found only 15.1% of at-risk people. Class weights raised recall to about 0.75 at the cost of accuracy.
- **Many false alarms.** Precision is about 0.33, so roughly one in three flagged people is truly at risk. This is acceptable for an awareness message, not for a diagnosis.
- **Top features** (permutation importance): general health, BMI, age, high blood pressure, high cholesterol.
- **Fairness gaps exist.** Recall is 0.82 for ages 65+ but only 0.41 for ages 18-44, and 0.86 for the lowest income group versus 0.65 for the highest. Sex shows no concerning gap (0.754 female, 0.769 male).

## 10. Fairness Analysis

The notebook reports recall, precision and the share of people flagged for these groups on the test set:

- **Sex:** female and male
- **Age band:** 18-44, 45-64, 65+
- **Income band:** low, middle, high

**Reference-run findings:** recall by sex 0.754 (female) and 0.769 (male); by age band 0.409 (18-44), 0.738 (45-64), 0.823 (65+); by income band 0.862 (low), 0.788 (middle), 0.652 (high).

**What to look for:** large recall gaps between groups mean the model catches at-risk people less reliably in some groups. Note that age naturally changes both the true rate and the flag rate, so interpret age-band differences carefully.

**Actions before any real deployment:** review gaps with a clinician, collect more representative local data, and consider group-specific evaluation.

## 11. Testing and Reliability

`predict_risk()` validates input before predicting. The notebook runs the following edge-case tests automatically and shows a PASS/FAIL table.

| Test case | Expected behaviour |
|---|---|
| Valid input | Accepted, returns a score |
| Empty dictionary | Rejected with a clear message |
| Input is not a dictionary | Rejected |
| Missing field (for example BMI) | Rejected, names the missing field |
| BMI out of range (500) | Rejected with allowed range |
| Text in a numeric field (`Age = "abc"`) | Rejected |
| Binary field with value 2 | Rejected |
| NaN value | Rejected |
| Unknown extra field | Rejected |

Also record, in your report, the **errors the team found during development and how they were fixed** (for example, "string age crashed the conversion, so we added a try/except with a clear message").

## 12. Using the Prediction Function

After running the notebook, `predict_risk()` is available. The saved model can also be reloaded later:

```python
import joblib
bundle = joblib.load("diabetes_risk_model.joblib")
# bundle keys: "model", "threshold", "features", "model_name"
```

Example input (all 21 fields are required):

```python
person = {
    "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 32, "Smoker": 0, "Stroke": 0,
    "HeartDiseaseorAttack": 0, "PhysActivity": 0, "Fruits": 0, "Veggies": 1,
    "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 4,
    "MentHlth": 5, "PhysHlth": 10, "DiffWalk": 1, "Sex": 0, "Age": 9,
    "Education": 4, "Income": 3,
}
predict_risk(person)
```

The output is a dictionary:

| Key | Meaning |
|---|---|
| `risk_score` | Model score between 0 and 1. It is **not** a calibrated probability, because class weights and threshold tuning change its scale. |
| `flagged_higher_risk` | `True` if the score is at or above the tuned threshold |
| `advice` | Plain-language suggestion |
| `disclaimer` | Reminder that this is not a diagnosis |

## 13. Limitations

- **Not a diagnosis.** The model uses survey answers, not blood tests.
- **US data.** The dataset comes from a US survey. It has not been validated on people in Pakistan, whose lifestyle, body composition and healthcare context may differ.
- **Self-reported answers.** Survey responses can be inaccurate.
- **Class imbalance and false alarms.** Reaching high recall usually lowers precision, so many flagged people will not have diabetes.
- **Binary target.** Prediabetes and diabetes are combined into one class.
- **Sensitive attributes.** Sex, income and education are in the data and may create unfair differences.
- **Single-split evaluation.** Results come from one fixed split; cross-validation would give a more stable estimate.
- **No deployment readiness.** Per the assignment rules, this classroom model must not be claimed as ready for real-world use.

## 14. Privacy, Ethics and Responsible Use

- Only a public, non-identifiable dataset is used. Never upload names, phone numbers, medical records or credentials.
- Do not fabricate data or results. All numbers and charts must come from the team's own runs.
- Disclose any AI-tool assistance as required by the course instructions.
- Do not use this model for high-stakes decisions.
- Cite the dataset source, licence and access date in the report.

## 15. Git Workflow and Team Contributions

**Requirements from the assignment:** a shared repository, at least **12 meaningful commits** across the team with identifiable commits from every member, branches or issue/task tracking, and a pull/merge workflow where possible. Do not create the history at the last minute.

**Suggested workflow**

1. `main` holds stable, working code.
2. Each member works on a feature branch, for example `feature/eda-charts`, `feature/baseline-model`, `feature/testing`.
3. Open a pull request, ask a teammate to review, then merge.
4. Use clear commit messages, for example `Add stratified train/validation/test split` or `Fix crash when Age is text`.
5. Track tasks as GitHub Issues linked to milestones.

### Team roles

| Role | Primary responsibilities | Member |
|---|---|---|
| Project Lead & Domain Analyst | Problem research, proposal, objectives, meeting log, final integration | [Name] |
| Data Engineer / Analyst | Dataset search, data dictionary, audit, cleaning, EDA | [Name] |
| ML Developer | Baseline and improved models, experiments, metrics, interpretation | [Name] |
| Git / QA / Documentation Lead | Repository organisation, testing, README, report and slides | [Name] |

For a three-member team, combine the Git/QA role with another role.

### Contribution matrix

| Member | Tasks completed | Files / commits | Evidence |
|---|---|---|---|
| [Name 1] | | | |
| [Name 2] | | | |
| [Name 3] | | | |
| [Name 4] | | | |

## 16. Milestone Mapping

| Milestone | Weeks | Where it appears in this project |
|---|---|---|
| 1. Problem discovery and proposal | 1-2 | Sections 2 and 3 of this document; proposal file |
| 2. Dataset search and audit | 3-4 | Section 4; notebook Section 2; `data_dictionary.csv` |
| 3. Python foundation and repository | 5-6 | Section 15; `GIT_GUIDE.md` |
| 4. Cleaning and EDA | 7-8 | Notebook Sections 3 and 4; `figures/` |
| 5. Baseline ML model | 9-10 | Notebook Sections 5 and 6 (Exp1) |
| 6. Model improvement and comparison | 11-12 | Notebook Section 6 (Exp2 to Exp4) |
| 7. Integration, testing, documentation | 13-14 | Notebook Sections 10 and 11; this README; `report/` |
| 8. Final report, presentation, defence | 15-18 | Report, slides, live demo and viva |

## 17. Troubleshooting

| Problem | Solution |
|---|---|
| Dataset download fails | Download the CSV manually from the UCI page and upload it as `diabetes_binary_health_indicators_BRFSS2015.csv`. |
| `ModuleNotFoundError: ucimlrepo` | Run `pip install ucimlrepo` and restart the runtime. |
| `class_weight` error with `HistGradientBoostingClassifier` | Upgrade scikit-learn (`pip install -U scikit-learn`); version 1.2 or newer is required. |
| `display` is not defined (outside Jupyter/Colab) | Run in Jupyter or Colab, or replace `display(...)` with `print(...)`. |
| Run takes long | Use Colab with a normal CPU runtime; the whole notebook is designed to finish in a few minutes. |
| Different numbers each run | Check that `RANDOM_STATE` has not been changed and that library versions match. |

## 18. Future Work

- Add cross-validation and hyperparameter search for a more stable evaluation.
- Calibrate the predicted probabilities.
- Validate on local data from Pakistan and with clinician input.
- Compare more models (Random Forest, XGBoost) and add SHAP explanations.
- Build a simple web form (for example with Streamlit) around `predict_risk()` for the live demo.

## 19. References

1. World Health Organization. *Diabetes* [fact sheet]. 14 November 2024. https://www.who.int/news-room/fact-sheets/detail/diabetes
2. International Diabetes Federation. *IDF Diabetes Atlas: Pakistan diabetes country report 2000-2050.* https://diabetesatlas.org/data-by-location/country/pakistan
3. Basit A, Fawwad A, Qureshi H, Shera AS, et al. Prevalence of diabetes, pre-diabetes and associated risk factors: second National Diabetes Survey of Pakistan (NDSP), 2016-2017. *BMJ Open.* 2018;8(8):e020961. doi:10.1136/bmjopen-2017-020961
4. *CDC Diabetes Health Indicators* [Dataset]. (2017). UCI Machine Learning Repository. https://doi.org/10.24432/C53919
5. *A Copula Based Supervised Filter for Feature Selection in Diabetes Risk Prediction Using Machine Learning.* arXiv:2505.22554 (2025). https://arxiv.org/abs/2505.22554
6. Pedregosa F, et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research.* 2011;12:2825-2830.
