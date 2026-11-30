# Mission Graduation – No Student Left Behind

*Using machine learning to find students at risk of dropping out*

## 1. Project Overview

About **1 in 3 students** at the Polytechnic Institute of Portalegre (IPP), Portugal, leaves before graduating (32% in our data). Every dropout means a lost opportunity for the student and lost resources for the university.

**Business problem:** the university wants fewer students to drop out. To do this, it needs to know **which students are at risk early enough** to offer them support, and **which factors are linked to dropout**.

**Objectives:**
- Build a model that predicts whether a student will **drop out or graduate**.
- Identify the factors most associated with dropout.
- Give the student support office a **ranked list of currently enrolled students** by dropout risk, so advisors can contact the highest-risk students first.

**How machine learning helps:** advisors cannot follow every student closely. A model trained on past students can flag current students whose profile looks like past dropouts, so limited support resources go where they are most needed.

**Type of problem:** binary **classification** (Dropout vs Graduate).

**Final Presentation:** [Mission Graduation – Gamma](https://gamma.app/docs/Mission-Graduation-No-Student-Left-Behind-cozn5hbx3u9bx6s)

**Tableau Dashboard:** [Mission Graduation – Tableau Public](https://public.tableau.com/authoring/MissionGraduation/12-MissionGraduation#1)

## 2. Research Questions

1. Can we predict whether a student will drop out or graduate, using information available about them during their first year?
2. Which student characteristics (academic, financial, demographic, admission) are most strongly associated with dropout?
3. Which currently enrolled students are most at risk, and how could the university use this to prioritise support?
4. Which model gives the best balance between **finding dropouts** and **avoiding false alarms**?

**Target variable:** `target`, restricted to **Dropout** and **Graduate**.
The original dataset also has the class **Enrolled** (students still studying). These students have no final outcome yet, so they were **excluded from training and testing** and used only for prediction. This makes the target a clear, final outcome that matches the business question: *will this student leave without graduating?*

**What counts as a useful model:** one that finds most future dropouts (**high recall for Dropout**) while keeping false alarms reasonable (**F1 for Dropout**). Missing an at-risk student is more costly than an extra conversation with an advisor.

## 3. Dataset Description

**Source:** [UCI Machine Learning Repository – Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) (Realinho et al., 2021), CC BY 4.0. Data from the Polytechnic Institute of Portalegre, Portugal.

**Size and structure:** one table, **4,424 students × 37 columns** (36 features + target), semicolon-separated (`data/raw/data.csv`).

| Outcome | Students |
|---|---|
| Graduate | 2,209 (50%) |
| Dropout | 1,421 (32%) |
| Enrolled | 794 (18%) |

**Main variable groups:**
- **Demographic:** age at enrollment, gender, marital status, nationality, international, displaced
- **Socio-economic:** parents' qualifications and occupations, scholarship holder, debtor, tuition fees up to date
- **Admission:** application mode, application order, course, previous qualification and grade, admission grade
- **Academic performance:** curricular units credited, enrolled, evaluated, approved, grade and without evaluations, for the 1st and 2nd semester
- **Macro-economic:** unemployment rate, inflation rate, GDP (one value per enrolment year)

**Limitations:**
- Data from **one institution**, so results may not transfer to other universities.
- Many categorical variables are stored as **number codes**, which need decoding and grouping.
- Semester results are only known after each semester, which limits how early a prediction can be made.

### Main Data Quality Issues

- **No missing values and no duplicated rows** in the raw data.
- **Codes stored as integers:** categories such as course, occupation and qualification are numbers whose values have no numeric meaning (e.g. course 9500 is not "more" than course 33).
- **High cardinality:** parents' occupation (32 and 46 codes), parents' qualification (29 and 34 codes) and application mode (18 codes), many with very few students.
- **Hidden missing values:** code 34 ("Unknown") in parents' qualification, and codes 90/99 ("Other"/"blank") in occupation.
- **180 students with 0 enrolled units in both semesters**, including 75 who graduated. These zeros look like missing data rather than real values.
- **Class imbalance:** about 61% graduates vs 39% dropouts after removing enrolled students (moderate).
- **Column names** with spaces, apostrophes, brackets, a tab and a typo ("Nacionality").

### Data Cleaning and Preparation

- **Column names:** converted to lowercase snake_case; "nacionality" renamed to "nationality".
- **Grouping high-cardinality categories:**
  - Parents' occupations → about 12 main occupation groups (nominal).
  - Application mode, marital status, course and nationality → readable, grouped labels (nominal).
- **Ordinal encoding:** previous and parents' qualifications mapped to ordered education levels; application order reversed so a higher value means a stronger preference.
- **Unknown values:** parents' qualification code 34 left as missing and filled **after the split** (median + "unknown" indicator).
- **Binary features** kept as 0/1.
- **Feature selection:**
  - Categorical features: **chi-square test** and Cramér's V against the target.
  - Numerical features: **standardised mean differences** between dropouts and graduates.
  - **Correlation check** to remove features repeating the same information (e.g. 1st vs 2nd semester approved units, r ≈ 0.9).
- **Class imbalance:** handled with a **stratified split** and by using **recall and F1 for Dropout** instead of accuracy.

**Preventing data leakage:**
- Fixed, row-by-row mappings (groupings, levels) were applied before the split, because they learn nothing from the data.
- Everything that learns from data (imputation, scaling, one-hot encoding) was placed in a **scikit-learn `Pipeline` with `ColumnTransformer`** and fitted on the **training data only**.
- Feature selection tests (chi-square, mean differences, correlation) were run on the **training data only**.
- Hyperparameters were chosen with **cross-validation on the training data**; the test set was used **once**, for the final evaluation.

## 4. Methodology

- **Exploratory Data Analysis:** distributions and value counts for every column; dropout rates per group for categorical and binary features (e.g. debtors, tuition fees, gender, scholarship); group averages and boxplots for numerical features; correlation heatmaps.

- **Data splitting:** enrolled students removed; **80/20 train/test split**, **stratified** on the target so both sets keep the same dropout share; `random_state=42` for reproducibility; the same split used for all models.

- **Selected features (12):** `application_mode_group`, `course_name`, `prev_qual_level`, `debtor`, `tuition_fees_up_to_date`, `gender`, `scholarship_holder`, `curricular_units_2nd_sem_enrolled`, `curricular_units_2nd_sem_approved`, `curricular_units_2nd_sem_grade`, `age_at_enrollment`, `admission_grade`.

- **Preprocessing:** one shared `ColumnTransformer` for all models (`notebooks/selected_features_pipeline.ipynb`):
  - Ordinal → `SimpleImputer(median, add_indicator=True)` + `MinMaxScaler`
  - Nominal → `OneHotEncoder(handle_unknown="ignore")`
  - Numerical → `MinMaxScaler`
  - Binary → passthrough

  Scaling matters for distance-based (KNN) and linear (Logistic Regression) models; tree models do not need it but are not harmed by it.

- **Model selection:** KNN (baseline), Logistic Regression, Decision Tree, Random Forest and Gradient Boosting (AdaBoost was also tried during tuning). These cover distance-based, linear, single-tree and ensemble (bagging and boosting) approaches.

- **Model comparison:** all models used the same features, split, preprocessing and metrics.

- **Evaluation metrics:** **Dropout** is the positive class.
  - **Recall (Dropout):** how many real dropouts the model finds. Missing one is the costly error.
  - **F1 (Dropout):** balances recall with precision, so the model does not flag everyone.
  - Accuracy is reported but not used for selection.

- **Model validation:** hyperparameters tuned with **`GridSearchCV`, 4-fold cross-validation** on the training set, scored with F1 for Dropout; **train vs test** results compared to check for overfitting.

- **Class imbalance:** moderate (61/39). Addressed through stratification and recall/F1-based evaluation.

- **Final model selection and interpretation:** the model with the best Dropout F1 was selected. The most relevant features were 2nd-semester approved units, enrolled units and grades, tuition fees up to date, and the application mode "international student". These show associations with dropout, not causes.

## 5. Key Findings

**Exploratory findings:**
- Students **not up to date with tuition fees** drop out far more often; tuition fees had the strongest link with dropout (Cramér's V ≈ 0.45).
- **Course** and **application mode** are strongly associated with dropout.
- **Scholarship holders** drop out less, **debtors** more.
- **Men** dropped out more often than women (45% vs 25% in the full data).
- **Academic results** separate the groups most clearly: dropouts pass far fewer units and have much lower grades (e.g. 2nd-semester grade 6.0 vs 12.7).
- Dropouts are on average **about 4.5 years older** at enrollment.
- Macro-economic variables (GDP, inflation, unemployment) show almost no difference.

**Model comparison (test set):**

| Model | Dropout F1 | Dropout Recall | Accuracy |
|---|---|---|---|
| **Logistic Regression** (tuned) | **0.901** | **0.863** | **0.909** |
| Gradient Boosting (tuned) | 0.869 | 0.820 | 0.904 |
| Decision Tree (tuned) | 0.840 | 0.854 | 0.873 |
| Random Forest | 0.806 | 0.806 | 0.902 |
| KNN (baseline) | 0.747 | 0.669 | 0.822 |

- **Best model:** Logistic Regression with GridSearchCV. It finds about **86% of dropouts** with the best F1.
- **Overfitting:** train and test scores were close for the boosting models (e.g. Gradient Boosting: 0.91 train vs 0.90 test accuracy). Tuning Gradient Boosting changed its test results by only 1–2 students, meaning the starting settings were already close to the best.
- **Feature selection helped:** KNN improved from about 0.57 to 0.67 Dropout recall after feature selection.
- **Predictions for enrolled students:** the final model flags **383 of 794 enrolled students (48%)** as at risk of dropping out.

Figures are saved in `figures/`.

## 6. Conclusions

- **Predictive performance:** the final Logistic Regression model finds about 86% of dropouts with an F1 of 0.90 on unseen test students, a large improvement on the KNN baseline (F1 0.75).
- **Most relevant factors:** 2nd-semester approved units, enrolled units and grades; tuition fees up to date; and the application mode "international student".
- **Business usefulness:** the model can produce a **ranked risk list** of enrolled students. Advisors can start with the highest-risk students instead of trying to reach everyone.
- **Recommendations for the university:**
  1. Contact the highest-risk students first.
  2. Act early when tuition fees are not paid (payment plans, financial advice).
  3. Monitor passed courses and grades each semester, and offer tutoring when they drop.
  4. Check in when a student takes fewer courses.
  5. Support international students from day one.
- **Limitations:**
  - The model still misses about **1 in 7** dropouts, and some flagged students would have stayed anyway.
  - The features show **patterns, not causes** (e.g. unpaid fees may be a result of leaving).
  - Data from **one institution**.
  - Using **2nd-semester data** limits how early the university can intervene.
  - Supporting all 383 flagged students assumes enough resources.
  - Sensitive features (e.g. gender) require careful and fair use.

## 7. Next Steps

- **Earlier prediction:** build a version using only enrollment and 1st-semester data, so students can be supported sooner.
- **More features:** add the change in grades between semesters, to catch students whose performance drops.
- **Decision threshold:** lower the probability threshold to catch more dropouts, if the university can handle more alerts.
- **Pilot:** test the tool with advisors for one semester and measure whether supported students drop out less.
- **Monitoring:** retrain every year with new student data and check that performance stays stable.
- **Fairness:** check that the model performs similarly across gender, nationality and age groups.

## 8. Repository Structure

```text
├── data/
│   ├── raw/           # Original dataset (data.csv)
│   └── clean/         # Processed datasets (clean_data.csv, final_df_clean.csv,
│                      #   selected_features.csv, enrolled_selected_features.csv)
├── notebooks/         # Jupyter notebooks (purpose_username.ipynb)
├── figures/           # Charts and visualizations
├── slides/            # Final presentation link
├── models/            # Trained models and pipelines
├── config.yaml        # Project file paths
├── pyproject.toml     # Python dependencies
└── uv.lock            # Locked dependency versions
```

Each directory contains its own README with additional information about file organization and naming conventions.

### Trained Models and Pipelines

Every model is saved as a **complete pipeline**: the shared preprocessing step plus the model. The pipelines can be used directly on raw feature columns, without retraining.

| File | Model | Test Dropout F1 | Test Dropout Recall | Test Accuracy |
|---|---|---|---|---|
| `models/logistic_regression_pipeline.joblib` | **Logistic Regression (tuned) – recommended** | **0.901** | **0.863** | **0.909** |
| `models/gradient_boosting_pipeline.joblib` | Gradient Boosting (tuned) | 0.869 | 0.820 | 0.904 |
| `models/decision_tree_pipeline.joblib` | Decision Tree (tuned) | 0.840 | 0.854 | 0.873 |
| `models/random_forest_pipeline.joblib` | Random Forest | 0.806 | 0.806 | 0.902 |
| `models/knn_pipeline.joblib` | KNN (baseline) | 0.747 | 0.669 | 0.822 |

**Shared preprocessing (`ColumnTransformer`), used by all models:**

| Group | Columns | Steps |
|---|---|---|
| Ordinal | `prev_qual_level` | `SimpleImputer(strategy="median", add_indicator=True)` → `MinMaxScaler` |
| Nominal | `application_mode_group`, `course_name` | `OneHotEncoder(handle_unknown="ignore")` |
| Numerical | `admission_grade`, `age_at_enrollment`, `curricular_units_2nd_sem_enrolled`, `curricular_units_2nd_sem_approved`, `curricular_units_2nd_sem_grade` | `MinMaxScaler` |
| Binary | `debtor`, `tuition_fees_up_to_date`, `gender`, `scholarship_holder` | passthrough (already 0/1) |

- **Input:** a pandas DataFrame with these **12 feature columns**, in the same format as `data/clean/enrolled_selected_features.csv` (text labels for the nominal columns, numbers for the rest).
- **Output:** `"Dropout"` or `"Graduate"` with `predict`, and a dropout probability with `predict_proba`.
- **Training data:** `data/clean/selected_features.csv` (3,630 Graduate and Dropout students), 80/20 stratified split, `random_state=42`.

**How to use a model:**

```python
import joblib
import pandas as pd

model = joblib.load("models/logistic_regression_pipeline.joblib")
students = pd.read_csv("data/clean/enrolled_selected_features.csv")

students["predicted_status"] = model.predict(students)
dropout_col = list(model.classes_).index("Dropout")
students["dropout_risk"] = model.predict_proba(students)[:, dropout_col]

students.sort_values("dropout_risk", ascending=False).head(10)
```

Only load `.joblib` files from trusted sources.

## 9. Team Members

| Name | Role | Main Contributions |
|---|---|---|
| Bindu Valmiki | Project Manager | Project coordination; feature engineering of parents' qualifications and occupations; chi-square, mean-difference and correlation feature selection; **Gradient Boosting** model with GridSearchCV; predictions for enrolled students |
| Charles Payne | Data Analyst | EDA; feature engineering of application mode, course, marital status, nationality and application order; KNN baseline; **Random Forest** model |
| Telma Guerreiro | Data Analyst | Data cleaning; EDA; analysis of academic and age features; **Logistic Regression** model with GridSearchCV (recommended final model) |
| Cem Kocyigit | Data Analyst | EDA; **Decision Tree** model with GridSearchCV |
