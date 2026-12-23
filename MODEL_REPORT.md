# Model report — Exam Score Estimator

**Purpose:** Demonstrate supervised regression using study hours, attendance and practice test scores to estimate final exam scores.

**Data:** 100 synthetic records generated using the exact default Task 3 code (seed 42). Two attendance values are missing. An 80:20 split uses random state 42; median imputation is fitted only on training data. No real student records were used.

**Model and results:** Linear regression pipeline. On the 20 held-out synthetic records, MAE = 4.95 score points and R² = 0.732. These are demonstration metrics, not evidence of real-world performance.

**Weaknesses:** The linear relationship is simplified; omitted factors include exam difficulty, health and teaching quality. Predictions may fall outside 0–100. The small synthetic dataset cannot establish generalization or causality.

**Fairness:** Attendance and study time can reflect disability, caring responsibilities or unequal access to resources. No subgroup fairness assessment was possible with synthetic data. Representative data and subgroup error analysis are required before real use.

**Limits:** Do not use for grades, admissions, scholarships or disciplinary decisions. Use only as a learning demonstration.
