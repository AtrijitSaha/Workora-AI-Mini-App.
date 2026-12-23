# Exam Score Estimator — Workora Task 8

A Streamlit demonstration using the linear regression pipeline reproduced from Task 3's default synthetic-data code. If you used a different dataset or selected another best model, adapt the app and report before submission.

## Run locally
```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```
The training script saves model.joblib and metrics.json. The included model was generated using the pinned dependencies. Only load trusted joblib files.

## Files
- app.py: interactive app and limitations
- train.py: reproducible training and model export
- model.joblib: trained pipeline
- metrics.json: held-out evaluation
- MODEL_REPORT.md: model report
- requirements.txt: dependencies

## Usage
Enter study hours, attendance and practice score, then click Predict. This is an educational demonstration, not a grading tool.
