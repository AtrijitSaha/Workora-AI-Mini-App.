import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

USE_SAMPLE = True
if USE_SAMPLE:
    rng = np.random.default_rng(42)
    hours = rng.uniform(1, 10, 100)
    attendance = rng.uniform(55, 100, 100)
    practice = rng.uniform(30, 95, 100)
    df = pd.DataFrame({'study_hours': hours, 'attendance': attendance, 'practice_test_score': practice, 'final_score': np.clip(5 + 3*hours + .25*attendance + .35*practice + rng.normal(0, 6, 100), 0, 100)})
    df.loc[[3, 17], 'attendance'] = np.nan
    print('Synthetic practice dataset')
else:
    from google.colab import files
    uploaded = files.upload()
    df = pd.read_csv(next(iter(uploaded)))
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
print(df.head())
print(df.isna().sum())

features = ['study_hours', 'attendance', 'practice_test_score']
target = 'final_score'
# Adjust these names if the assigned CSV uses different headings.
data = df[features + [target]].apply(pd.to_numeric, errors='coerce').dropna(subset=[target])
X_train, X_test, y_train, y_test = train_test_split(data[features], data[target], test_size=0.2, random_state=42)
print('Training rows:', len(X_train), 'Testing rows:', len(X_test))

model = make_pipeline(SimpleImputer(strategy='median'), LinearRegression())
model.fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)
print(f'MAE: {mae:.2f} score points')
print(f'R²: {r2:.3f}')


import joblib
from pathlib import Path
base = Path(__file__).resolve().parent
joblib.dump(model, base / "model.joblib")
(base / "metrics.json").write_text(__import__("json").dumps({"MAE":float(mae),"R2":float(r2)},indent=2))
