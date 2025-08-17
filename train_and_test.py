import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load the dataset
df = pd.read_csv("column_2C_weka.csv")

# ✅ Remove any rows with strings (like 'pelvic_incidence') in numeric columns
# This filters out rows where the first column is not numeric
df = df[pd.to_numeric(df.iloc[:, 0], errors='coerce').notnull()]

# ✅ Convert feature columns to float
for col in df.columns[:-1]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# ✅ Drop any rows with missing or NaN values (after conversion)
df.dropna(inplace=True)

# ✅ Extract features and target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# ✅ Save feature names for Flask display
feature_names = X.columns.tolist()
os.makedirs("models", exist_ok=True)
joblib.dump(feature_names, "models/feature_names.pkl")

# ✅ Encode the target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
joblib.dump(le, "models/label_encoder.pkl")

# ✅ Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# ✅ Train models with hyperparameter tuning

# Logistic Regression
param_grid_lr = {'C': [0.01, 0.1, 1, 10], 'solver': ['liblinear', 'lbfgs']}
grid_lr = GridSearchCV(LogisticRegression(max_iter=500), param_grid_lr, cv=5)
grid_lr.fit(X_train, y_train)
best_lr = grid_lr.best_estimator_

# Decision Tree
param_grid_dt = {'max_depth': [None, 5, 10], 'min_samples_split': [2, 5]}
grid_dt = GridSearchCV(DecisionTreeClassifier(), param_grid_dt, cv=5)
grid_dt.fit(X_train, y_train)
best_dt = grid_dt.best_estimator_

# Random Forest
param_grid_rf = {'n_estimators': [50, 100], 'max_depth': [None, 5], 'min_samples_split': [2, 5]}
grid_rf = GridSearchCV(RandomForestClassifier(), param_grid_rf, cv=5)
grid_rf.fit(X_train, y_train)
best_rf = grid_rf.best_estimator_

# ✅ Save the trained models
joblib.dump(best_lr, "models/logistic_model.pkl")
joblib.dump(best_dt, "models/decision_tree_model.pkl")
joblib.dump(best_rf, "models/random_forest_model.pkl")

# ✅ Generate and save classification reports
models = {
    "Logistic Regression": best_lr,
    "Decision Tree": best_dt,
    "Random Forest": best_rf
}

reports = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    report['accuracy'] = accuracy_score(y_test, y_pred)
    reports[name] = report

joblib.dump(reports, "models/classification_reports.pkl")

print("✅ Training complete. Models and reports saved.")
