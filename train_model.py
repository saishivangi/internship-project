import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report, 
                             roc_curve, auc, precision_score, recall_score, f1_score)
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

# 1. Load Data
df = pd.read_excel('pima-data.xlsx')
if 'HEAD' in df.columns:
    df = df.drop(columns=['HEAD'])
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
df.columns = df.columns.str.strip()
df['diabetes'] = df['diabetes'].map({True: 1, False: 0, 'true': 1, 'false': 0})

FEATURES = ['num_preg', 'glucose_conc', 'diastolic_bp', 'thickness', 'insulin', 'bmi', 'diab_pred', 'age']

# Data Cleaning
cols_to_fix = ['glucose_conc', 'diastolic_bp', 'thickness', 'insulin', 'bmi']
for col in cols_to_fix:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

X = df[FEATURES].values
y = df['diabetes'].values

# 2. Scale and Split
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# 3. Train Model
print("Training Random Forest Model...")
model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred) * 100
precision = precision_score(y_test, y_pred) * 100
recall = recall_score(y_test, y_pred) * 100
f1 = f1_score(y_test, y_pred) * 100

print(f"\n--- Model Evaluation ---")
print(f"Accuracy:  {accuracy:.2f}%")
print(f"Precision: {precision:.2f}%")
print(f"Recall:    {recall:.2f}%")
print(f"F1 Score:  {f1:.2f}%")

# 4. Save Metrics JSON
metrics_data = {
    "accuracy": round(accuracy, 2),
    "precision": round(precision, 2),
    "recall": round(recall, 2),
    "f1_score": round(f1, 2)
}
with open('metrics.json', 'w') as f:
    json.dump(metrics_data, f)

# 5. Generate Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
cax = ax.matshow(cm, cmap=plt.cm.Blues)
fig.colorbar(cax)
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
ax.set_title('Confusion Matrix')
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.close()

# 6. Generate ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve')
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig('roc_curve.png')
plt.close()

# 7. Generate Comparison Bar Chart
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
metrics_values = [accuracy, precision, recall, f1]
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(metrics_names, metrics_values, color=['#0d6efd', '#198754', '#ffc107', '#dc3545'])
ax.set_ylim(0, 100)
ax.set_title('Model Evaluation Metrics Comparison')
ax.set_ylabel('Percentage (%)')
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval:.1f}%', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('comparison_graph.png')
plt.close()

# 8. Generate "Loss Curve" (OOB Error Rate over trees)
print("Generating OOB Loss Curve...")
oob_errors = []
n_trees_range = range(10, 301, 10)
for i in n_trees_range:
    temp_rf = RandomForestClassifier(n_estimators=i, max_depth=5, oob_score=True, random_state=42, warm_start=False)
    temp_rf.fit(X_train, y_train)
    oob_error = 1 - temp_rf.oob_score_
    oob_errors.append(oob_error)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(n_trees_range, oob_errors, color='darkorange', lw=2, marker='o', markersize=4)
ax.set_xlabel('Number of Trees (Estimators)')
ax.set_ylabel('Out-of-Bag (OOB) Error Rate')
ax.set_title('Random Forest "Loss" Curve (OOB Error)')
ax.set_xlim(n_trees_range.start, n_trees_range.stop)
plt.tight_layout()
plt.savefig('loss_curve.png')
plt.close()

# 9. Save Artifacts
joblib.dump(model, 'diabetes_rf.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel, Scaler, Metrics, and Graphs saved successfully!")