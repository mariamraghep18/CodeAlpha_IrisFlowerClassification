"""Task 1: Iris Flower Classification

Author: Mariam Hossam Raghep
Student ID: CA/DF1/224387
Domain: Data Science (CodeAlpha Internship)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

print("=" * 60)
print("TASK 1: IRIS FLOWER CLASSIFICATION")
print("=" * 60)

# 1. Load & Explore Dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("\n--- First 5 Rows of Dataset ---")
print(df.head())

print("\n--- Missing Values Check ---")
print(df.isnull().sum())

# 2. Visualizations (Pairplot)
print("\n[INFO] Generating and saving EDA pairplot...")
sns.set_theme(style="whitegrid")
pairplot = sns.pairplot(df, hue='species', markers=['o', 's', 'D'])
pairplot.fig.subplots_adjust(top=0.9)
pairplot.fig.suptitle('Iris Flower Features Pairplot by Species')
plt.savefig('iris_pairplot.png', dpi=300)
plt.close()
print('[SUCCESS] Saved: iris_pairplot.png')

# 3. Preprocessing & Split
X = df.drop(columns=['species'])
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Model Training & Comparison
models = {
    'Logistic Regression': LogisticRegression(max_iter=200),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
}

print('\n' + '=' * 60)
print('MODEL EVALUATION RESULTS:')
print('=' * 60)

best_model_name = ''
best_acc = 0.0
best_y_pred = None

for name, model in models.items():
  if name == 'Logistic Regression':
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
  else:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

  acc = accuracy_score(y_test, y_pred)
  print(f'\n[MODEL] {name}')
  print(f'  Accuracy Score: {acc * 100:.2f}%')
  print('  Classification Report:')
  print(classification_report(y_test, y_pred, target_names=iris.target_names))

  if acc > best_acc:
    best_acc = acc
    best_model_name = name
    best_y_pred = y_pred

# 5. Confusion Matrix Heatmap
cm = confusion_matrix(y_test, best_y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
)
plt.title(f'Confusion Matrix - {best_model_name}')
plt.xlabel('Predicted Species')
plt.ylabel('Actual Species')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
plt.close()
print('[SUCCESS] Saved confusion matrix: confusion_matrix.png')
print('\n[COMPLETED] Task 1 executed successfully!')