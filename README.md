# 🌸 Iris Flower Classification - CodeAlpha Task 1

## 📌 Project Overview
This project classifies Iris flowers into three distinct species (*Setosa*, *Versicolor*, *Virginica*) based on physical measurements:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

---

## 👩‍💻 Student Information
- **Name**: Mariam Hossam Raghep
- **Student ID**: CA/DF1/224387
- **Internship Domain**: Data Science
- **Organization**: CodeAlpha

---

## ⚙️ Methodology & Workflow
1. **Data Exploration & Cleaning**: Loaded the dataset, inspected summary statistics, and verified zero missing values.
2. **Exploratory Data Analysis (EDA)**: Visualized feature interactions across species using pairplots.
3. **Data Splitting & Scaling**: Split data into 80% training and 20% testing sets using stratified sampling; applied standard scaling for linear modeling.
4. **Model Training & Comparison**:
   - Logistic Regression
   - Decision Tree Classifier
   - Random Forest Classifier
5. **Evaluation**: Assessed precision, recall, f1-score, and visualized confusion matrices.

---

## 🚀 How to Run Locally
```bash
pip install -r requirements.txt
python iris_classification.py