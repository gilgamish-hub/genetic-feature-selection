# 🧬 Genetic Algorithm Feature Selection

## 🚀 Overview

This project implements a **hybrid feature selection system** combining:

* 🔍 Filter Method (Mutual Information)
* 🧬 Genetic Algorithm (GA)
* 🤖 Comparison of three models on the selected features
* 🌐 Interactive Streamlit web app

👉 The goal is to **reduce high-dimensional data while maintaining model performance**.

---

## 🎯 Problem Statement

Real-world datasets often contain:

* Irrelevant features
* Redundant features
* Noisy data

This leads to:

* Overfitting
* Increased computation cost
* Poor model performance

👉 Solution: **Genetic Algorithm-based feature selection**

---

## 💡 Solution Pipeline

```text
Dataset → Preprocessing → Filter → Genetic Algorithm → Selected Features → Model Evaluation → Visualization
```

---

## ✨ Key Features

* Hybrid feature selection (Filter + GA)
* Multi-objective fitness optimization
* Parallel GA using joblib
* Model comparison (logistic regression, random forest, SVM)
* Feature importance visualization
* Time vs performance analysis
* Streamlit-based UI

---

## 📊 Results & Insights

The results below are from one run of the app on the Breast Cancer Wisconsin dataset (`data/raw/data.csv`, 569 samples, 30 features).

### 🔹 Feature Reduction

| Stage                              | Features |
| ---------------------------------- | -------- |
| Original                           | 30       |
| After filter (mutual information)  | 20       |
| After GA                           | 5        |

👉 **83.33% fewer features**, best fitness 0.8881

![Run output: shapes, best fitness, selected features and reduction summary](images/fitness.png)

---

### 🔹 Model Accuracy on the Selected Features

5-fold cross-validated accuracy:

* Logistic Regression: **0.9473**
* Random Forest: **0.9438**
* SVM: **0.9438**

🏆 **Best Model: Logistic Regression**

![Accuracy of each model and fitness across generations](images/feature-importance.png)

---

### 🔹 Feature Importance

![Importance of the selected features](images/feature-importance-chart.png)

---

### 🔹 Time Trade-off

* Without GA: **0.77 sec**
* With GA: **3.26 sec**
* Overhead: **+2.48 sec**

⚡ Insight:

> GA adds computation time but significantly improves feature selection quality.

---

## 🌐 Streamlit Web App

### 🔥 Features

* Upload dataset
* Select target column
* Run feature selection
* View:

  * Selected features
  * Model accuracy
  * Best model
  * Graphs

---

### 📸 UI Preview

![Upload screen with dataset preview and target column selection](images/ui.png)

---

## 🧠 Genetic Algorithm Details

### Chromosome

```
[1, 0, 1, 0, 1]
```

### Fitness Function

```
Fitness = 0.7 × Accuracy + 0.3 × (1 - feature_ratio)
```

---

## 🛠️ Tech Stack

* Python
* Scikit-learn
* NumPy, Pandas
* Matplotlib
* Streamlit
* Joblib

---

## ▶️ How to Run

```bash
git clone https://github.com/gilgamish-hub/genetic-feature-selection.git
cd genetic-feature-selection
pip install -r requirements.txt
streamlit run app/app.py
```

---

## 📌 Use Cases

* Feature selection for high-dimensional datasets
* ML preprocessing pipelines
* Optimization-based ML systems
* Educational demonstrations

---

## 🔮 Future Improvements

* SHAP explainability
* Hyperparameter tuning
* Cloud deployment
* Deep learning integration

---

## 👨‍💻 Author

Jatin Pal

---

More of my work: **[gilgamish-hub.github.io](https://gilgamish-hub.github.io)**
