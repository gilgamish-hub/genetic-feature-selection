<!-- # 🧬 Genetic Feature Selection using GA + AutoML

## 🚀 Overview

This project implements a **hybrid feature selection system** that combines **filter methods and Genetic Algorithms (GA)** to efficiently reduce high-dimensional datasets while maintaining strong model performance.

It also includes an **AutoML-style evaluation pipeline** and an **interactive Streamlit web app** for easy experimentation.

---

## 🎯 Problem Statement

Real-world datasets often contain:

* ❌ Irrelevant features
* ❌ Redundant information
* ❌ Noisy data

This leads to:

* Overfitting
* Increased training time
* Reduced model performance

👉 **Goal:** Select the most informative subset of features automatically.

---

## 💡 Solution Approach

A **3-stage hybrid pipeline** is used:

```text
Dataset
   ↓
Preprocessing
   ↓
Filter Method (Mutual Information)
   ↓
Genetic Algorithm (Feature Selection)
   ↓
Selected Features
   ↓
Model Evaluation (AutoML)
   ↓
Results + Visualization
```

---

## ✨ Key Features

* 🔍 Filter-based feature reduction (Mutual Information)
* 🧬 Genetic Algorithm for optimal feature subset
* 🤖 AutoML-style model comparison (LR, RF, SVM)
* ⚖️ Multi-objective fitness function
* ⚡ Parallel GA using joblib
* 📊 Visualization of performance and feature importance
* 🌐 Interactive Streamlit web application

---

## 🧠 Genetic Algorithm Details

### 🧬 Chromosome Representation

```text
[1, 0, 1, 0, 1]
```

* `1` → feature selected
* `0` → feature removed

---

### 🔁 GA Operations

* Initialization → Random population
* Selection → Tournament selection
* Crossover → Multi-point crossover
* Mutation → Adaptive mutation
* Elitism → Best solution retained

---

### 🎯 Fitness Function

```text
Fitness = 0.7 × Accuracy + 0.3 × (1 - feature_ratio)
```

Balances:

* 📈 Model accuracy
* 📉 Feature reduction

---

## 📊 Results

| Stage        | Features |
| ------------ | -------- |
| Original     | 500      |
| After Filter | 20       |
| After GA     | 6        |

👉 ~98% feature reduction
👉 Accuracy maintained (~95%+)

---

## ⏱️ Performance Insight

* Without GA → Faster but less optimized
* With GA → Slight overhead but significantly better feature selection

---

## 🌐 Streamlit Web App

### Features:

* Upload any CSV dataset
* Select target column
* Run feature selection pipeline
* View:

  * Selected features
  * Model accuracy
  * Best model
  * Graphs & comparisons

---

## 🛠️ Tech Stack

* Python 🐍
* Scikit-learn
* NumPy, Pandas
* Matplotlib
* Streamlit
* Joblib (Parallel Processing)

---

## 📂 Project Structure

```text
genetic-feature-selection/
│
├── app/
│   └── app.py
│
├── src/
│   ├── ga/
│   │   ├── genetic_algorithm.py
│   │   ├── operators.py
│   │   └── fitness.py
│   │
│   ├── preprocessing/
│   │   ├── data_loader.py
│   │   └── feature_filter.py
│   │
│   ├── models/
│   │   └── model_evaluator.py
│   │
│   └── visualization/
│       └── plots.py
│
├── experiments/
│   └── run_experiment.py
│
└── README.md
```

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
* Preprocessing pipeline for ML models
* Educational tool for optimization algorithms
* AutoML experimentation

---

## 🧠 Key Learnings

* Importance of feature selection in ML
* Trade-off between accuracy and feature count
* Practical use of Genetic Algorithms
* Building interactive ML applications

---

## 🔮 Future Improvements

* SHAP-based explainability
* Hyperparameter tuning for GA
* Cloud deployment
* Deep learning-based feature selection

---

## 👨‍💻 Author

**Jatin Pal**
B.Tech CSE

--- -->




# 🧬 Genetic Feature Selection using GA + AutoML

## 🚀 Overview

This project implements a **hybrid feature selection system** combining:

* 🔍 Filter Method (Mutual Information)
* 🧬 Genetic Algorithm (GA)
* 🤖 AutoML-style model evaluation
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
* AutoML model comparison (LR, RF, SVM)
* Feature importance visualization
* Time vs performance analysis
* Streamlit-based UI

---

## 📊 Results & Insights

### 🔹 Feature Importance

![Image](https://images.openai.com/static-rsc-4/y1tJ_-4H9AhVAICtBHAHrEUMPnMLvxEgGBTpscrpfiV-mABFkeSWfimaOOu-MReUhqMCBb8jdYAfnKDk0GjJfguzfWtzNmznQQmpfgDxVIGtRFqzJxY_f3jElsfsWPaVRzwoAk5-otvdsfzOJoTAsIpqvmkltMN9VBxsZUVGi6ZH1lxONBpusBGqN6y_xOas?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/01Yk_wC2GSq6D_yChBpCkES9DWL5uGVMBeFM2dA6LS0bAVHY2Zj6BniJAkmScxrcQabQfEaRfENReiIUL5-Qa-PBRBpcav1umHJ550aN7JhFXIg_9MDwuoO_LtXIqccuDFfiyo1uHFM9mHnN-MUtOhyCTQBmJevO1ur9Rigf1dKW3rRzGcyvC6JSVpNDHai2?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/zZau78Jxfk458hp3ILOMoRjKtTGW7RFSjnkoaSMLjskMiKrMvvpJAO4KDyGIQ1jLdbV3RtRireAAhW-U7ifvgIN4POiZeoJ9OXSWPOQQhTorD7YRJpb_QnvhGh09Gklw4Ewmhfqf6fy1HnhlxhP8ynn0Po_z-6xYxGogwBhxNOEzVpEtrZLP8rlp-K_9whlX?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/q7-vDmjVcSq0p0wLPdMZ_MVKewy4ygKrZbhuXkbSVxkxSbrM7oQ2oxPLOtViF9s3wB5lRq13A4ewYkv_p0_13MltmAOfubEpRhdAqdWqA6yDHkiPfFUCSua8N7LIyXnjaSPGdFSmvxvuo159XQoehRD1yzaqTY0kDyWU2e9gAev_3kRN3jGvSl-TX0KYiwul?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/ZMo23W6bDg3CwiqBMzCxcBtAzddZMw6M_zOXJc5A9YMtnizHwlHBOpl0hT6KXsmUgbsHMrWu-IXH309z8z_dgvg3EiVwdZi2br5VF3P5dBjHZO3nFLw5pwRTodeQm1acZEMVX2JOifACIQ3JfuKAcyryP93AMPET5P9wJDT1HV7W9wRgTskDmnkywBMocQRG?purpose=fullsize)

---

### 🔹 Model Accuracy Comparison

* Logistic Regression: **0.9473**
* Random Forest: **0.9438**
* SVM: **0.9438**

🏆 **Best Model: Logistic Regression**

---

### 🔹 Fitness Evolution

![Image](https://images.openai.com/static-rsc-4/2tdQksfNrBx2nSpNsLwFEw-5T9bTKv5uWFshLgQQsZdm_2XSWElxYemMeGFKtwGB9K7AvHG-CyXyFPwVCaRm61S2N8I-mokVmxHadFMoBljS2Qflm1DcvxtMol0-2iMfbMuBLV6bDtkFLs1VNGv86bV9Jaa-8Po0ynyA7Gy0WsTv7X_0LB0n_P3qJtqyk2jy?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/k3Ct1H_ZTfGOdKlrl0vLQJICNqlPXDz_kJyZKfafVSGRlYCBToQmsNJecSNm1gKcl5SeZzMpQo0gLSCrEZhaUOP95tTke2Nj3BW_T-YV_1XnI6sy6CLyblsrLZ_YxLXSNfKfyGX6AZyxLCLTKwHuGR_Jx6WIO11IMdTIrzVhU9innsz3t8TJ1ICdcJeHdfoe?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/HKYaeIeTbDgYBhCPb8R7O3AQzD9EGSLBdOyqskn2_DI7jB_5eUnNF8w6nFitcIZvhO1YxQ-SbKHsom-ctLGk5nlqGG_HjJVuR1smZIwtahcrVyczF7_b_ml8vZv4YDWjOw-lqNXDTiRIJucNQ74OgFd3E1PEzTAc_1BaewyPsDdaFCsVNYFVFICzW81GpFeu?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/Owey2neURZwVHRAkRlCONXmskSApBnuYMVrfGJ_RjejjxmtAwa22tIJY5-C7DfhUzeqYTApaJwCRAuIWAGoUPR-iVcpJopAq_v8zWEn9RQdyjrtODvl08YJfzyLxXxel4Aqv_cLDrs0-TDCaJr0L8G24UdOfaFbdb8_VqdQ8OGL1mSjIdyLjr_TNNIxLCMxi?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/vYncBzQMbrcuf3nFRcUTGuoA7EUVHPKYRMUh9k2J0ftIj6e2TnyxYjSMoVfEJjJE4KTxEFMMQwcN2D2PvR-i9CGW4HwxfTeA58o9TqzOfTe54wUX_u16f1yW9n15qgR6l7srpKJM-6QE9LgZ_H8KGD13e7iejc0gdxqDw600SUJBNdOo2ziGILDnHuxogjSI?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/PO9ihP2cOrsBjkew7duQq_Ba7LX4bChg189pbtqgx-d8_oSFrQvYg237pj17OeWirmmSY5wfGta_0-OqegPPgcevMySEdoJCHxNwHG3eJecEvSjYArAVVEQzW7E8KWm114LeMwwMIYktnZS9nT8GzVMwC603TOU4YeNE44X1m_mzb5XxmYCionFuOewNQcJj?purpose=fullsize)

---

### 🔹 Time Trade-off

* Without GA: **0.77 sec**
* With GA: **3.26 sec**
* Overhead: **+2.48 sec**

⚡ Insight:

> GA adds computation time but significantly improves feature selection quality.

---

## 📉 Feature Reduction

| Stage        | Features |
| ------------ | -------- |
| Original     | 500      |
| After Filter | 20       |
| After GA     | 6        |

👉 **~98% reduction with maintained accuracy**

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

![Image](https://images.openai.com/static-rsc-4/0zPpy0xjmXl_W_msWO0um_HYDp1KVCmT5GjZp3cKzYCv9MMUuNMjf6xyiDdzeM531s-mCQsXv11dnhyTe8wkg_5p-4pBgSxwuYCPFD3IYtp5xzFT1Wq_ILqcH1eagPipRyX5w1pfqpSv0UOkjGSW0fyW6hkV2rr5B3CT63wVpAj5n0FVZV-32aeDQk3hP68a?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/Hcl8ZphO7af2yf7pttsnk3gb5pcw5W8k0P538MfK3RpM9MiwUeb6htxMH6u3oNDbMEyVI-IxIy6z1Q2BhhDj2k_2nY3dZZzXgTbkq9xMqjJnoxFIeU-1DdLITMsoXbCbmDFltnSalzjTOTi70yjvUhVS91v7yT7trliczmyAh1mnSrJzmcQEWSnG6kK7eJsg?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/GbdMEpMpsQ8zu4mMchFq7rxs6wBlQPSZDne9Hux_exe0TFyALSrYSna5U4Km6x9r1R2QQyzFZvJ6UjV-uyUg-30c8G3V1m3kJMaXygx0REno8BANKeHnb_jprXNiWPi4f11PlV8wf54f8n8QNoEoemHOugI03JBc43fkxI7XghZ6tnlsH5OwPmZjyy6fFehE?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/5_GO4lgH2Iy9oiin8feuBM3FI_JgLbKlF1WCsJNO_m6GP3eblieHtRDvW50jlTdDnyApPPsl8o8yfJCtHbTSiYMBVjvoD2S9i_msCkTZEyBITwdPdG3CqS8YK9Q668k59YeJGqiD7attlu2vVt6gnnPtMuK9bNIPDDF8e18mxBEfPNPeqYn0sskuh7ZC9B2F?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/cjDO1NKwFYbWoVFo-hdjosGc_e4IIfKd2jUaTeYftb7vf_E8on81K9C4BqHFfeg6RppwP9bWj0CP--TyhaOdJvOGEVycaIHU1Cmu5RfunwqKxU6VfdifAN9Z82LqmoANhsbwNvTCdwTD9NGvPSaYMfBvLcpFdtgl8CcNF4OiFlDLdHVF3OlJFwH8CwnhSsmp?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/KhvwKPWWLNpvOiQzlmgq3cpXtngmjSh82BQYfajUb8NM87aVG9NX8Fe5Fxolp2DiSq6zD1ATdI2TyAh3xwM-D9zkJiBp7FC_aujAhRpf808_X-PXwQOQJm3BHbMn26K2ISO_GXtrCnjcApHcTSdPVSfmqXkTXclLClCSAVXfHFIg4_HAzi266I__dbJmRweq?purpose=fullsize)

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
