<h1 align="center">🎯 Coursera Data Science Challenge — Churn Prediction</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Grade-75%2F100-brightgreen?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Model-LightGBM-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Metric-ROC--AUC-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Platform-Coursera-lightgrey?style=for-the-badge" />
</p>

---

## 📘 Overview
This repository contains my solution for the **Coursera Data Science Coding Challenge**, where I developed a **churn prediction model** for a video streaming platform.

The goal was to identify which subscribers were likely to **cancel their subscriptions**, enabling data-driven retention strategies.

---

## 🧠 Problem Statement
Predict the probability that a given customer will churn, based on their subscription behavior and usage patterns.

The dataset included customer demographics, subscription details, and engagement features.  
Final submission required two columns:
- `CustomerID`
- `predicted_probability`

---

## ⚙️ Approach & Methodology

### 🧩 1. Data Preprocessing
- Cleaned missing values using **mean and mode imputation**.  
- Encoded categorical features using **Label Encoding**.  
- Engineered new insightful variables:
  - `EngagementRatio` = `AverageViewingDuration / (ViewingHoursPerWeek + 1)`  
  - `DownloadsPerMonth` = `ContentDownloadsPerMonth / (AccountAge + 1)`  
  - `SupportRatio` = `SupportTicketsPerMonth / (AccountAge + 1)`

### 🚀 2. Model Building
- Implemented a **LightGBM Classifier** for efficient gradient boosting.  
- Applied **5-fold cross-validation** for robust performance estimation.  
- Tuned hyperparameters to handle class imbalance using `scale_pos_weight`.

### 📊 3. Evaluation
- Evaluated model performance using **ROC-AUC Score** (focusing on ranking quality).  
- Analyzed feature importance and behavioral insights:
  - Lower engagement ratio → higher churn likelihood  
  - Frequent support interactions → churn risk indicator

---

## 🏁 Results
| Metric | Result |
|:--|:--|
| **Final Grade** | 🏆 75 / 100 |
| **Model** | LightGBM Classifier |
| **Evaluation Metric** | ROC-AUC |
| **Submission Format** | `CustomerID`, `predicted_probability` |
| **Test Samples** | 104,480 |

---

## 💡 Key Insights
- **Engagement and viewing time** were strong predictors of retention.  
- Customers with **multiple device access** and **higher download ratios** tended to stay subscribed longer.  
- The model generalized well with minimal overfitting due to careful feature scaling and cross-validation.

---

## 🧰 Tech Stack

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/LightGBM-008000?logo=lightgbm&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikit-learn&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?logo=matplotlib&logoColor=white&style=for-the-badge" />
</p>

---

## 📈 Visual Example
*(Sample chart from EDA phase)*

```python
sns.countplot(x="Churn", data=train_df)
plt.title("Distribution of Churn in Training Data")
plt.show()
