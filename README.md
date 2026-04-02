# INX Employee Performance Analysis

A machine learning project focused on predicting employee performance and identifying the key drivers behind it. The goal is to help HR teams make data-driven decisions to improve productivity, engagement, and retention.

---

## 1. Project Overview

INX Future Inc., a global analytics company, observed a decline in employee performance and client satisfaction. This project was initiated to:

- Predict employee performance ratings
- Identify factors influencing performance
- Provide actionable insights for HR and leadership

**Dataset**
- 1,200 employees
- 27 features
- Includes demographics, job-related attributes, satisfaction metrics, and performance ratings

**Final Outcome**
- Best model: XGBoost Classifier
- F1 Score: 0.94 (weighted)
- ROC-AUC: 0.99

Source: :contentReference[oaicite:0]{index=0}

---

## 2. Problem Statement

The company needed to:
- Detect underperforming employees early
- Understand what drives performance
- Improve employee satisfaction and retention

This is framed as a **multi-class classification problem**, where the target variable is employee performance rating (2, 3, or 4).

---

## 3. Exploratory Data Analysis (EDA)

### Workforce Overview
- Average age: 37 years
- Gender: 60% male, 40% female
- Marital status:
  - Married: 46%
  - Single: 32%
  - Divorced: 22%

### Key Observations

#### Performance Distribution
- Majority (73%) are rated 3
- Ratings 2 and 4 are minority classes → class imbalance problem

#### Department Insights
- Finance: highest proportion of low performers (31%)
- Data Science & Development: strongest performance distribution
- R&D roles show mixed performance depending on seniority

#### Experience & Growth
- Average experience: 11 years
- Average tenure at company: 7 years
- Promotions delayed up to 15 years → major concern

#### Satisfaction & Compensation
- Higher salary hikes → higher performance ratings
- Environment satisfaction strongly linked to performance
- Promotion delays correlate with lower ratings

#### Correlation Insights
- Manager tenure strongly impacts employee performance and retention
- Role experience and company tenure are highly correlated
- Clear career progression improves engagement

---

## 4. Data Preprocessing

### Cleaning
- Dataset had no missing values

### Feature Selection
- Removed **Attrition** to avoid data leakage
- Ensures realistic prediction scenario

### Feature Engineering
- One-Hot Encoding applied to categorical variables:
  - Gender
  - Department
  - Job Role
  - Travel Frequency

### Train-Test Split
- Stratified sampling used
- Preserves class distribution

### Feature Scaling
- StandardScaler applied to numerical features
- Important for models like Logistic Regression, SVM, KNN

---

## 5. Model Development

### Models Evaluated

1. Logistic Regression
   - Baseline model
   - Interpretable but limited performance

2. Random Forest
   - Captures feature interactions
   - Strong performance improvement

3. XGBoost
   - Handles non-linearity and imbalance
   - Best overall performance

---

## 6. Evaluation Metrics

Accuracy alone is misleading due to class imbalance.

Used:
- Precision
- Recall
- F1 Score
- ROC-AUC

| Model               | Precision | Recall | F1 Score | ROC-AUC |
|--------------------|----------|--------|----------|--------|
| Logistic Regression| 0.78     | 0.75   | 0.76     | 0.89   |
| Random Forest      | 0.90     | 0.89   | 0.89     | 0.96   |
| XGBoost            | 0.93     | 0.92   | 0.93     | 0.99   |

---

## 7. Final Model: XGBoost

Selected because:
- Best performance across all metrics
- Strong class separation
- Handles imbalance effectively

### Class-wise Performance

| Rating | Precision | Recall | F1 Score |
|--------|----------|--------|----------|
| 2      | 0.91     | 0.79   | 0.85     |
| 3      | 0.93     | 0.98   | 0.96     |
| 4      | 0.95     | 0.81   | 0.88     |

---

## 8. Feature Importance

Top drivers of performance:

1. Job Role (17.86%)
2. Environment Satisfaction (12.69%)
3. Years Since Last Promotion (12.03%)
4. Department (11.92%)
5. Last Salary Hike (8.74%)

### Key Insight
Performance is driven more by **organizational structure and growth opportunities** than by demographic factors.

---

## 9. Model Optimization

Used **RandomizedSearchCV** for hyperparameter tuning.

### Results

| Model Setup              | Precision | Recall | F1 Score |
|--------------------------|----------|--------|----------|
| Default XGBoost          | 0.93     | 0.86   | 0.89     |
| Tuned XGBoost (All Features) | 0.95     | 0.88   | 0.91     |

### Observations
- Tuning improved performance significantly
- Reducing features did not improve results
- Best model: Tuned XGBoost with all features

---

## 10. Deployment

- Model saved using `joblib`
- Built a Streamlit web application

### App Features
- Input employee attributes
- Predict performance rating in real time

### Live App
https://employee-performance-app-qlxmntrxq8wc8egovsbv9r.streamlit.app/

---

## 11. Key Insights

- Job role has the strongest impact on performance
- Promotion delays are a major risk factor
- Employee satisfaction directly influences ratings
- Department culture affects outcomes significantly

---

## 12. Recommendations

### 1. Role Optimization
- Reevaluate workload and expectations in underperforming roles (e.g., Finance)

### 2. Improve Work Environment
- Increase employee satisfaction through targeted programs

### 3. Career Growth
- Implement transparent and timely promotion systems
- Avoid long stagnation periods

### 4. Manager Effectiveness
- Invest in leadership development
- Strong managers drive better performance and retention

---

## 13. Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Matplotlib / Seaborn (EDA)
- Streamlit (Deployment)

---

## 14. How to Run

```bash
# Clone repo
git clone <your-repo-url>

# Install dependencies
pip install -r requirements.txt

# Run app
streamlit run app.py
