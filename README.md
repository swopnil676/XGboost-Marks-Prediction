# 🎓 Student Marks Prediction using XGBoost

A Machine Learning regression project that predicts student marks based on study time and the number of courses using **XGBoost Regressor**. The project includes Exploratory Data Analysis (EDA), feature engineering, model training, hyperparameter tuning, and model evaluation.

## 📸 Application Preview

<!-- Add your application screenshot here -->

<img width="1906" height="857" alt="image" src="https://github.com/user-attachments/assets/f41097c5-f4d3-4991-b107-2c0ffb51deb8" />


## 🚀 Live Application

🔗 **[Try the Student Marks Prediction App](https://xgboost-marks-prediction-pz3bkdektzufbh3va5urjs.streamlit.app/)**

## 🎯 Project Objective

The objective is to build a regression model that estimates student marks based on:

- `time_study` – Time spent studying.
- `number_courses` – Number of courses taken.

**Target Variable:** `Marks`

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

## 📊 Machine Learning Workflow

1. Data Loading and Understanding
2. Exploratory Data Analysis (EDA)
3. Data Cleaning and Preprocessing
4. Feature Engineering and Feature Selection
5. Train-Test Split
6. Baseline Model Training
7. XGBoost Model Training
8. Hyperparameter Tuning using RandomizedSearchCV
9. Cross-Validation
10. Model Evaluation
11. Feature Importance Analysis
12. Model Saving using Joblib
13. Streamlit Application Development and Deployment

## 🤖 Models Implemented

The following regression algorithms are compared:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

**Main Model:** XGBoost Regressor

Hyperparameter tuning is performed using `RandomizedSearchCV` with 5-fold cross-validation.

## 📈 Model Evaluation Metrics

The models are evaluated using:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| R² Score | Coefficient of Determination |

## 📂 Project Structure

```text
XGboost-Marks-Prediction/
│
├── data/
│   ├── Student_Marks.csv
│   └── Student_Marks_Cleaned.csv
│
├── models/
│   └── best_xgboost_model.pkl
│
├── notebooks/
│   └── model_training.ipynb
│
├── images/
│   └── app-preview.png
│
├── app.py
├── requirements.txt
└── README.md
```

*Update the structure above if your actual repository uses different filenames or folders.*

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/swopnil676/XGboost-Marks-Prediction.git
```

**2. Navigate to the project directory**

```bash
cd XGboost-Marks-Prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## 💡 Key Highlights

- End-to-end regression workflow.
- Detailed exploratory data analysis.
- XGBoost-focused model development.
- Hyperparameter optimization using RandomizedSearchCV.
- Cross-validation for model reliability.
- Model evaluation using multiple regression metrics.
- Interactive Streamlit prediction application.

## 👨‍💻 Author

**Swopnil Biswas**

- GitHub: [@swopnil676](https://github.com/swopnil676)
- LinkedIn: [Swopnil Biswas](https://www.linkedin.com/in/swopnilbiswas/)

---

⭐ If you find this project useful, consider giving the repository a star!
