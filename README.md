# 📊 Telco Customer Churn Prediction

## 📌 Project Overview

Telco Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a telecommunications company.

The project uses customer information such as tenure, monthly charges, total charges, and contract type to estimate the probability of customer churn.

A **Logistic Regression** algorithm is used to build the prediction model. The project also includes a FastAPI backend, Streamlit user interface, Docker containerization, and MLflow experiment tracking.

## 🎯 Project Objectives

- Predict customer churn using Machine Learning.
- Analyze customer subscription and billing information.
- Identify customers who are likely to leave the company.
- Calculate customer churn probability.
- Build an interactive prediction application.
- Deploy and manage the application using Docker.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Logistic Regression
- FastAPI
- Streamlit
- MLflow
- Joblib
- Docker
- Docker Compose
- Git & GitHub

## 📂 Project Structure

```text
project1/
│
├── Telco-Customer-Churn.csv
├── train.py
├── main.py
├── ui.py
├── demo.py
├── telco-churn.joblib
├── requirements.txt
├── Dockerfile
├── Dockerignore
├── compose.yaml
├── docker-compose.yml
├── mlflow.db
└── README.md
```

## 📊 Dataset Information

**Dataset:** Telco Customer Churn

The dataset contains customer information from a telecommunications company.

Important features used in this project:

| Feature | Description |
|---|---|
| tenure | Number of months the customer has stayed |
| MonthlyCharges | Monthly charges paid by the customer |
| TotalCharges | Total charges paid by the customer |
| Contract | Customer contract type |
| Churn | Whether the customer left the company |

**Target Variable:**
- Yes – Customer has left the company.
- No – Customer has stayed with the company.

## ⚙️ Machine Learning Algorithm

### Logistic Regression

Logistic Regression is a supervised Machine Learning classification algorithm used to predict whether a customer will leave or stay with the company.

The model uses customer tenure, monthly charges, total charges, and contract type to predict churn probability.

### Data Preprocessing

- Handle missing values.
- Convert TotalCharges into numeric format.
- Apply StandardScaler to numerical features.
- Apply OneHotEncoder to categorical features.
- Split the dataset into training and testing sets.

## ✨ Project Features

1. Customer churn prediction.
2. Churn probability calculation.
3. Data preprocessing and cleaning.
4. Logistic Regression model training.
5. Model evaluation using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion Matrix
6. MLflow experiment tracking.
7. FastAPI prediction endpoints.
8. Streamlit interactive interface.
9. Docker-based application setup.
10. Batch prediction support.

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Rutudabhade13/project1.git
```

### Step 2: Open the Project Folder

```bash
cd project1
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Train the Machine Learning Model

```bash
python train.py
```

This generates the trained model:

```text
telco-churn.joblib
```

### Step 6: Start the FastAPI Backend

```bash
uvicorn main:app --reload --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/health
```

### Step 7: Run the Streamlit Application

Open another terminal and run:

```bash
streamlit run ui.py --server.port 8080
```

The application will open in your browser.

## 🐳 Run Using Docker

Build the Docker containers:

```bash
docker compose up --build
```

To stop the containers:

```bash
docker compose down
```

## 📈 Model Evaluation

The model is evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These metrics help evaluate how effectively the model identifies customers who may leave the company.

## 🔮 Future Enhancements

- Improve model performance.
- Add more Machine Learning algorithms.
- Develop an advanced dashboard.
- Deploy the application on a cloud platform.
- Add customer retention recommendations.
- Improve batch prediction functionality.

## 👩‍💻 Author

**Rutuja Dabhade**

GitHub: https://github.com/Rutudabhade13

Project Repository:https://github.com/Rutudabhade13/project1

## ⚠️ Disclaimer

This project is developed for educational and learning purposes. Predictions are estimates based on the available dataset and should not be treated as guaranteed customer behavior.

## ⭐ Support

If you find this project useful, please give this repository a star ⭐ on GitHub!
