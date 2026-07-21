# SMS Spam Detection MLOps Case Study

## Project Overview
This project is an SMS Spam Classification system that demonstrates a complete MLOps workflow. The goal is to classify SMS messages as either "spam" or "ham" (not spam) using machine learning, while demonstrating best practices in version control, dataset management, and experiment tracking.

**Key MLOps Tools Used:**
- **Git & GitHub:** For code version control and team collaboration.
- **DVC (Data Version Control):** To track and version the raw datasets outside of Git.
- **MLflow:** For tracking machine learning experiments, logging hyperparameters, evaluating metrics, and registering the best model.

## Setup & Installation
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd Mlops_vcs
   ```
2. Create and activate a virtual environment (if not already present):
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   # Mac/Linux: source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Fetch the data:
   *(Because DVC remote is bypassed for this assignment, use the fetch script)*
   ```bash
   python fetch_data.py
   ```

## Model Training & Experiment Tracking
We trained three different models to compare their performance:
1. **Naive Bayes** (Baseline)
2. **Logistic Regression**
3. **Linear SVM**

To run the training script and log the experiments:
```bash
python src/train.py
```
This script automatically logs the models' hyperparameters and metrics (Accuracy, Precision, Recall, F1 Score) to a local MLflow database and registers the best performing model.

## MLflow Dashboard & Results

To view the experiment results, run the following command to start the MLflow UI:
```bash
python -m mlflow ui --backend-store-uri "sqlite:///mlflow.db"
```
Navigate to `http://localhost:5000` in your web browser.

### Experiment Tracking Dashboard
![MLflow Dashboard](screenshots/dashboard.png)

### Naive Bayes Metrics
![Naive Bayes](screenshots/naive_bayes.png)

### Logistic Regression Metrics
![Logistic Regression](screenshots/logistic_regression.png)

### Linear SVM Metrics (Best Model)
![Linear SVM](screenshots/linear_svm.png)

## Conclusion
Based on the MLflow tracking metrics, the **Linear SVM** model achieved the highest F1 Score (0.9117) and was automatically registered as our best model for deployment.
