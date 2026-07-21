# ===========================
# SMS Spam Classification
# Baseline Model - Naive Bayes
# ===========================

import pandas as pd
import string
import nltk
import joblib

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import mlflow
import mlflow.sklearn

# Download stopwords (only first time)
nltk.download('stopwords')

# ===========================
# 1. Load Dataset
# ===========================

df = pd.read_csv("data/spam.csv", encoding='latin-1')

# Remove unnecessary columns (Kaggle spam dataset)
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

print("\nFirst 5 Rows")
print(df.head())

# ===========================
# 2. EDA
# ===========================

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Distribution:")
print(df['label'].value_counts())

# ===========================
# 3. Text Preprocessing
# ===========================

stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()

    # remove punctuation
    text = "".join([char for char in text if char not in string.punctuation])

    # remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

df["clean_message"] = df["message"].apply(preprocess)

# ===========================
# 4. Label Encoding
# ham = 0
# spam = 1
# ===========================

df["label"] = df["label"].map({"ham":0, "spam":1})

# ===========================
# 5. Train Test Split
# ===========================

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"],
    df["label"],
    test_size=0.2,
    random_state=42
)

# ===========================
# 6. TF-IDF
# ===========================

vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# ===========================
# 7. MLflow Experiment Setup & Training
# ===========================

import os
import mlflow

# MLflow 3.x requires a database backend. We create an absolute path to mlflow.db
# so there is zero confusion about where the data is being saved.
db_path = os.path.join(os.getcwd(), "mlflow.db").replace("\\", "/")
mlflow.set_tracking_uri(f"sqlite:///{db_path}")

mlflow.set_experiment("SMS_Spam_Detection")

models = {
    "Naive_Bayes": MultinomialNB(),
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "Linear_SVM": LinearSVC(dual=False)
}

best_model_name = None
best_f1 = 0
best_model = None

for model_name, model in models.items():
    with mlflow.start_run(run_name=model_name):
        print(f"\nTraining {model_name}...")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        
        # Log to MLflow
        if model_name == "Logistic_Regression":
            mlflow.log_param("C", model.C)
        elif model_name == "Linear_SVM":
            mlflow.log_param("C", model.C)
        elif model_name == "Naive_Bayes":
            mlflow.log_param("alpha", model.alpha)
            
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        # Save best model logic
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = model_name
            best_model = model

print(f"\nBest Model: {best_model_name} with F1 Score: {best_f1:.4f}")

# ===========================
# 8. Save & Register Best Model
# ===========================

import os
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

# Register best model with MLflow
with mlflow.start_run(run_name="Best_Model_Registration"):
    mlflow.sklearn.log_model(best_model, "best_spam_classifier")
    mlflow.log_metric("best_f1_score", best_f1)
    mlflow.log_param("best_model_name", best_model_name)

print("\nBest Model Saved and Registered with MLflow Successfully!")