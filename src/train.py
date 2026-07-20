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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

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
# 7. Train Naive Bayes
# ===========================

model = MultinomialNB()

model.fit(X_train, y_train)

# ===========================
# 8. Prediction
# ===========================

y_pred = model.predict(X_test)

# ===========================
# 9. Evaluation
# ===========================

print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ===========================
# 10. Save Model
# ===========================

joblib.dump(model, "models/naive_bayes_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nModel Saved Successfully!")