import urllib.request
import os

print("Downloading dataset...")
os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
urllib.request.urlretrieve(url, "data/spam.csv")
print("Dataset downloaded successfully to data/spam.csv!")
