import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import datetime
import joblib

timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M")


def load_data():
    print("Loading IMDB dataset via Hugging Face 'datasets' (may download ~80MB)...")
    ds = load_dataset("imdb")
    texts = ds["train"]["text"]
    labels = ds["train"]["label"]
    # use subset to be fast for demo; for better model train on full set
    return texts, labels

def train_and_save():
    texts, labels = load_data()
    # quick split
    X_train, X_val, y_train, y_val = train_test_split(texts, labels, test_size=0.15, random_state=42)

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(max_features=50_000, ngram_range=(1,2), stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    print("Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train_tfidf, y_train)

    print("Evaluating...")
    preds = model.predict(X_val_tfidf)

    # Save artifacts
    joblib.dump(model, f"models/sentiment_model_{timestamp}.pkl")
    #joblib.dump(model,"sentiment_model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print("Saved model and vectorizer to /models")

train_and_save()
