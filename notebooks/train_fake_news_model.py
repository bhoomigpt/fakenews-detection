import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load dataset
df = pd.read_csv("fake_news_dataset.csv")

# 2. Keep only needed columns
df = df[["text", "label"]]

# 3. Encode labels: real = 1, fake = 0
df["label"] = df["label"].map({"real": 1, "fake": 0})

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

# 5. Vectorizer (TF-IDF)
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 6. Model
model = LogisticRegression(max_iter=2000)
model.fit(X_train_vec, y_train)

# 7. Evaluation
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)

print("🎯 Test Accuracy:", round(acc * 100, 2), "%")
print("\n📌 Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=["fake", "real"]))

# 8. Save model + vectorizer
joblib.dump(model, "fake_news_model.joblib")
joblib.dump(vectorizer, "fake_news_vectorizer.joblib")

print("\n✅ Model and vectorizer saved successfully!")
