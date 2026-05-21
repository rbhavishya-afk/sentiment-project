import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# =========================================================
# 1. PREPARE THE DATASET (Simulating your text,label CSV)
# =========================================================
# This mirrors the "Prepare CSV with text,label" step on your dashboard
data = {
    'text': [
        "The stock market collapsed and investors lost millions.",
        "Company earnings exceeded expectations, driving the stock price up.",
        "Regulatory pressure is slowing down corporate growth.",
        "Amazing product release with incredible customer feedback.",
        "They are facing massive layoffs and a budget deficit.",
        "Revenue increased by twenty percent this quarter.",
        "The economy is entering a rough recession period.",
        "Strong leadership and innovative strategy point to success."
    ],
    'label': [0, 1, 0, 1, 0, 1, 0, 1]  # 0 = Negative, 1 = Positive
}

df = pd.DataFrame(data)

# Split into Training (75%) and Testing (25%) sets
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.25, random_state=42
)

# =========================================================
# 2. BASELINE PIPELINE: TF-IDF + LOGISTIC REGRESSION
# =========================================================
# Vectorize text (Convert words to numbers)
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train the Baseline Classifier
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Make predictions on the hidden test set
y_pred = model.predict(X_test_tfidf)

# =========================================================
# 3. GENERATE DELIVERABLES & EVALUATION METRICS
# =========================================================
# Output 1: Classification Report (Metrics Table)
print("=== Project Metrics Table ===")
report = classification_report(y_test, y_pred, target_names=['Negative', 'Positive'])
print(report)

# Output 2: Generate and Save Confusion Matrix Image
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Negative', 'Positive'])
disp.plot(cmap=plt.cm.Purples) # Using purple to match your dashboard theme!
plt.title("Sentiment Analysis Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()
print("✓ Saved 'confusion_matrix.png'")

# Output 3: Save the Trained Model & Vectorizer (Inference Scripts)
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("✓ Saved 'sentiment_model.pkl' & 'tfidf_vectorizer.pkl'")