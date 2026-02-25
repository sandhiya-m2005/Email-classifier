# Email Spam Classifier
# Complete end-to-end implementation based on the project description

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------
# Dataset: UCI SMS Spam Collection (spam.csv)
# Columns used: v1 (label), v2 (message)

data = pd.read_csv("spam.csv", encoding="latin-1")
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Convert labels to binary values
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

print("Dataset loaded successfully")
print(data.head())

# --------------------------------------------------
# 2. Data Split
# --------------------------------------------------
X = data['message']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------------------------
# 3. Text Vectorization (TF-IDF)
# --------------------------------------------------
vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=2
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# --------------------------------------------------
# 4. Train Models
# --------------------------------------------------

# Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
lr_model.fit(X_train_tfidf, y_train)

# Support Vector Machine
svm_model = LinearSVC(class_weight='balanced')
svm_model.fit(X_train_tfidf, y_train)

# --------------------------------------------------
# 5. Model Evaluation
# --------------------------------------------------

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    print(f"\n{model_name} Results")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    return y_pred

nb_pred = evaluate_model(nb_model, X_test_tfidf, y_test, "Naive Bayes")
lr_pred = evaluate_model(lr_model, X_test_tfidf, y_test, "Logistic Regression")
svm_pred = evaluate_model(svm_model, X_test_tfidf, y_test, "SVM")

# --------------------------------------------------
# 6. Confusion Matrix Visualization (SVM)
# --------------------------------------------------
cm = confusion_matrix(y_test, svm_pred)
plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix - SVM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()

# --------------------------------------------------
# 7. Important Spam Keywords (Naive Bayes)
# --------------------------------------------------
feature_names = vectorizer.get_feature_names_out()
spam_features = nb_model.feature_log_prob_[1]

spam_keywords = pd.DataFrame({
    'word': feature_names,
    'spam_score': spam_features
}).sort_values(by='spam_score', ascending=False)

print("\nTop 20 Spam-Indicating Keywords:")
print(spam_keywords.head(20))

# --------------------------------------------------
# 8. Real-Time Prediction Function (Using Best Model: SVM)
# --------------------------------------------------

def predict_spam(email_text):
    email_tfidf = vectorizer.transform([email_text])
    prediction = svm_model.predict(email_tfidf)
    return "Spam" if prediction[0] == 1 else "Ham"

# --------------------------------------------------
# 9. Test with Sample Emails
# --------------------------------------------------

sample_email_1 = "Congratulations! You have won a free lottery. Click now to claim your prize"
sample_email_2 = "Hi, are we still meeting tomorrow at 10 AM?"

print("\nSample Predictions")
print("Email 1:", predict_spam(sample_email_1))
print("Email 2:", predict_spam(sample_email_2))

# --------------------------------------------------
# End of Program
# --------------------------------------------------
