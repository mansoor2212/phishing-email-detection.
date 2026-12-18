import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load the file
df = pd.read_csv("Ling.csv")

# 2. Combine subject and body into one text column
df["text"] = df["subject"].fillna("").astype(str) + " " + df["body"].fillna("").astype(str)

# 3. Make sure the label is a number (1 = phishing, 0 = safe)
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)

print("Total emails:", len(df))
print("Phishing (1):", (df["label"] == 1).sum())
print("Safe (0):", (df["label"] == 0).sum())

# 4. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42)

# 5. Turn the text into numbers
vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 6. Train the model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 7. Show accuracy and confusion matrix
predictions = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

# 8. Test with your own email
new_email = input("Paste an email to check: ")
result = model.predict(vectorizer.transform([new_email]))[0]
print("Result:", "Phishing" if result == 1 else "Safe")
