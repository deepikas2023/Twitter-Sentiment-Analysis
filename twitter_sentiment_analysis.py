import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("twitter_sentiment.csv")

# Features and labels
X = data["Tweet"]
y = data["Sentiment"]

# Convert text into numerical data
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test accuracy
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# User input
tweet = input("Enter a tweet: ")
tweet_vector = vectorizer.transform([tweet])

result = model.predict(tweet_vector)
print("Predicted Sentiment:", result[0])