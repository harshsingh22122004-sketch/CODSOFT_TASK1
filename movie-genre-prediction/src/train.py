
import pandas as pd
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# 1. Load dataset
df = pd.read_csv("data/dataset.csv")

print("Dataset loaded!")
print(df.head())

# Change these column names if your dataset uses different names
TEXT_COLUMN = "Description"
GENRE_COLUMN = "Genre"

# 2. Remove missing values
df = df.dropna(subset=[TEXT_COLUMN, GENRE_COLUMN])

df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
df[GENRE_COLUMN] = df[GENRE_COLUMN].astype(str)

# 3. Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df[TEXT_COLUMN] = df[TEXT_COLUMN].apply(clean_text)

# Remove empty descriptions
df = df[df[TEXT_COLUMN].str.len() > 0]

X = df[TEXT_COLUMN]
y = df[GENRE_COLUMN]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Create machine learning pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

# 6. Train model
print("Training model...")

model.fit(X_train, y_train)

print("Training completed!")

# 7. Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 8. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/movie_genre_model.pkl")

print("\nModel saved successfully!")

# 9. Test sample movie plot
sample_plot = """
A detective investigates a mysterious murder
and discovers a dangerous criminal organization.
"""

prediction = model.predict([clean_text(sample_plot)])

print("\nSample Movie Plot:")
print(sample_plot)

print("Predicted Genre:", prediction[0])
