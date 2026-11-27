
import joblib
import re

# Load trained model
model = joblib.load("models/movie_genre_model.pkl")


# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Get movie plot from user
plot = input("Enter movie plot: ")

# Clean plot
plot = clean_text(plot)

# Predict genre
prediction = model.predict([plot])

print("\nPredicted Movie Genre:", prediction[0])
