# Movie Genre Prediction using Machine Learning

## Project Overview
This project uses Machine Learning and Natural Language Processing (NLP) to predict the genre of a movie based on its plot summary.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression

## Dataset
The model was trained on a dataset containing 54,214 movie plot descriptions and their corresponding genres.

## Model
TF-IDF is used to convert movie plot text into numerical features. Logistic Regression is then used to classify the movie into one of 27 genres.

## Model Performance
- Accuracy: 50.52%
- Training samples: 43,371
- Testing samples: 10,843

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python src/train.py
```

Run genre prediction:

```bash
python src/predict.py
```

## Project Structure

```text
movie-genre-prediction/
├── data/
│   └── dataset.csv
├── models/
│   └── movie_genre_model.pkl
├── src/
│   ├── train.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Conclusion
This project demonstrates the application of NLP and Machine Learning techniques to text classification and movie genre prediction.
