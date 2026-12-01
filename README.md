# SunilMovieReview
Day 1-4 AI/ML project

Movie Review Sentiment Analysis
A Natural Language Processing (NLP) project that classifies IMDB movie
reviews as positive or negative. The project compares a
traditional machine-learning approach (TF-IDF + Logistic Regression)
with a deep-learning approach (LSTM), then provides an interactive
review analyser using Streamlit.
Project Overview
- Problem: Binary sentiment classification of movie reviews.
- Dataset: IMDB Dataset of 50K Movie
  Reviews
- Input: A written movie review.
- Output: Positive or Negative sentiment.
Project Objectives
1. Explore and understand the IMDB review dataset.
2. Analyse sentiment distribution and review lengths.
3. Clean review text and prepare it for modelling.
4. Train a TF-IDF + Logistic Regression baseline.
5. Train an LSTM model using Keras.
6. Evaluate and compare model performance.
7. Build a Streamlit application for interactive predictions.
Dataset
The dataset contains 50,000 labelled movie reviews with two columns:

  Column        Description
  review      Text of the movie review
sentiment   Review label: positive or negative

Download the CSV file from Kaggle and place it in the project directory,
for example:
dataset/IMDB Dataset.csv
Do not commit the dataset to GitHub unless its licence and the
repository's data policy permit it. You can instead provide the Kaggle
download link.
Technologies and Libraries
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- TensorFlow / Keras
- NLTK or another tokenization utility, if used
- Streamlit
- Joblib or Pickle for saving the TF-IDF model and vectorizer
Project Roadmap
  Day                     Milestone               Activities
  Day 1                   Dataset understanding   Load data, inspect rows
and columns, check data
types, missing values,
duplicates, and
sentiment counts

  Day 2                   Exploratory Data        Explore sentiment
Analysis                distribution, calculate
review lengths, plot
histograms and boxplots

  Day 3                   Text preprocessing      Remove HTML tags, clean
text, lowercase text,
tokenize, and prepare
model inputs

  Day 4                   Model development       Train TF-IDF + Logistic
Regression and Keras
LSTM; evaluate and
compare results

Day 5                   Deployment and          Build the Streamlit
submission              review analyser,
prepare the report,
publish the GitHub
repository, and
demonstrate the project
Stretch goal: Compare the trained models with a pretrained Hugging
Face sentiment-analysis pipeline.
