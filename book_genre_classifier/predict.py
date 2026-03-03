import pandas as pd
from .preprocessing import tokenize_text
import gensim

def preprocess_single_review(review_text):
    return gensim.utils.simple_preprocess(str(review_text))

def predict_genre(review_text, model, vectorizer):
    """
    Takes raw review text and returns predicted genre.
    """
    tokens = preprocess_single_review(review_text)
    vectorized = vectorizer.transform([tokens])
    prediction = model.predict(vectorized)
    return prediction[0]