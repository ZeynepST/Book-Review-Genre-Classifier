from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize(X_train, X_test, tokenizer=None):
    """Transforms tokenized text to TF-IDF features"""
    vectorizer = TfidfVectorizer(analyzer='word', tokenizer=tokenizer,
                                 preprocessor=None, lowercase=False)
    vectorizer.fit(X_train)
    X_train_tfidf = vectorizer.transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    return X_train_tfidf, X_test_tfidf, vectorizer