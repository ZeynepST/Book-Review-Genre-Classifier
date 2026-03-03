from sklearn.metrics import accuracy_score, balanced_accuracy_score

def evaluate_models(models, X_test, y_test):
    acc_scores = {}
    balanced_scores = {}
    predictions = {}

    for name, model in models.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        acc_scores[name] = accuracy_score(y_test, pred)
        balanced_scores[name] = balanced_accuracy_score(y_test, pred)
    return acc_scores, balanced_scores, predictions