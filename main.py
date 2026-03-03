import pandas as pd
from sklearn.model_selection import train_test_split
from book_genre_classifier.preprocessing import tokenize_text, assign_genre
from book_genre_classifier.features import vectorize
from book_genre_classifier.modeling import train_models
from book_genre_classifier.evaluation import evaluate_models

# Load dataset
df = pd.read_csv('data/BookReviewsDataSet.csv')
df = tokenize_text(df, 'Review')
df['Genre'] = df['Review'].apply(assign_genre)

df.dropna(inplace=True)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(df['Review'], df['Genre'], test_size=0.25, random_state=42)

# Vectorize
X_train_vec, X_test_vec, vectorizer = vectorize(X_train, X_test, tokenizer=lambda x: x)

# Train models
models = train_models(X_train_vec, y_train)

# Evaluate
acc_scores, balanced_scores, predictions = evaluate_models(models, X_test_vec, y_test)

best_model = max(acc_scores, key=acc_scores.get)
best_balanced_model = max(balanced_scores, key=balanced_scores.get)

print(f'Best accuracy: {best_model} ({acc_scores[best_model]:.2f})')
print(f'Best balanced accuracy: {best_balanced_model} ({balanced_scores[best_balanced_model]:.2f})')