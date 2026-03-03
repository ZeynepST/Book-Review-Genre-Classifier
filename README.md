# Book Review Genre Classifier

This project implements a complete NLP classification pipeline that predicts a book review’s genre using TF-IDF features and multiple machine learning models.

The project is structured as a modular Python package and demonstrates preprocessing, feature engineering, hyperparameter tuning, and model evaluation.

---

## Project Overview

The dataset consists of book reviews. Since the dataset does not include predefined genre labels, a rule-based keyword system is used to generate proxy genre labels for seven categories:

- Romance  
- Sci-Fi  
- Historical  
- Fantasy  
- Children  
- Thriller  
- Adventure  

These generated labels are then used to train and compare supervised machine learning models.

This setup allows evaluation of different classifiers within a controlled NLP pipeline.

---

## Pipeline

### 1. Text Preprocessing
Reviews are tokenized and normalized using `gensim.utils.simple_preprocess`, which:
- Converts text to lowercase  
- Removes punctuation  
- Removes short tokens  

### 2. Label Generation
A keyword dictionary assigns each review a genre based on token frequency.

**Note:** These labels are heuristic-generated and not human-annotated.

### 3. Feature Engineering
Reviews are converted into numerical feature vectors using TF-IDF (Term Frequency–Inverse Document Frequency).

### 4. Model Training
Four models are trained using `GridSearchCV` with cross-validation:

- Logistic Regression  
- Random Forest  
- Decision Tree  
- Gradient Boosting (GBDT)  

### 5. Evaluation
Models are evaluated using:

- Accuracy  
- Balanced Accuracy  

Balanced accuracy is included to account for potential class imbalance.

---

## Project Structure

```
Book-Review-Genre-Classifier/
│
├── data/
│   └── BookReviewsDataSet.csv
│
├── book_genre_classifier/
│   ├── preprocessing.py
│   ├── features.py
│   ├── modeling.py
│   ├── evaluation.py
│   └── predict.py
│
├── main.py
├── requirements.txt
└── README.md
```

This project is modularized to separate preprocessing, feature extraction, modeling, and evaluation logic.

## Installation
To run the application locally, follow these steps:
  1. **Clone the repository**
      ```bash
      git clone https://github.com/ZeynepST/Book-Review-Genre-Classifier.git
      cd Book-Review-Genre-Classifier
      ```
  2. **Install dependencies**
     ```bash
     pip install -r requirements.txt
     ```
## How to Run
  1. **Run the Pipeline**
     ```bash
     python main.py
     ```
This script will:
- Load and preprocess the dataset
- Generate heuristic genre labels
- Train multiple models using cross-validation
- Print the best-performing model based on accuracy metrics

## Design Decisions
- Modular project structure for maintainability
- Cross-validation used to reduce overfitting
- Balanced accuracy included to evaluate class imbalance