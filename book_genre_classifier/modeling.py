from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

def train_models(X_train, y_train):
    """Trains multiple classifiers with GridSearchCV"""
    lr_cvalues = [10**i for i in range(-5, 5)]
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(),
        'Decision Tree': DecisionTreeClassifier(),
        'GBDT': GradientBoostingClassifier()
    }

    param_grids = {
        'Logistic Regression': {'C': lr_cvalues},
        'Random Forest': {'max_depth':[10,20,30], 'n_estimators':[10,20,30,40]},
        'Decision Tree': {'max_depth':[4,8,12,32], 'min_samples_leaf':[25,50,75]},
        'GBDT': {'max_depth':[2,4], 'n_estimators':[100,150]}
    }

    best_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        grid = GridSearchCV(model, param_grids[name], cv=3, scoring='accuracy', verbose=2)    
        grid.fit(X_train, y_train)
        best_models[name] = grid.best_estimator_
        
    return best_models