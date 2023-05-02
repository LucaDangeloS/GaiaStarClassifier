from sklearn.model_selection import cross_val_score, GridSearchCV, train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.svm import SVR
import numpy as np

# Define your search space for hyperparameters


def build_approach_1():
    return {
        'C': [0.01, 0.1, 1, 10], 
        'degree': [2, 3],
        'gamma': [1, 0.1],
        'kernel': ['linear', 'rbf', 'poly']
    }


def train(training_x, val_x, training_y, val_y, build_model_fn, jobs, random_state=None):
    cv_folds = 8
    merged_x = np.concatenate((training_x, val_x), axis=0)
    merged_y = np.concatenate((training_y, val_y), axis=0)

    results = {}
    best_params = {}
    best_estimators = {}
    best_scores = {}

    for i in range(merged_y.shape[1]):
        print(f'Running trainig for target output value {i}...')
        model = SVR()

        grid = GridSearchCV(
            model, 
            param_grid=build_model_fn(), 
            cv=cv_folds,
            scoring='neg_mean_absolute_error',
            verbose=3,
            refit=True,
            n_jobs=-1,
            error_score='raise',
            return_train_score=True,
        )
    
        grid.fit(merged_x, merged_y[:, i])

        results[i] = grid.cv_results_
        best_params[i] = grid.best_params_
        best_estimators[i] = grid.best_estimator_
        best_scores[i] = grid.best_score_

    return results, best_params, best_estimators, best_scores