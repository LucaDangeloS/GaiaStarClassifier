from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor
import numpy as np

def build_approach_1():
    return {
        'criterion': ['absolute_error', 'poisson'],
        'max_depth': [None, 10, 50, 100],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }

def train(training_x, val_x, training_y, val_y, build_model_fn, jobs, random_state=None):
    model = DecisionTreeRegressor(random_state=random_state)
    cv_folds = 4
    merged_x = np.concatenate((training_x, val_x), axis=0)
    merged_y = np.concatenate((training_y, val_y), axis=0)
    params = build_model_fn()
    params['random_state'] = [random_state]

    grid = GridSearchCV(
        model, 
        param_grid=build_model_fn(), 
        cv=cv_folds,
        scoring='neg_mean_absolute_error',
        verbose=3,
        refit=True,
        n_jobs=jobs,
        error_score='raise',
        return_train_score=True,
    )
    
    grid.fit(merged_x, merged_y)
    return grid.cv_results_, grid.best_params_, grid.best_estimator_, grid.best_score_
