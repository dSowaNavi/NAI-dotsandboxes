from sklearn.model_selection import  GridSearchCV


"""
The grid search function aids in finding the best parameters to use  for a machine learning model. 
This function iterates over various variables and trains a model using them to determine best possible parameters to use.
This function was used when choosing parameters for the random forest model.
"""
def grid_search(ml_model, X_train, y_train):

    param_grid = {
        'n_estimators': [1, 5, 10, 50, 100, 300],
        'max_depth': [None, 2, 5, 10, 15, 20, 30],
        'max_features': [ 'sqrt', 'log2', None],
        'min_samples_split': [ 2, 5, 10, 20, 50],
        'min_samples_leaf': [ 2, 4, 5, 10, 20, 50],
        'bootstrap': [True, False],
    }

    grid_search = GridSearchCV(ml_model, param_grid = param_grid, cv=10,  scoring = 'accuracy', n_jobs = -1, verbose = 0)

    grid_search.fit(X_train, y_train)

    print("Best params: ", grid_search.best_params_)
    print("Best score: ", grid_search.best_score_)
    print("Best rf: ", grid_search.best_estimator_)

