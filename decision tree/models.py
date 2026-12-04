from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn import svm

def decision_tree(X_train, y_train):
    """
    This function creates a decision tree model and trains it on the given data.
    It returns the trained model.
    """
    dtc = DecisionTreeClassifier(
        max_features='sqrt',
        min_samples_split=50,
        max_depth=15,
        min_samples_leaf=4
    )
    dtc.fit(X_train, y_train)
    return dtc

def random_forest(X_train, y_train):
    """
      This function creates a random forest model and trains it on the given data.
      It returns the trained model.
      """
    rf_model = RandomForestClassifier(
        random_state=42,
        max_features='sqrt',
        min_samples_split=50,
        bootstrap=False,
        max_depth=15,
        min_samples_leaf=4,
        n_estimators=50,
        n_jobs=-1
    )
    # train random forest model
    rf_model.fit(X_train, y_train)

    return rf_model

def support_vector_machine(kernel_type, X_train, y_train, regularization = 1, gamma = "auto", degree = 2):
    """
      This function creates a svm based on given parameters and trains it on the given data.
      It returns the trained model.
      """
    svm_i = svm.SVC(kernel=kernel_type, C=regularization, gamma=gamma, degree=degree)
    svm_i.fit(X_train, y_train)

    return svm_i