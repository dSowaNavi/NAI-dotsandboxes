import pandas as pd

from data.prepare_data import prep_abalone_data, prep_heart_data
from metrics import generate_metrics, print_metrics
from models import decision_tree, random_forest, support_vector_machine

"""
In this file the trees are given the training data of abalone data set and heart dataset.
First a decision tree and random forest is trained on the abalone data set then heart data set.
For each model their metrics are taken and shown in the console.
Lastly each model is called to predict from an example input.
"""


# Example input for heart dataset, expected result 0
example_heart = pd.DataFrame([{
    "age": 52,
    "sex": 1,
    "cp": 0,
    "trestbps": 125,
    "chol": 212,
    "fbs": 0,
    "restecg": 1,
    "thalach": 168,
    "exang": 9,
    "oldpeak": 1,
    "slope" : 2,
    "ca": 2,
    "thal" :3
}])

# Example input data for abalone dataset
example_abalone = pd.DataFrame([{
    "Length": 0.455,
    "Diameter": 0.365,
    "Height": 0.095,
    "Whole_weight": 0.514,
    "Shucked_weight": 0.2245,
    "Viscera_weight": 0.101,
    "Shell_weight": 0.15,
    "Sex_F": 0.0,
    "Sex_I": 0.0,
    "Sex_M": 1.0,
}])

# import data from the abalone data set
X_train_a, X_test_a, y_train_a, y_test_a = prep_abalone_data()
# Create and train a decision tree for abalone data set
abalone_dt = decision_tree(X_train_a, y_train_a)
dt_prediction_a = abalone_dt.predict(X_test_a)
dt_metrics_a = generate_metrics("Abalone decision tree", y_test_a, dt_prediction_a)
print_metrics(dt_metrics_a)

# Create and train a random forest for abalone data set
abalone_rf = random_forest(X_train_a, y_train_a)
rf_prediction_a = abalone_dt.predict(X_test_a)
rf_metrics_a = generate_metrics("Abalone Random Forest", y_test_a, dt_prediction_a)
print_metrics(rf_metrics_a)

# predict values for the example input
abalone_example_dt = abalone_dt.predict(example_abalone)
print(f"Decision tree prediction for abalone data set {abalone_example_dt}")
abalone_example_rf = abalone_rf.predict(example_abalone)
print(f"Random forest prediction for abalone data set {abalone_example_rf}")

# heart
X_train_h, X_test_h, y_train_h, y_test_h = prep_heart_data()

# Create a train a decision tree for abalone data set
heart_dt = decision_tree(X_train_h, y_train_h)
dt_prediction_h = heart_dt.predict(X_test_h)
dt_metrics_h = generate_metrics("Heart decision tree", y_test_h, dt_prediction_h)
print_metrics(dt_metrics_h)
# Create a train a random forest for abalone data set
heart_rf = random_forest(X_train_h, y_train_h)
rf_prediction_h = heart_rf.predict(X_test_h)
rf_metrics_h = generate_metrics("Heart Random Forest", y_test_h, dt_prediction_h)
print_metrics(rf_metrics_h)

heart_example_dt = heart_dt.predict(example_heart)
print(f"Decision tree prediction for heart data set {heart_example_dt}")
heart_example_rf = heart_rf.predict(example_heart)
print(f"Random forest prediction for heart data set {heart_example_rf}")