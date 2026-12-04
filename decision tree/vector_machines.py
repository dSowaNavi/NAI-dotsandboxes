import pandas as pd
from data.prepare_data import prep_abalone_data, prep_heart_data
from metrics import generate_metrics, print_metrics

from sklearn import svm

from sklearn.metrics import accuracy_score

"""
In this file the svm are given the training data of abalone data set and heart dataset.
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


# abalone
X_train_a, X_test_a, y_train_a, y_test_a = prep_abalone_data()
X_train_h, X_test_h, y_train_h, y_test_h = prep_heart_data()

svm_linear = svm.SVC(kernel='linear', C= 1)
svm_linear.fit(X_train_a, y_train_a)
prediction = svm_linear.predict(X_test_a)
metric = generate_metrics("Abalone linear svm", y_test_a, prediction)
print_metrics(metric)

svm_linear_h = svm.SVC(kernel='linear', C= 1)
svm_linear_h.fit(X_train_h, y_train_h)
prediction_h = svm_linear_h.predict(X_test_h)
metric_h = generate_metrics("Heart linear svm", y_test_h, prediction_h)
print_metrics(metric_h)

abalone_prediction = svm_linear.predict(example_abalone)
heart_prediction = svm_linear_h.predict(example_heart)
print(f"SVM linear prediction for abalone dataset {abalone_prediction}")
print(f"SVM linear prediction for heart dataset {heart_prediction}")