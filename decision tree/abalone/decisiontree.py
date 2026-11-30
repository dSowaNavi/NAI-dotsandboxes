import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, KFold
from  sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_absolute_error
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier

from abalone.metrics import generate_metrics

# read csv data
abalone_data = pd.read_csv('../data/abalone.csv')
#  specify features X and target y

# encoder categorical values to a boolean
label_encoder = OneHotEncoder(sparse_output=False)
categorical_columns = abalone_data.select_dtypes(include=['object']).columns
encoded_data = label_encoder.fit_transform(abalone_data[categorical_columns])
encoded_df = pd.DataFrame(encoded_data, columns = label_encoder.get_feature_names_out(categorical_columns))
final_df = pd.concat([abalone_data.drop(columns=categorical_columns), encoded_df], axis = 1)

X = final_df.drop(columns='Rings')
y = final_df['Rings']

# split the data in an 80-20 ratio. 80% goes to training and validating, 20% goes to testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size = 0.25, random_state = 42)

rf_model = RandomForestClassifier(
    random_state = 42,
    max_features='sqrt',
    min_samples_split=50,
    bootstrap=False,
    max_depth=15,
    min_samples_leaf=4,
    n_estimators=50,
    n_jobs=-1
)
#rf_model.fit(X_train, y_train)
#rf_pred = rf_model.predict(X_test)
#rf_metrics = generate_metrics("random forest", y_test, rf_pred)
#print(rf_metrics)

rfr_model = RandomForestRegressor(
random_state = 42,
    max_features='sqrt',
    min_samples_split=50,
    bootstrap=False,
    max_depth=15,
    min_samples_leaf=4,
    n_estimators=50,
    n_jobs=-1
)
#rfr_model.fit(X_train, y_train)
#rfr_pred = rfr_model.predict(X_test)
#rfr_metrics = generate_metrics("random forest regression", y_test, rfr_pred)
#print(mean_absolute_error(y_test, rfr_pred))

dtc = DecisionTreeClassifier(
    max_features='sqrt',
        min_samples_split=50,
        max_depth=15,
        min_samples_leaf=4
)
dtc.fit(X_train, y_train)
dtc_pred = dtc.predict(X_test)
dtc_metrics = generate_metrics("dtc", y_test, dtc_pred)
print(dtc_metrics)

# Example input data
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

dtc_example_pred = dtc.predict(example_abalone)
print(dtc_example_pred)