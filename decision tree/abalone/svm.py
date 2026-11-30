import pandas as pd
from sklearn.model_selection import train_test_split
from  sklearn.preprocessing import OneHotEncoder
from sklearn import svm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score,    f1_score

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

svm_linear = svm.SVC(kernel = 'linear')
svm_linear.fit(X_train, y_train)
predictions = svm_linear.predict(X_val)
ac = accuracy_score(y_test, predictions)
print(ac)

svm_linear = svm.SVC(kernel = 'poly')
svm_linear.fit(X_train, y_train)
predictions = svm_linear.predict(X_val)
ac = accuracy_score(y_test, predictions)
print(ac)

svm_linear = svm.SVC(kernel = 'sigmoid')
svm_linear.fit(X_train, y_train)
predictions = svm_linear.predict(X_val)
ac = accuracy_score(y_test, predictions)
print(ac)