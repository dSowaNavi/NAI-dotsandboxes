import pandas as pd
from sklearn.model_selection import train_test_split
from  sklearn.preprocessing import OneHotEncoder

"""
Functions stored here read and prepare the training data to be used for machine learning.
"""

def prep_abalone_data():
    """
    This function prepares the abalone data set.
    First it reads it into a dataframe.
    Then it encodes the categorical value "Sex" to a numerical one using the OneHotEncoder method.
    Lastly it splits it into test and training and returns it.
    """
    # read csv data
    abalone_data = pd.read_csv('data/abalone.csv')

    # encode categorical values using OneHotEncoder method
    label_encoder = OneHotEncoder(sparse_output=False)
    categorical_columns = abalone_data.select_dtypes(include=['object']).columns
    encoded_data = label_encoder.fit_transform(abalone_data[categorical_columns])
    encoded_df = pd.DataFrame(encoded_data, columns = label_encoder.get_feature_names_out(categorical_columns))
    final_df = pd.concat([abalone_data.drop(columns=categorical_columns), encoded_df], axis = 1)

    X = final_df.drop(columns='Rings')
    y = final_df['Rings']

    # split the data in an 80-20 ratio. 80% goes to training , 20% goes to testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

    return X_train, X_test, y_train, y_test

def prep_heart_data():
    """
    This function prepares the heart data set.
    First it reads it into a dataframe.
    As the heart dataset does not have any categorical nor missing values,
    the dataset is immediately split and returned.
    """
    # read csv data
    heart_data = pd.read_csv('data/heart.csv')
    #  specify features X and target y

    X = heart_data.drop(columns='target')
    y = heart_data['target']

    # split the data in an 80-20 ratio. 80% goes to training , 20% goes to testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test