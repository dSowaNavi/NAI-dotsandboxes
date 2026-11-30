from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score,    f1_score
import matplotlib.pyplot as plt
import seaborn as sns

def generate_metrics(name, test_data, model_prediction):
    accuracy = accuracy_score(test_data, model_prediction)
    precision = precision_score(test_data, model_prediction, average='weighted', zero_division=0)
    recall = recall_score(test_data, model_prediction, average='weighted')
    cm = confusion_matrix(test_data, model_prediction)
    f1 = f1_score(test_data, model_prediction, average='weighted')

    return name, accuracy, precision, recall, f1



