from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, \
    f1_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns

def generate_metrics(name, test_data, model_prediction):
    """
    This function  returns metrics for passed machine learning model.
    It returns accuracy, precision, recall, and f1.
    The confusion matrix is stored as an image in /output
    """
    accuracy = accuracy_score(test_data, model_prediction)
    precision = precision_score(test_data, model_prediction, average='weighted', zero_division=0)
    recall = recall_score(test_data, model_prediction, average='weighted')
    f1 = f1_score(test_data, model_prediction, average='weighted')

    # create a confusion matrix graph and save to file
    cm = confusion_matrix(test_data, model_prediction)
    display = ConfusionMatrixDisplay(confusion_matrix=cm)
    display.plot(cmap='Blues')
    plt.title(f'{name} Confusion Matrix')
    plt.savefig(f"output/{name}.png")

    return name, accuracy, precision, recall, f1


def print_metrics(metric):
    """
    Simple function that prints out the metrics
    """
    print(f"Name: {metric[0]}, accuracy: {metric[1]}, precision: {metric[2]}, recall: {metric[3]}, f1: {metric[4]}")
