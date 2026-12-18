import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import confusion_matrix, recall_score, precision_score, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, random_split, DataLoader
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

"""
this function contains the implementation of a deep learning model using pytorch
In this file the model is trained on the Heart dataset, in order to be able to predict if the patient has a heart disease. 
"""

# defining hyper parameters
batch_size = 32
num_epochs = 10
learning_rate = 0.01


# load from dataset and separate it into features and class labels
heart_data = pd.read_csv('data/heart.csv')
X = heart_data.drop(columns='target').values
y = heart_data['target'].values

#split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# normalise features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#convert numpy arrays into pytorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# creating a custom dataset for the model
class HeartDataset(Dataset):
    """
    Custom pytorch dataset for the heart classification problem
    It features two attributes, X: input feature tensor and y: binary target tensor
    """
    def __init__(self, X,y):
        self.X = X
        self.y = y
    def __len__(self):
        return len(self.X)
    def  __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# create testing and training datasets
train_dataset = HeartDataset(X_train, y_train)
test_dataset = HeartDataset(X_test, y_test)

#Create data loaders from heart dataset
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)


# define neural network
class Net(nn.Module):
    """
    This class defines a neural network
    It contains one input layers accepting 13 features.
    Three hidden layers with 64, 32, 16 neurons respectfully.
    And output layer with 1 logit
    """
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(13, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 16)
        self.fc4 = nn.Linear(16, 1)

    def forward(self, x):
        """
        Performs the forward pass of the neural network.
        ReLU activation functions are applied after each hidden layer.
        Returns a raw prediction logit
        """
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# Use gpu if possible, otherwise use cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# initialize the neural network to selected device
model = Net().to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

def accuracy(outputs, labels):
    """
    Calculates accuracy of the model using the logits.
    Logits are converted into probabilities
    """
    _, preds = torch.max(outputs, 1)
    return torch.sum(preds == labels).item() / len(labels)


def train(model, device, train_loader, criterion, optimizer, epoch):
    """
    Helper function to train the model.
    """
    #enable training mode
    model.train()

    # iterate over training batches and load features and target classes
    for i, (inputs, labels) in enumerate(train_loader):
        #move data to selected device
        inputs, labels = inputs.to(device), labels.to(device).unsqueeze(1)
        # clear previous gradients
        optimizer.zero_grad()
        #pass features through the neural network
        outputs = model(inputs)
        #calclulate loss
        loss = criterion(outputs, labels)
        loss.backward()
        # update current weights to teach the model
        optimizer.step()


def test(model, device, test_loader, criterion):
    """
    Function to test the model.
    the model's performance is evaluated
    """
    #enable evaluation mode for the model
    model.eval()
    test_loss = 0.0
    test_acc = 0.0
    #disable gradient calculations to reduce performance load
    with torch.no_grad():
        #iterate over testing batches
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device).unsqueeze(1)
            # generate predictions
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            test_acc += accuracy(outputs, labels)
    print(
        f'Test Loss: {test_loss / len(test_loader):.4f}, Test Accuracy: {test_acc / len(test_loader):.4f}')

# train and test the model for the number of epochs
for epoch in range(1, num_epochs + 1):
    train(model, device, train_loader, criterion, optimizer, epoch)
    test(model, device, test_loader, criterion)


# evaluate model metrics
model.eval()
all_labels = []
all_preds = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)

        # Generate prediction logits.
        outputs = model(inputs)

        # Convert logits into probabilities.
        probabilities = torch.sigmoid(outputs)

        # Classify using a threshold of 0.5.
        predictions = (probabilities >= 0.5).int()

        # Collect actual and predicted labels.
        all_labels.extend(labels.numpy())
        all_preds.extend(predictions.cpu().numpy().flatten())

# calculate metrics
cm = confusion_matrix(all_labels, all_preds)
final_accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds)
recall = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)
print("Metrics of an machine learning model for the heart dataset:")
print(f"Accuracy: {final_accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

# create and save a confusion matrix graph
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Heart Disease', 'Heart Disease'],
    yticklabels=['No Heart Disease', 'Heart Disease']
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Heart Disease Confusion Matrix')

plt.tight_layout()
plt.savefig("./output/heart/confusion_matrix.png")