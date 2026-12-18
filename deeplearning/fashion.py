import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import confusion_matrix
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt
import seaborn as sns


"""

this function contains the implementation of a deep learning model using pytorch
In this file the model is trained on the FashionMnist dataset provided by zalando in order ot be able to recognise different types of clothes from images
"""

# defining hyper parameters
batch_size = 64
num_epochs = 10
learning_rate = 0.01

# define transformations applied to input iamges
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


#  Download and load the FashionMNIST training and testing datasets
train_dataset = torchvision.datasets.FashionMNIST(root="./data/fashion", train=True, transform=transform , download=True)
test_dataset = torchvision.datasets.FashionMNIST(root="./data/fashion", train=False, transform=transform , download=True)

# create dataloaders
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False)


class Net(nn.Module):
    """
        This class defines a neural network
        It contains one input layers accepting 28^2 features which is the size of each image.
        one hidden layer with  512 layer and output of 10 logits.
        """
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        """
        Performs the forward pass of the neural network.
        ReLU activation functions are applied after each hidden layer.
        Returns a raw prediction logit
        """
        x = x.view(-1, 28 * 28)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Use gpu if possible, otherwise use cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# initialize the neural network to selected device
model = Net().to(device)

criterion = nn.CrossEntropyLoss()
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
    # enable training mode
    model.train()
    # keep track of metrics between batches
    running_loss = 0.0
    running_acc = 0.0

    # iterate over training batches and load features and target classes
    for i, (inputs, labels) in enumerate(train_loader):
        # move data to selected device
        inputs, labels = inputs.to(device), labels.to(device)
        # clear previous gradients
        optimizer.zero_grad()
        # pass features through the neural network
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        # calclulate loss
        loss.backward()
        # update current weights to teach the model
        optimizer.step()

        # update metrics
        running_loss += loss.item()
        running_acc += accuracy(outputs, labels)

        # print average accuracy and loss each 200 batches
        if (i + 1) % 200 == 0:
            print(
                f'Epoch {epoch}, Batch {i+1}, Loss: {running_loss / 200:.4f}, Accuracy: {running_acc / 200:.4f}')
            running_loss = 0.0
            running_acc = 0.0


def test(model, device, test_loader, criterion):
    """
        Function to test the model.
        the model's performance is evaluated
    """
    # enable evaluation mode for the model
    model.eval()
    test_loss = 0.0
    test_acc = 0.0
    # disable gradient calculations to reduce performance load
    with torch.no_grad():
        # iterate over testing batches
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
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

#grab a batch from the test data
samples, labels = next(iter(test_loader))
samples = samples.to(device)
outputs = model(samples)
_, preds = torch.max(outputs, 1)

# Evaluate model and collect predictions
model.eval()

all_labels = []
all_preds = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds.cpu().numpy())

# Calculate confusion matrix
cm = confusion_matrix(all_labels, all_preds)


class_names = test_dataset.classes

# create confusion matrix graph
plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('FashionMNIST Confusion Matrix')

plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig("./output/fashion/confusion_matrix.png")

# Display nine sample images with their actual and predicted labels
samples = samples.cpu().numpy()
fig, axes = plt.subplots(3, 3, figsize=(8, 8))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(samples[i].squeeze(), cmap='gray')
    ax.set_title(f'Label: {labels[i]}, Prediction: {preds[i]}')
    ax.axis('off')
plt.tight_layout()
plt.show()

