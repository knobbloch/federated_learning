"""pytorchexample: A Flower / PyTorch app."""

import torch
import torch.nn as nn
import torch.nn.functional as F
#from datasets import load_dataset
#from flwr_datasets import FederatedDataset
#from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Compose, Normalize, ToTensor
from torchvision import datasets, transforms
import random
import numpy as np

from torchvision.transforms import Compose, ToTensor, Normalize, Grayscale, Resize

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # вход 1 канал (ч/б), выход 6 каналов, ядро 5x5
        self.conv1 = nn.Conv2d(1, 32, 5)
        self.pool = nn.MaxPool2d(2, 2) # MaxPooling уменьшение размера в 2 раза
        self.conv2 = nn.Conv2d(32, 64, 5) # Второй сверточный слой

        # После conv2 + pool размер тензора:
        # 28x28 → conv1(5) → 24x24 → pool → 12x12
        # → conv2(5) → 8x8 → pool → 4x4
        # 64 каналов * 4 * 4 = 1024 элементов на один объект
        self.fc1 = nn.Linear(64 * 4 * 4, 256) # Первый полностью связанный слой (FC)
        self.fc2 = nn.Linear(256, 128) #Второй FC слой
        self.fc3 = nn.Linear(128, 47) # для balanced

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 28x28 → 24x24 → pool → 12x12
        x = self.pool(F.relu(self.conv2(x)))  # 12x12 → 8x8 → pool → 4x4
        x = x.view(-1, 64 * 4 * 4)           # flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


fds = None  # Cache FederatedDataset

#pytorch_transforms = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

pytorch_transforms = Compose([
    Grayscale(), 
    Resize((28,28)),
    ToTensor(),
    Normalize((0.1751,), (0.3332,))
])


def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
    return batch


def load_data(partition_id: int, num_partitions: int, batch_size=32, alpha=100.0):
    """Load EMNIST Digits and split IID between clients."""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1751,), (0.3332,))
    ])

    train_dataset = datasets.EMNIST(
        root="./data",
        split="balanced",  
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.EMNIST(
        root="./data",
        split="balanced",
        train=False,
        download=True,
        transform=transform
    )
    # non-IID разбиение train между клиентами
    client_indices = dirichlet_split(train_dataset, num_partitions, alpha=alpha)
    train_subset = Subset(train_dataset, client_indices[partition_id])

    # IID разбиение train между клиентами 
    """total_len = len(train_dataset)
    start = int(partition_id * total_len / num_partitions)
    end   = int((partition_id + 1) * total_len / num_partitions)

    train_subset = Subset(train_dataset, range(start, end))"""

    trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return trainloader, testloader



def load_centralized_dataset():
    """Load the entire MNIST test set from local folder."""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1751,), (0.3332,))
    ])

    # Загружаем весь тестовый датасет
    test_dataset = datasets.EMNIST(
        root="./data",
        split="balanced",
        train=False,
        download=True,
        transform=transform
    )

    # DataLoader с фиксированным batch_size
    testloader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    return testloader


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    set_seed(42)
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    avg_trainloss = running_loss / (len(trainloader) * epochs)
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    set_seed(42)
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy


def dirichlet_split(dataset, num_clients, alpha=0.5, seed=42):
    np.random.seed(seed)
    labels = np.array(dataset.targets)
    num_classes = len(np.unique(labels))
    
    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]
    client_indices = [[] for _ in range(num_clients)]
    
    for c in range(num_classes):
        np.random.shuffle(class_indices[c])
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        splits = (np.cumsum(proportions) * len(class_indices[c])).astype(int)[:-1]
        splits_indices = np.split(class_indices[c], splits)
        for i, idx in enumerate(splits_indices):
            client_indices[i].extend(idx.tolist())
    
    return client_indices
