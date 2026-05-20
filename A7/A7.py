import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from torch.utils.data import DataLoader
import numpy as np
from datasets import load_dataset
import matplotlib.pyplot as plt
from torchvision import transforms

class CNN(nn.Module):
    def __init__(self):
        
        super(CNN, self).__init__()
        
        # Convolution Layers
        self.cv1 = nn.Conv2d(1, 32, 3)
        self.cv2 = nn.Conv2d(32, 64, 3)

        # Max pool
        self.pool = nn.MaxPool2d(2,2)

        # Fully connected layers
        self.fc1 = nn.Linear(64*5*5, 128)
        self.fc2 = nn.Linear(128, 10)

        # Droput
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):

        # Convolution blocks
        x = self.pool(F.leaky_relu(self.cv1(x)))
        x = self.pool(F.leaky_relu(self.cv2(x)))

        # Fully connected block + dropout
        x = x.view(x.size(0), -1)
        x = F.leaky_relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x

def train():
    
    # Load dataset and get splits
    dataset = load_dataset("ylecun/mnist", token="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")
    train = dataset["train"]
    test = dataset["test"]

    to_tensor = transforms.ToTensor()

    # Normalize data to 0-1
    def normalize(x):
        x["image"] = to_tensor(x["image"]) 
        return x

    train = train.map(normalize)
    test = test.map(normalize)

    # Reformat
    train.set_format("torch", columns=["image", "label"])
    test.set_format("torch", columns=["image", "label"])

    # Get batch loaders
    train_loader = DataLoader(train, batch_size=64, shuffle=True)
    test_loader = DataLoader(test, batch_size=64)

    model = CNN()

    epochs = 25

    # Get optimizer and loss function
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001)

    train_losses = []
    test_losses = []

    # Training loop
    for epoch in range(epochs):

        model.train()
        train_loss = []

        # Batching loop
        for batch in train_loader:

            images = batch["image"].to("cpu")
            labels = batch["label"].to("cpu")

            # Optimize and train
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())

        avg_train = sum(train_loss) / len(train_loss)
        train_losses.append(avg_train)

        model.eval()
        val_loss = []

        # Get metrics
        with torch.no_grad():
            for batch in test_loader:

                images = batch["image"].to("cpu")
                labels = batch["label"].to("cpu")

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss.append(loss.item())

        avg_val = sum(val_loss) / len(val_loss)
        test_losses.append(avg_val)

        print(f"Epoch {epoch+1}/{epochs} | Train: {avg_train:.4f} | Val: {avg_val:.4f}")

    model.eval()
    correct = 0
    total = 0

    model.eval()

    all_preds = []
    all_labels = []

    # Final testing
    with torch.no_grad():
        for batch in test_loader:

            images = batch["image"].to("cpu")
            labels = batch["label"].to("cpu")

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Classification report
    print("\n--- Classification Report ---")
    print(classification_report(all_labels, all_preds))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    print("\n--- Confusion Matrix ---")
    print(cm)

    # Heatmap
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    #plt.title("Confusion Matrix Heatmap")
    plt.show()

    # Loss curves
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("CrossEntropy Loss")
    #plt.title("Training & Validation Loss")
    plt.legend()
    plt.show()

    return model
            

model = train()


    

