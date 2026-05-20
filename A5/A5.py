from datasets import load_dataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# DNN Class
class Regressor(nn.Module):

    def __init__(self, dim):
        super(Regressor, self).__init__()
        # 3 linear neuron layers mapping from 11 to 1
        self.f1 = nn.Linear(dim, 64)
        self.f2 = nn.Linear(64,32)
        self.f3 = nn.Linear(32, 1)
        # Delinearization
        self.relu = nn.ReLU()

    def forward(self, x):
        # Forward pass through layers
        x = self.relu(self.f1(x))
        x = self.relu(self.f2(x))
        return self.f3(x)

# Load Dataset and convert to pandas
dataset = load_dataset("codesignal/wine-quality",split="red", token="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") 
df = dataset.to_pandas()

# Drop output feature from training split and get as separate array
x = df.drop(columns=["quality"]).values
y = df["quality"].values

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(x)

# Test-train split
x_train, x_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Tensor conversion
x_train = torch.FloatTensor(x_train)
y_train = torch.FloatTensor(y_train).view(-1, 1)

x_val = torch.FloatTensor(x_val)
y_val = torch.FloatTensor(y_val).view(-1, 1)

# Setup model, loss function, and optimizer
model = Regressor(x_train.shape[1])
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Loss logs and number of passes
epochs = 1000
train_losses = []
val_losses = []

# Training loop
for epoch in range(epochs):
    
    model.train()

    # Get loss function
    outputs = model(x_train)
    loss = criterion(outputs, y_train)

    # Backwards pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Log losses
    train_losses.append(loss.item())

    # Evaluate
    model.eval()
    with torch.no_grad():
        val_outputs = model(x_val)
        val_loss = criterion(val_outputs, y_val)
        val_losses.append(val_loss.item())

    # Print epoch data for each 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {loss.item():.4f} "
              f"Val Loss: {val_loss.item():.4f}")

# Evaluate model and flatten output
model.eval()
with torch.no_grad():
    predictions = model(x_val).numpy().flatten()

y_true = y_val.numpy().flatten()

# Get and display metrics
mse = mean_squared_error(y_true, predictions)
mae = mean_absolute_error(y_true, predictions)
mape = np.mean(np.abs((y_true - predictions) / y_true)) * 100

print("\n--- Evaluation Metrics ---")
print(f"MSE : {mse:.4f}")
print(f"MAE : {mae:.4f}")
print(f"MAPE: {mape:.2f}%")

# Plot train/validation loss
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training & Validation Loss")
plt.legend()
plt.show()


# Plot predicted vs actual data 
plt.figure()
plt.scatter(y_true, predictions, alpha=0.5)
plt.xlabel("Actual Quality")
plt.ylabel("Predicted Quality")
plt.title("Predicted vs Actual Wine Quality")
plt.show()



