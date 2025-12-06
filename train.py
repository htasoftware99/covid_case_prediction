import torch
import torch.nn as nn  
import torch.optim as optim 
from torch.utils.data import TensorDataset, DataLoader
from seq2seq_model import Encoder, Decoder, Seq2Seq
import os

BATCH_SIZE = 32
INPUT_DIM = 1  
HIDDEN_DIM = 64  
NUM_LAYERS = 1  
OUTPUT_DIM = 1  
OUTPUT_WINDOW = 7 
LEARNING_RATE = 0.001
EPOCHS = 50
TEACHER_FORCING_RATIO = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load processed tensors
X_train = torch.load("processed/X_train.pt")
y_train = torch.load("processed/y_train.pt")
X_test = torch.load("processed/X_test.pt")
y_test = torch.load("processed/y_test.pt")

# Create DataLoader for batch training
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Build the Seq2Seq model
encoder = Encoder(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS)
decoder = Decoder(OUTPUT_DIM, HIDDEN_DIM, NUM_LAYERS)
model = Seq2Seq(encoder, decoder, DEVICE, OUTPUT_WINDOW).to(DEVICE)

# Loss function and optimizer
criterion = nn.MSELoss()  # Mean Squared Error loss
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Training loop
best_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()  # set the model to training mode
    total_loss = 0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        optimizer.zero_grad()

        # Forward pass: generate predictions
        output = model(
            src=batch_x,
            target=batch_y,
            teacher_forcing_ratio=TEACHER_FORCING_RATIO
        )

        # Compute loss
        loss = criterion(output, batch_y)

        # Backpropagation and optimization step
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.6f}")

    # Save best-performing model
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "best_seq2seq_model.pt")
        print("New best model saved.")