import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import joblib
from seq2seq_model import Encoder, Decoder, Seq2Seq
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# parameters
INPUT_DIM = 1
OUTPUT_DIM = 1
HIDDEN_DIM = 64
NUM_LAYERS = 1
INPUT_WINDOW = 14
OUTPUT_WINDOW = 7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load test data and scaler
X_test = torch.load("processed/X_test.pt")
y_test = torch.load("processed/y_test.pt")

scaler = joblib.load("processed/scaler.save")  # inverse normalization

# load trained model
encoder = Encoder(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS)
decoder = Decoder(OUTPUT_DIM, HIDDEN_DIM, NUM_LAYERS)
model = Seq2Seq(encoder, decoder, DEVICE, OUTPUT_WINDOW).to(DEVICE)

model.load_state_dict(torch.load("best_seq2seq_model.pt"))
model.eval()

# make prediction on the test set
with torch.no_grad():
    X_test = X_test.to(DEVICE)
    predictions = model(X_test, target=None, teacher_forcing_ratio=0)

# inverse scaling: convert predictions and ground truth back to original case numbers
pred_np = predictions.cpu().numpy().reshape(-1, 1)
true_np = y_test.cpu().numpy().reshape(-1, 1)

pred_orig = scaler.inverse_transform(pred_np)
true_orig = scaler.inverse_transform(true_np)

# evaluation using MAE and RMSE
mae = mean_absolute_error(true_orig, pred_orig)
rmse = root_mean_squared_error(true_orig, pred_orig)

print(f"MAE: {mae}")
print(f"RMSE: {rmse}")

# example visualization
n_examples = 5
for i in range(n_examples):
    plt.figure()
    start = i * OUTPUT_WINDOW
    end = (i + 1) * OUTPUT_WINDOW

    plt.plot(true_orig[start:end], label="Ground Truth", marker="o")
    plt.plot(pred_orig[start:end], label="Prediction", marker="x")
    plt.title("Daily Forecast")
    plt.xlabel("Day")
    plt.ylabel("Case Count")
    plt.legend()
    plt.grid(True)
    plt.show()