import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch
import os
import joblib

input_window = 14 
output_window = 7 
seed = 42
test_ratio = 0.2 

df = pd.read_csv("spain_new_cases.csv")
print(df.head())

data = df["new_cases"].values.astype("float32")

data = data.reshape(-1, 1)

scaler = MinMaxScaler()
normalized_data = scaler.fit_transform(data)

X = []
Y = [] 

total_window = input_window + output_window
for i in range(len(normalized_data) - total_window):
    x = normalized_data[i : i + input_window]
    y = normalized_data[i + input_window : i + total_window]
    X.append(x)
    Y.append(y)

X = np.array(X) 
Y = np.array(Y) 

print(f"Total Case Number: {X.shape}")

np.random.seed(seed)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)

split = int(X.shape[0] * (1 - test_ratio)) 
train_idx, test_idx = indices[:split], indices[split:]

X_train, y_train = X[train_idx], Y[train_idx]
X_test, y_test = X[test_idx], Y[test_idx]

X_train_tensor = torch.from_numpy(X_train).float()
y_train_tensor = torch.from_numpy(y_train).float()
X_test_tensor = torch.from_numpy(X_test).float()
y_test_tensor = torch.from_numpy(y_test).float()

os.makedirs("processed", exist_ok=True)

torch.save(X_train_tensor, "processed/X_train.pt")
torch.save(y_train_tensor, "processed/y_train.pt")
torch.save(X_test_tensor, "processed/X_test.pt")
torch.save(y_test_tensor, "processed/y_test.pt")

joblib.dump(scaler, "processed/scaler.save")