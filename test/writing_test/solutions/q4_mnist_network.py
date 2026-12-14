"""Mock exam C4 - SOLUTION (complete file)
A 784 -> 128 -> 10 neural network for the Kaggle digit recognizer (MNIST),
written from scratch with NumPy: forward propagation, backpropagation and
mini-batch gradient descent. The hidden activation can be changed with ACTIVATION.

Data: digit-recognizer/train.csv next to this file, or schoolwork/week4/digit-recognizer.
Run:  python q4_mnist_network.py                (ReLU, 10 epochs)
      python q4_mnist_network.py sigmoid        (or tanh, leaky_relu)
"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "digit-recognizer"
if not DATA_DIR.exists():
    DATA_DIR = HERE.parents[2] / "week4" / "digit-recognizer"
ZIP = HERE.parents[1] / "digit-recognizer.zip"          # test/digit-recognizer.zip
if not ZIP.exists():
    ZIP = HERE.parents[2] / "aiiv" / "digit-recognizer.zip"


def read_train_csv():
    """train.csv from the unzipped folder, or straight out of the zip."""
    if (DATA_DIR / "train.csv").exists():
        return read_train_csv()
    with zipfile.ZipFile(ZIP) as z, z.open("train.csv") as f:
        return pd.read_csv(f)

N_INPUT, N_HIDDEN, N_OUTPUT = 784, 128, 10
LEARNING_RATE = 0.1
EPOCHS = 10
BATCH_SIZE = 64
ACTIVATION = "relu"

rng = np.random.default_rng(seed=0)


# ---------------------------------------------------------------- data

def load_data():
    data = read_train_csv().to_numpy()
    data = data[rng.permutation(len(data))]
    dev, train = data[:1000], data[1000:]                  # 1000 images held back to measure accuracy
    # Columns are examples: X has shape (784, m). Pixels scaled 0-255 -> 0-1.
    Y_dev, X_dev = dev[:, 0], dev[:, 1:].T / 255.0
    Y_train, X_train = train[:, 0], train[:, 1:].T / 255.0
    return X_train, Y_train, X_dev, Y_dev


# ---------------------------------------------------------------- activations

def relu(Z):
    return np.maximum(Z, 0)


def deriv_relu(Z):
    return (Z > 0).astype(float)


def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def deriv_sigmoid(Z):
    s = sigmoid(Z)
    return s * (1 - s)


def deriv_tanh(Z):
    return 1 - np.tanh(Z) ** 2


def leaky_relu(Z):
    return np.where(Z > 0, Z, 0.01 * Z)


def deriv_leaky_relu(Z):
    return np.where(Z > 0, 1.0, 0.01)


ACT = {
    "relu": (relu, deriv_relu),
    "sigmoid": (sigmoid, deriv_sigmoid),
    "tanh": (np.tanh, deriv_tanh),
    "leaky_relu": (leaky_relu, deriv_leaky_relu),
}


def softmax(Z):
    expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))   # subtract max: no overflow
    return expZ / np.sum(expZ, axis=0, keepdims=True)


def one_hot(Y, n_classes=N_OUTPUT):
    # Labels [3, 0] -> columns with a 1 in row 3 and row 0. Shape (n_classes, m).
    out = np.zeros((n_classes, Y.size))
    out[Y, np.arange(Y.size)] = 1
    return out


# ---------------------------------------------------------------- model

def init_params(n_in=N_INPUT, n_hidden=N_HIDDEN, n_out=N_OUTPUT):
    # He init for ReLU-family, Xavier for sigmoid/tanh. Biases start at zero.
    scale = 2 if ACTIVATION in ("relu", "leaky_relu") else 1
    W1 = rng.standard_normal((n_hidden, n_in)) * np.sqrt(scale / n_in)
    b1 = np.zeros((n_hidden, 1))
    W2 = rng.standard_normal((n_out, n_hidden)) * np.sqrt(scale / n_hidden)
    b2 = np.zeros((n_out, 1))
    return W1, b1, W2, b2


def forward_prop(W1, b1, W2, b2, X):
    g, _ = ACT[ACTIVATION]
    Z1 = W1 @ X + b1          # (128, m)
    A1 = g(Z1)
    Z2 = W2 @ A1 + b2         # (10, m)
    A2 = softmax(Z2)          # probabilities, each column sums to 1
    return Z1, A1, Z2, A2


def cross_entropy(A2, Y):
    # Mean of -log(probability of the correct class).
    return float(-np.mean(np.log(A2[Y, np.arange(Y.size)] + 1e-12)))


def back_prop(Z1, A1, A2, W1, W2, X, Y):
    _, dg = ACT[ACTIVATION]
    m = Y.size
    dZ2 = A2 - one_hot(Y, A2.shape[0])                # softmax + cross-entropy
    dW2 = (1 / m) * dZ2 @ A1.T
    db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)
    dZ1 = (W2.T @ dZ2) * dg(Z1)                       # chain rule through the activation
    dW1 = (1 / m) * dZ1 @ X.T
    db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)
    return dW1, db1, dW2, db2


def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2


def predict(W1, b1, W2, b2, X):
    return np.argmax(forward_prop(W1, b1, W2, b2, X)[3], axis=0)


def accuracy(predictions, Y):
    return float(np.mean(predictions == Y))


# ---------------------------------------------------------------- training

def train(X, Y, X_dev, Y_dev, epochs=EPOCHS):
    W1, b1, W2, b2 = init_params(X.shape[0])
    m = Y.size
    for epoch in range(1, epochs + 1):
        order = rng.permutation(m)                    # shuffle every epoch
        for start in range(0, m, BATCH_SIZE):         # mini-batch gradient descent
            idx = order[start:start + BATCH_SIZE]
            Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X[:, idx])
            grads = back_prop(Z1, A1, A2, W1, W2, X[:, idx], Y[idx])
            W1, b1, W2, b2 = update_params(W1, b1, W2, b2, *grads, LEARNING_RATE)

        A2 = forward_prop(W1, b1, W2, b2, X)[3]
        print(f"epoch {epoch:2d}  loss {cross_entropy(A2, Y):.4f}  "
              f"train acc {accuracy(np.argmax(A2, axis=0), Y):.4f}  "
              f"dev acc {accuracy(predict(W1, b1, W2, b2, X_dev), Y_dev):.4f}")
    return W1, b1, W2, b2


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ACTIVATION = sys.argv[1]
    print(f"activation: {ACTIVATION}   data: {DATA_DIR}")
    X_train, Y_train, X_dev, Y_dev = load_data()
    train(X_train, Y_train, X_dev, Y_dev)
