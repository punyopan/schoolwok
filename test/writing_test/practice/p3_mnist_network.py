"""PRACTICE 3 - finish the MNIST digit network                    (about 40 min)

This is the "complete the code" type of question. Loading data and the
training loop are written for you; fill in every TODO.

Network: 784 -> 128 ReLU -> 10 softmax. Shapes: X is (784, m), Y is (m,) labels 0-9.
Check your work:   python check.py p3          (fast, uses small random data)
Then train it:     python p3_mnist_network.py  (needs the digit-recognizer data; dev acc should reach ~97%)
"""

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

rng = np.random.default_rng(seed=0)


def load_data():
    data = read_train_csv().to_numpy()
    data = data[rng.permutation(len(data))]
    dev, train = data[:1000], data[1000:]
    Y_dev, X_dev = dev[:, 0], dev[:, 1:].T / 255.0
    Y_train, X_train = train[:, 0], train[:, 1:].T / 255.0
    return X_train, Y_train, X_dev, Y_dev


def init_params(n_in=N_INPUT, n_hidden=N_HIDDEN, n_out=N_OUTPUT):
    # TODO: He initialisation (standard_normal * sqrt(2 / inputs of that layer)), zero biases.
    # Shapes: W1 (n_hidden, n_in), b1 (n_hidden, 1), W2 (n_out, n_hidden), b2 (n_out, 1)
    # Use the module's rng. Return W1, b1, W2, b2
    raise NotImplementedError


def relu(Z):
    # TODO
    raise NotImplementedError


def deriv_relu(Z):
    # TODO
    raise NotImplementedError


def softmax(Z):
    # TODO: per column, with the max subtracted first
    raise NotImplementedError


def one_hot(Y, n_classes=N_OUTPUT):
    # TODO: labels [3, 0] -> array of shape (n_classes, 2) with out[3, 0] = 1 and out[0, 1] = 1
    raise NotImplementedError


def forward_prop(W1, b1, W2, b2, X):
    # TODO: return Z1, A1, Z2, A2
    raise NotImplementedError


def cross_entropy(A2, Y):
    return float(-np.mean(np.log(A2[Y, np.arange(Y.size)] + 1e-12)))


def back_prop(Z1, A1, A2, W1, W2, X, Y):
    m = Y.size
    # TODO: return dW1, db1, dW2, db2 for softmax + cross-entropy with a ReLU hidden layer.
    # Hint: dZ2 = A2 - one_hot(Y, A2.shape[0])
    raise NotImplementedError


def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    # TODO: gradient descent step. Return W1, b1, W2, b2
    raise NotImplementedError


def predict(W1, b1, W2, b2, X):
    return np.argmax(forward_prop(W1, b1, W2, b2, X)[3], axis=0)


def accuracy(predictions, Y):
    return float(np.mean(predictions == Y))


def train(X, Y, X_dev, Y_dev, epochs=EPOCHS):
    W1, b1, W2, b2 = init_params(X.shape[0])
    m = Y.size
    for epoch in range(1, epochs + 1):
        order = rng.permutation(m)
        for start in range(0, m, BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X[:, idx])
            grads = back_prop(Z1, A1, A2, W1, W2, X[:, idx], Y[idx])
            W1, b1, W2, b2 = update_params(W1, b1, W2, b2, *grads, LEARNING_RATE)
        A2 = forward_prop(W1, b1, W2, b2, X)[3]
        print(f"epoch {epoch:2d}  loss {cross_entropy(A2, Y):.4f}  "
              f"dev acc {accuracy(predict(W1, b1, W2, b2, X_dev), Y_dev):.4f}")
    return W1, b1, W2, b2


if __name__ == "__main__":
    X_train, Y_train, X_dev, Y_dev = load_data()
    train(X_train, Y_train, X_dev, Y_dev)
