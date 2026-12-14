"""Mock exam C10 - SOLUTION  (the code style on slide set 03)
Your teacher's slides show a NeuralNetwork class for MNIST:
784 inputs -> 10 ReLU -> 10 softmax, trained with FULL-BATCH gradient descent
(all training images every iteration), printing accuracy every 100 iterations.
The slide reports accuracy = 86%.

Backpropagation order from the slide:
  1. find dZ of output       dZ_out = A_out - Y      (softmax, Y one-hot)
  2. find dW, db of output   dW_out = 1/m dZ_out . A_hidden^T,   db_out = 1/m sum(dZ_out)
  3. find dZ of hidden       dZ_hidden = W_out^T . dZ_out * g'(Z_hidden)
  4. find dW, db of hidden   dW_hidden = 1/m dZ_hidden . X^T,    db_hidden = 1/m sum(dZ_hidden)
  5. repeat for all hidden layers
  6. update w, b:            W = W - alpha * dW
  7. repeat until converge

Run:  python q10_teacher_style_mnist.py      (about 2-3 minutes: every iteration uses all 41,000 images)
Result here: 85% train, 87% dev after 500 iterations.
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


def ReLU(Z):
    return np.maximum(Z, 0)


def deriv_ReLU(Z):
    return Z > 0                       # g'(Z) = 1 where Z > 0


def softmax(Z):
    expZ = np.exp(Z - np.max(Z, axis=0))
    return expZ / np.sum(expZ, axis=0)


def one_hot(Y):
    m = len(Y)
    one_hot_Y = np.zeros((10, m))
    for i in range(m):                 # same loop as the slide
        one_hot_Y[Y[i]][i] = 1
    return one_hot_Y


def get_predict(A2):
    return np.argmax(A2, 0)


def get_accuracy(predict, Y):
    return np.sum(predict == Y) / len(Y)


class NeuralNetwork:
    def __init__(self, n_input=784, n_hidden=10, n_output=10):
        rng = np.random.default_rng(0)
        self.W1 = rng.random((n_hidden, n_input)) - 0.5      # random in [-0.5, 0.5)
        self.b1 = rng.random((n_hidden, 1)) - 0.5
        self.W2 = rng.random((n_output, n_hidden)) - 0.5
        self.b2 = rng.random((n_output, 1)) - 0.5

    def forward_prop(self, X):
        Z1 = self.W1.dot(X) + self.b1          # A0 = X
        A1 = ReLU(Z1)
        Z2 = self.W2.dot(A1) + self.b2
        A2 = softmax(Z2)
        return Z1, A1, Z2, A2

    def back_prop(self, Z1, A1, Z2, A2, X, Y, alpha):
        m = len(Y)
        dZ2 = A2 - one_hot(Y)
        dW2 = 1 / m * np.dot(dZ2, A1.T)
        db2 = 1 / m * np.sum(dZ2, axis=1, keepdims=True)    # slide writes np.sum(dZ2): see note at the end
        dZ1 = np.dot(self.W2.T, dZ2) * deriv_ReLU(Z1)
        dW1 = 1 / m * np.dot(dZ1, X.T)
        db1 = 1 / m * np.sum(dZ1, axis=1, keepdims=True)

        self.W2 = self.W2 - alpha * dW2
        self.b2 = self.b2 - alpha * db2
        self.W1 = self.W1 - alpha * dW1
        self.b1 = self.b1 - alpha * db1

    def fit(self, X, Y, alpha, n_iters):
        for i in range(1, n_iters + 1):
            Z1, A1, Z2, A2 = self.forward_prop(X)
            self.back_prop(Z1, A1, Z2, A2, X, Y, alpha)
            if i % 100 == 0 or i == n_iters:
                accuracy = get_accuracy(get_predict(A2), Y)
                print(f"Iteration: {i} Accuracy: {accuracy:.4f}")

    def predict(self, X):
        return get_predict(self.forward_prop(X)[3])


if __name__ == "__main__":
    data = read_train_csv().to_numpy()
    data = data[np.random.default_rng(0).permutation(len(data))]    # shuffle rows
    dev, train = data[:1000], data[1000:]
    X_dev, Y_dev = dev[:, 1:].T / 255.0, dev[:, 0]
    X_train, Y_train = train[:, 1:].T / 255.0, train[:, 0]

    model = NeuralNetwork()
    model.fit(X_train, Y_train, alpha=0.1, n_iters=500)
    print(f"dev accuracy = {get_accuracy(model.predict(X_dev), Y_dev):.0%}")

    print("\nNote: the slide writes db = 1/m * np.sum(dZ), which adds up ALL units and examples into one number,")
    print("so every bias gets the same update. This file uses the exact gradient, one value per unit:")
    print("np.sum(dZ, axis=1, keepdims=True). Both versions train.")
