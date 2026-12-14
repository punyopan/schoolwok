"""PRACTICE 6 - finish the NeuralNetwork class (the style on slide set 03)   (about 30 min)

784 inputs -> 10 ReLU -> 10 softmax, full-batch gradient descent.
Follow the backprop order on the slide:
  dZ of output -> dW, db of output -> dZ of hidden -> dW, db of hidden -> update w, b

Check:  python check.py p6
Then:   python p6_teacher_style_mnist.py     (2-3 minutes; dev accuracy should be about 85-87%)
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
    # TODO
    raise NotImplementedError


def deriv_ReLU(Z):
    # TODO
    raise NotImplementedError


def softmax(Z):
    # TODO: per column
    raise NotImplementedError


def one_hot(Y):
    # TODO: shape (10, m), with a 1 in row Y[i] of column i
    raise NotImplementedError


def get_predict(A2):
    return np.argmax(A2, 0)


def get_accuracy(predict, Y):
    return np.sum(predict == Y) / len(Y)


class NeuralNetwork:
    def __init__(self, n_input=784, n_hidden=10, n_output=10):
        rng = np.random.default_rng(0)
        self.W1 = rng.random((n_hidden, n_input)) - 0.5
        self.b1 = rng.random((n_hidden, 1)) - 0.5
        self.W2 = rng.random((n_output, n_hidden)) - 0.5
        self.b2 = rng.random((n_output, 1)) - 0.5

    def forward_prop(self, X):
        # TODO: return Z1, A1, Z2, A2 using self.W1, self.b1, self.W2, self.b2
        raise NotImplementedError

    def back_prop(self, Z1, A1, Z2, A2, X, Y, alpha):
        m = len(Y)
        # TODO: compute dZ2, dW2, db2, dZ1, dW1, db1,
        # then UPDATE self.W1, self.b1, self.W2, self.b2 with learning rate alpha.
        # Keep one bias gradient per unit: np.sum(dZ, axis=1, keepdims=True)
        raise NotImplementedError

    def fit(self, X, Y, alpha, n_iters):
        for i in range(1, n_iters + 1):
            Z1, A1, Z2, A2 = self.forward_prop(X)
            self.back_prop(Z1, A1, Z2, A2, X, Y, alpha)
            if i % 100 == 0 or i == n_iters:
                print(f"Iteration: {i} Accuracy: {get_accuracy(get_predict(A2), Y):.4f}")

    def predict(self, X):
        return get_predict(self.forward_prop(X)[3])


if __name__ == "__main__":
    data = read_train_csv().to_numpy()
    data = data[np.random.default_rng(0).permutation(len(data))]
    dev, train = data[:1000], data[1000:]
    model = NeuralNetwork()
    model.fit(train[:, 1:].T / 255.0, train[:, 0], alpha=0.1, n_iters=500)
    print(f"dev accuracy = {get_accuracy(model.predict(dev[:, 1:].T / 255.0), dev[:, 0]):.0%}")
