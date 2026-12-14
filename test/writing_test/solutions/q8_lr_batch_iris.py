"""Mock exam C8 - SOLUTION  (slide set 06 assignment)
Compare learning rate (0.001, 0.01, 0.1, 1) and batch size
(1 = SGD, 16 = mini-batch, 120 = full batch) on the Iris dataset, measuring:
  - accuracy on the test set
  - how many epochs until test accuracy reaches 90%
  - training time per epoch

Network: 4 features -> 10 ReLU -> 3 softmax (3 species). 150 flowers: 120 train, 30 test.
Note on data leakage (slide set 02): the feature scaling is computed on TRAIN only,
then the same rule is applied to the test set.

Run:  python q8_lr_batch_iris.py
"""

import time

import numpy as np
from sklearn.datasets import load_iris

EPOCHS = 30
TARGET = 0.90


def load():
    data = load_iris()
    rng = np.random.default_rng(0)
    idx = rng.permutation(150)
    X, Y = data.data[idx], data.target[idx]
    X_train, X_test, Y_train, Y_test = X[:120], X[120:], Y[:120], Y[120:]
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)       # from TRAIN only
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std
    return X_train.T, Y_train, X_test.T, Y_test                 # columns = examples


def softmax(Z):
    e = np.exp(Z - Z.max(axis=0, keepdims=True))
    return e / e.sum(axis=0, keepdims=True)


def forward(P, X):
    Z1 = P[0] @ X + P[1]
    A1 = np.maximum(Z1, 0)
    return Z1, A1, softmax(P[2] @ A1 + P[3])


def backward(P, Z1, A1, A2, X, Y):
    m = Y.size
    dZ2 = A2.copy()
    dZ2[Y, np.arange(m)] -= 1                 # A2 - one_hot(Y)
    dW2 = dZ2 @ A1.T / m
    db2 = dZ2.sum(axis=1, keepdims=True) / m
    dZ1 = (P[2].T @ dZ2) * (Z1 > 0)
    dW1 = dZ1 @ X.T / m
    db1 = dZ1.sum(axis=1, keepdims=True) / m
    return [dW1, db1, dW2, db2]


def train(X, Y, X_test, Y_test, lr, batch_size):
    rng = np.random.default_rng(1)
    P = [rng.standard_normal((10, 4)) * np.sqrt(2 / 4), np.zeros((10, 1)),
         rng.standard_normal((3, 10)) * np.sqrt(2 / 10), np.zeros((3, 1))]
    m = Y.size
    first_hit, times = None, []
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        order = rng.permutation(m)
        for s in range(0, m, batch_size):
            idx = order[s:s + batch_size]
            Z1, A1, A2 = forward(P, X[:, idx])
            grads = backward(P, Z1, A1, A2, X[:, idx], Y[idx])
            P = [p - lr * g for p, g in zip(P, grads)]
        times.append(time.perf_counter() - start)
        acc = np.mean(np.argmax(forward(P, X_test)[2], axis=0) == Y_test)
        if first_hit is None and acc >= TARGET:
            first_hit = epoch
    return acc, first_hit, np.mean(times)


if __name__ == "__main__":
    X, Y, X_test, Y_test = load()
    lrs = [0.001, 0.01, 0.1, 1]
    batches = [("SGD (1)", 1), ("Mini-batch (16)", 16), ("Full batch (120)", 120)]
    results = {}
    for name, bs in batches:
        for lr in lrs:
            results[(name, lr)] = train(X, Y, X_test, Y_test, lr, bs)

    for title, k, fmt in [(f"Test accuracy after {EPOCHS} epochs", 0, lambda v: f"{v:.0%}"),
                          (f"Epochs to reach {TARGET:.0%} test accuracy ('-' = never)", 1, lambda v: str(v) if v else "-"),
                          ("Milliseconds per epoch", 2, lambda v: f"{v * 1000:.2f}")]:
        print(f"\n{title}")
        print(f"{'batch \\ alpha':18s}" + "".join(f"{lr:>8}" for lr in lrs))
        for name, _ in batches:
            print(f"{name:18s}" + "".join(f"{fmt(results[(name, lr)][k]):>8}" for lr in lrs))

    print("\nWhat to notice:")
    print(" - small alpha learns slowly, especially with full batch (only 1 update per epoch)")
    print(" - SGD makes 120 updates per epoch, so it learns fast but is noisy and slowest per epoch")
    print(" - full batch is fastest per epoch but needs a big alpha to learn in time")
