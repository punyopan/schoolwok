"""Shared code for the slide assignments (งาน ชุด 02-07) on the Kaggle digit-recognizer data.

Every assignment file imports from here, so each one only has to show its experiment.
Everything is plain NumPy, so it runs on any computer (no GPU, no CuPy).

Convention (same as the slides): columns are examples.
    X  has shape (784, m)      A0 = X
    Z = W A + b                W has shape (n_out, n_in), b has shape (n_out, 1)
    A = g(Z)                   softmax on the output layer
"""

import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                 # test/assignments -> repo root
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

TARGET_ACC = 0.85                      # "Val Accuracy >= 85%" from the slides


# ------------------------------------------------------------------ data

def find_train_csv():
    """Return (description, open DataFrame) for train.csv: unzipped folder first, then a zip."""
    folders = [HERE.parent / "digit-recognizer", REPO / "week4" / "digit-recognizer",
               REPO / "week3" / "digit-recognizer"]
    for folder in folders:
        path = folder / "train.csv"
        if path.exists():
            return str(path), pd.read_csv(path)

    zips = sorted(HERE.parent.glob("digit-recognizer*.zip")) + [REPO / "aiiv" / "digit-recognizer.zip"]
    for path in zips:
        if path.exists():
            with zipfile.ZipFile(path) as z, z.open("train.csv") as f:
                return f"train.csv inside {path}", pd.read_csv(f)

    raise FileNotFoundError(
        "train.csv not found. Put it in test/digit-recognizer/ or put digit-recognizer.zip "
        "in test/ (see SETUP.md).")


def load_mnist(n_train=None, val_frac=0.2, seed=0, verbose=True):
    """Shuffle train.csv once, keep val_frac of it as Validation, scale pixels 0-255 -> 0-1.

    Returns X_train (784, m), y_train (m,), X_val, y_val.
    n_train: use only the first n_train training images (for slow experiments, e.g. batch 1).
    The Validation set is always the same images, so every experiment is compared fairly.
    """
    where, df = find_train_csv()
    if verbose:
        print(f"data: {where}  ({len(df)} images)")
    data = df.to_numpy()
    data = data[np.random.default_rng(seed).permutation(len(data))]

    n_val = int(len(data) * val_frac)
    val, train = data[:n_val], data[n_val:]
    if n_train is not None:
        train = train[:n_train]

    # Dividing by 255 is a fixed rule (not learned from data), so it is safe to use on
    # every split with no data leakage.
    def split(rows):
        X = np.asfortranarray(rows[:, 1:].T.astype(np.float32) / 255.0)  # columns contiguous
        return X, rows[:, 0].astype(np.int64)

    X_train, y_train = split(train)
    X_val, y_val = split(val)
    if verbose:
        print(f"train {X_train.shape}  val {X_val.shape}")
    return X_train, y_train, X_val, y_val


# ------------------------------------------------------------ activations

def sigmoid(Z):
    return 1.0 / (1.0 + np.exp(-np.clip(Z, -50, 50)))


def d_sigmoid(Z):
    s = sigmoid(Z)
    return s * (1 - s)


def relu(Z):
    return np.maximum(Z, 0)


def d_relu(Z):
    return (Z > 0).astype(Z.dtype)


def leaky_relu(Z):
    return np.where(Z > 0, Z, 0.01 * Z)


def d_leaky_relu(Z):
    return np.where(Z > 0, 1.0, 0.01).astype(Z.dtype)


def elu(Z):
    return np.where(Z > 0, Z, np.expm1(np.minimum(Z, 0)))


def d_elu(Z):
    return np.where(Z > 0, 1.0, np.exp(np.minimum(Z, 0))).astype(Z.dtype)


def d_tanh(Z):
    return 1 - np.tanh(Z) ** 2


ACTIVATIONS = {                        # name: (g, g')
    "sigmoid":    (sigmoid, d_sigmoid),
    "tanh":       (np.tanh, d_tanh),
    "relu":       (relu, d_relu),
    "leaky_relu": (leaky_relu, d_leaky_relu),
    "elu":        (elu, d_elu),
}


def softmax(Z):
    E = np.exp(Z - Z.max(axis=0, keepdims=True))   # subtract the max so exp never overflows
    return E / E.sum(axis=0, keepdims=True)


# ---------------------------------------------------------------- network

class NeuralNetwork:
    """Fully connected network. layer_sizes = [784, hidden..., 10]."""

    def __init__(self, layer_sizes, activation="relu", seed=0):
        rng = np.random.default_rng(seed)
        self.g, self.dg = ACTIVATIONS[activation]
        he = activation in ("relu", "leaky_relu", "elu")
        self.W, self.b = [], []
        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            scale = np.sqrt(2.0 / n_in) if he else np.sqrt(1.0 / n_in)   # He / Xavier init
            self.W.append((rng.standard_normal((n_out, n_in)) * scale).astype(np.float32))
            self.b.append(np.zeros((n_out, 1), dtype=np.float32))

    def params(self):
        return self.W + self.b              # the optimizer updates these arrays in place

    def forward(self, X):
        """Forward propagation. Keeps Z and A of every layer for backpropagation."""
        self.Z, self.A = [], [X]
        A, L = X, len(self.W)
        for l in range(L):
            Z = self.W[l] @ A + self.b[l]
            A = softmax(Z) if l == L - 1 else self.g(Z)
            self.Z.append(Z)
            self.A.append(A)
        return A

    def backward(self, y):
        """Backpropagation after forward(). Returns gradients in the same order as params()."""
        m, L = y.size, len(self.W)
        dZ = self.A[-1].copy()
        dZ[y, np.arange(m)] -= 1            # softmax + cross-entropy: dZ = A - Y(one-hot)
        dW, db = [None] * L, [None] * L
        for l in reversed(range(L)):
            dW[l] = dZ @ self.A[l].T / m
            db[l] = dZ.sum(axis=1, keepdims=True) / m
            if l > 0:
                dZ = (self.W[l].T @ dZ) * self.dg(self.Z[l - 1])
        return dW + db

    def predict(self, X):
        return self.forward(X).argmax(axis=0)

    def accuracy(self, X, y):
        return float((self.predict(X) == y).mean())


def cross_entropy(A, y):
    return float(-np.log(A[y, np.arange(y.size)] + 1e-12).mean())


# ------------------------------------------------------------- optimizers

class SGD:
    """w = w - α g"""
    def __init__(self, lr):
        self.lr = lr

    def step(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g


class Momentum:
    """Slide 07 version: v = βv + g ;  w = w - αv   (no (1-β) factor)."""
    def __init__(self, lr, beta=0.9):
        self.lr, self.beta, self.v = lr, beta, None

    def step(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.beta
            v += g
            p -= self.lr * v


class Adam:
    """m = β1 m + (1-β1) g ;  s = β2 s + (1-β2) g² ;  bias correction ;  w -= α m̂ / (√ŝ + ε)"""
    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.s = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.s = [np.zeros_like(p) for p in params]
        self.t += 1
        for p, g, m, s in zip(params, grads, self.m, self.s):
            m *= self.b1
            m += (1 - self.b1) * g
            s *= self.b2
            s += (1 - self.b2) * g * g
            m_hat = m / (1 - self.b1 ** self.t)
            s_hat = s / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(s_hat) + self.eps)


OPTIMIZERS = {"SGD": SGD, "Momentum": Momentum, "Adam": Adam}


# ------------------------------------------------------------------ train

def train(net, opt, data, epochs, batch_size, target=TARGET_ACC, seed=0,
          label="", verbose=True, log_every=None):
    """Mini-batch training loop.

    Returns a dict:
      train_loss[e]  mean cross-entropy over epoch e
      val_acc[e]     validation accuracy after epoch e
      sec[e]         training seconds for epoch e (validation not counted)
      epoch_reached  first epoch with val_acc >= target (None if never)
      batch_loss     loss every log_every batches (only if log_every is set)
    """
    X_train, y_train, X_val, y_val = data
    m = y_train.size
    rng = np.random.default_rng(seed)
    hist = {"train_loss": [], "val_acc": [], "sec": [], "epoch_reached": None, "batch_loss": []}
    window = []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        perm = rng.permutation(m)
        total = 0.0
        with np.errstate(all="ignore"):     # a too-large α may overflow: we want to SEE that
            for i in range(0, m, batch_size):
                idx = perm[i:i + batch_size]
                yb = y_train[idx]
                A = net.forward(X_train[:, idx])
                batch_loss = cross_entropy(A, yb)
                total += batch_loss * yb.size
                opt.step(net.params(), net.backward(yb))
                if log_every:
                    window.append(batch_loss)
                    if len(window) == log_every:
                        hist["batch_loss"].append(float(np.mean(window)))
                        window = []
            sec = time.perf_counter() - start
            acc = net.accuracy(X_val, y_val)

        hist["train_loss"].append(total / m)
        hist["val_acc"].append(acc)
        hist["sec"].append(sec)
        if hist["epoch_reached"] is None and acc >= target:
            hist["epoch_reached"] = epoch
        if verbose:
            print(f"  {label:<28} epoch {epoch:>2}  loss {total / m:7.4f}  "
                  f"val acc {acc:.4f}  {sec:5.2f}s")
    return hist


def reached_text(epoch):
    return "-" if epoch is None else str(epoch)
