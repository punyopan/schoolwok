from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CuPy has the same API as NumPy but runs on the GPU. Arrays live in GPU memory,
# so data is moved in with cp.asarray() and back out with cp.asnumpy() wherever
# pandas or matplotlib (which only understand NumPy) need it.

DATA_DIR = Path(__file__).resolve().parent / "digit-recognizer"

# Network shape: 784 inputs (28x28 pixels) -> 128 hidden units -> 10 outputs (digits 0-9)
N_INPUT, N_HIDDEN, N_OUTPUT = 784, 128, 10

LEARNING_RATE = 0.1
EPOCHS = 20
BATCH_SIZE = 64
# L2 regularisation strength: how hard large weights are penalised. 0 turns it off.
LAMBDA = 5e-4

# Consumer GPUs are much faster at float32 than float64 (NumPy's default).
DTYPE = cp.float32

# CuPy's default_rng() Generator has no .permutation(), so use the older RandomState API.
rng = cp.random.RandomState(seed=0)


# ---------------------------------------------------------------- data

def load_data():
    data = cp.asarray(pd.read_csv(DATA_DIR / "train.csv").to_numpy())  # CPU -> GPU
    data = data[rng.permutation(len(data))]  # shuffle rows

    # Hold back 1000 images to check accuracy on data the model never trains on.
    dev, train = data[:1000], data[1000:]

    # Columns are examples (shape 784 x m), matching W1.dot(X).
    # Pixels are scaled from 0-255 down to 0-1 so the weights train smoothly.
    Y_dev, X_dev = dev[:, 0], (dev[:, 1:].T / 255.0).astype(DTYPE)
    Y_train, X_train = train[:, 0], (train[:, 1:].T / 255.0).astype(DTYPE)
    return X_train, Y_train, X_dev, Y_dev


# ---------------------------------------------------------------- model

def init_params():
    # He initialisation: random normal values scaled by sqrt(2 / inputs), which suits ReLU.
    W1 = rng.standard_normal((N_HIDDEN, N_INPUT), dtype=DTYPE) * DTYPE(np.sqrt(2 / N_INPUT))
    b1 = cp.zeros((N_HIDDEN, 1), dtype=DTYPE)
    W2 = rng.standard_normal((N_OUTPUT, N_HIDDEN), dtype=DTYPE) * DTYPE(np.sqrt(2 / N_HIDDEN))
    b2 = cp.zeros((N_OUTPUT, 1), dtype=DTYPE)
    return W1, b1, W2, b2


def relu(Z):
    return cp.maximum(Z, 0)


def deriv_relu(Z):
    return Z > 0

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum(axis=0, keepdims=True)

def softmax_derivative(x):
    s = softmax(x).reshape(-1, 1)
    return np.diagflat(s) - np.dot(s, s.T)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x)**2

def one_hot(Y):
    # Turns labels like [3, 0] into columns with a 1 in the label's row.
    one_hot_Y = cp.zeros((N_OUTPUT, Y.size), dtype=DTYPE)
    one_hot_Y[Y, cp.arange(Y.size)] = 1
    return one_hot_Y


def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = relu(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2


def back_prop(Z1, A1, A2, W1, W2, X, Y, lam):
    m = Y.size
    dZ2 = A2 - one_hot(Y)  # gradient of softmax + cross-entropy loss
    # L2 adds (lam / 2) * sum(W ** 2) to the loss, whose gradient is lam * W.
    # This pulls every weight a little towards zero on each update ("weight decay").
    # Biases are not regularised.
    dW2 = 1 / m * dZ2.dot(A1.T) + lam * W2
    db2 = 1 / m * cp.sum(dZ2, axis=1, keepdims=True)
    dZ1 = W2.T.dot(dZ2) * deriv_relu(Z1)
    dW1 = 1 / m * dZ1.dot(X.T) + lam * W1
    db1 = 1 / m * cp.sum(dZ1, axis=1, keepdims=True)
    return dW1, db1, dW2, db2


def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2


# ---------------------------------------------------------------- evaluation

def predict(W1, b1, W2, b2, X):
    _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)
    return cp.argmax(A2, axis=0)


def accuracy(predictions, Y):
    return cp.mean(predictions == Y)


def cross_entropy(A2, Y):
    # Average of -log(probability given to the correct digit).
    return -cp.mean(cp.log(A2[Y, cp.arange(Y.size)] + 1e-12))


# ---------------------------------------------------------------- training

def train(X, Y, X_dev, Y_dev):
    W1, b1, W2, b2 = init_params()
    m = Y.size
    history = {"loss": [], "train_acc": [], "dev_acc": []}

    for epoch in range(1, EPOCHS + 1):
        # Mini-batch gradient descent: shuffle, then update on 64 images at a time.
        order = rng.permutation(m)
        for start in range(0, m, BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            X_batch, Y_batch = X[:, idx], Y[idx]

            Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X_batch)
            grads = back_prop(Z1, A1, A2, W1, W2, X_batch, Y_batch, LAMBDA)
            W1, b1, W2, b2 = update_params(W1, b1, W2, b2, *grads, LEARNING_RATE)

        _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)
        # Total loss = cross-entropy + the L2 penalty, so the printed number matches what's minimised.
        # float() copies each GPU scalar back to the CPU so it can be printed and plotted.
        loss = float(cross_entropy(A2, Y) + LAMBDA / 2 * (cp.sum(W1 ** 2) + cp.sum(W2 ** 2)))
        train_acc = float(accuracy(cp.argmax(A2, axis=0), Y))
        dev_acc = float(accuracy(predict(W1, b1, W2, b2, X_dev), Y_dev))

        history["loss"].append(loss)
        history["train_acc"].append(train_acc)
        history["dev_acc"].append(dev_acc)
        print(f"epoch {epoch:2d}  loss {loss:.4f}  train acc {train_acc:.4f}  dev acc {dev_acc:.4f}")

    return (W1, b1, W2, b2), history


def plot_history(history):
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))

    ax_loss.plot(epochs, history["loss"])
    ax_loss.set_title("Training loss")
    ax_loss.set_xlabel("epoch")

    ax_acc.plot(epochs, history["train_acc"], label="train")
    ax_acc.plot(epochs, history["dev_acc"], label="dev")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("epoch")
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(DATA_DIR.parent / "training_curves.png")
    plt.show()


def write_submission(params):
    X_test = cp.asarray(pd.read_csv(DATA_DIR / "test.csv").to_numpy().T / 255.0, dtype=DTYPE)
    W1, b1, W2, b2 = params
    labels = cp.asnumpy(predict(W1, b1, W2, b2, X_test))  # GPU -> CPU for pandas
    submission = pd.DataFrame({"ImageId": np.arange(1, labels.size + 1), "Label": labels})
    submission.to_csv(DATA_DIR.parent / "submission.csv", index=False)
    print(f"wrote predictions for {labels.size} test images to submission.csv")


if __name__ == "__main__":
    X_train, Y_train, X_dev, Y_dev = load_data()
    params, history = train(X_train, Y_train, X_dev, Y_dev)
    write_submission(params)
    plot_history(history)
