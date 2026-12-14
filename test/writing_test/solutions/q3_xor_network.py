"""Mock exam C3 - SOLUTION
Build a 2-layer neural network from scratch (NumPy only) and train it on XOR.
A single neuron cannot learn XOR because it is not linearly separable,
so this shows why a hidden layer with a non-linear activation is needed.

Network: 2 inputs -> n_hidden tanh units -> 1 sigmoid output
Loss:    binary cross-entropy
Shapes:  X is (2, m), Y is (1, m): one COLUMN per example.

Run:  python q3_xor_network.py
"""

import numpy as np


def init_params(n_in, n_hidden, n_out, seed=0):
    rng = np.random.default_rng(seed)
    # Xavier initialisation suits tanh. Biases start at 0.
    # Weights must NOT be all zero, or every hidden unit learns the same thing.
    return {
        "W1": rng.standard_normal((n_hidden, n_in)) * np.sqrt(1 / n_in),
        "b1": np.zeros((n_hidden, 1)),
        "W2": rng.standard_normal((n_out, n_hidden)) * np.sqrt(1 / n_hidden),
        "b2": np.zeros((n_out, 1)),
    }


def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def forward(params, X):
    Z1 = params["W1"] @ X + params["b1"]
    A1 = np.tanh(Z1)
    Z2 = params["W2"] @ A1 + params["b2"]
    A2 = sigmoid(Z2)
    return {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}


def compute_loss(A2, Y):
    # Binary cross-entropy, averaged over the m examples. eps avoids log(0).
    eps = 1e-12
    return float(-np.mean(Y * np.log(A2 + eps) + (1 - Y) * np.log(1 - A2 + eps)))


def backward(params, cache, X, Y):
    m = X.shape[1]
    A1, A2 = cache["A1"], cache["A2"]

    dZ2 = A2 - Y                                  # sigmoid + binary cross-entropy
    dW2 = (1 / m) * dZ2 @ A1.T
    db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

    dA1 = params["W2"].T @ dZ2
    dZ1 = dA1 * (1 - A1 ** 2)                     # tanh'(Z1) = 1 - tanh(Z1)^2 = 1 - A1^2
    dW1 = (1 / m) * dZ1 @ X.T
    db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)
    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


def update(params, grads, lr):
    return {k: params[k] - lr * grads["d" + k] for k in params}


def predict(params, X):
    return (forward(params, X)["A2"] > 0.5).astype(int)


def train(X, Y, n_hidden=4, lr=0.5, epochs=5000, seed=0, print_every=1000):
    params = init_params(X.shape[0], n_hidden, Y.shape[0], seed)
    losses = []
    for epoch in range(1, epochs + 1):       # full-batch gradient descent: all 4 examples each step
        cache = forward(params, X)
        losses.append(compute_loss(cache["A2"], Y))
        grads = backward(params, cache, X, Y)
        params = update(params, grads, lr)
        if print_every and epoch % print_every == 0:
            print(f"epoch {epoch:5d}  loss {losses[-1]:.5f}")
    return params, losses


# XOR: output is 1 when exactly one input is 1.
X_XOR = np.array([[0, 0, 1, 1],
                  [0, 1, 0, 1]], dtype=float)
Y_XOR = np.array([[0, 1, 1, 0]], dtype=float)


if __name__ == "__main__":
    params, losses = train(X_XOR, Y_XOR)
    probs = forward(params, X_XOR)["A2"]
    print("\n x1 x2 | target  prob    predicted")
    for i in range(X_XOR.shape[1]):
        print(f"  {int(X_XOR[0, i])}  {int(X_XOR[1, i])} |   {int(Y_XOR[0, i])}    {probs[0, i]:.4f}      {predict(params, X_XOR)[0, i]}")
    print(f"accuracy: {np.mean(predict(params, X_XOR) == Y_XOR):.0%}")
