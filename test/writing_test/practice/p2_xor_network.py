"""PRACTICE 2 - a 2-layer network that learns XOR                 (about 30 min)

Network: 2 inputs -> n_hidden tanh units -> 1 sigmoid output, binary cross-entropy loss.
Shapes:  X is (2, m) and Y is (1, m): one COLUMN per example.
params is a dict with keys "W1", "b1", "W2", "b2".

Fill in every TODO. train() and the XOR data are already written for you.
Check your work:   python check.py p2
Then run it:       python p2_xor_network.py        (should print accuracy 100%)
"""

import numpy as np


def init_params(n_in, n_hidden, n_out, seed=0):
    rng = np.random.default_rng(seed)
    # TODO: return a dict with
    #   W1: shape (n_hidden, n_in), small random values (e.g. standard_normal * sqrt(1 / n_in))
    #   b1: zeros, shape (n_hidden, 1)
    #   W2: shape (n_out, n_hidden), small random values
    #   b2: zeros, shape (n_out, 1)
    # Question to think about: why must W1 and W2 NOT start at zero?
    raise NotImplementedError


def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def forward(params, X):
    # TODO: Z1 = W1 X + b1, A1 = tanh(Z1), Z2 = W2 A1 + b2, A2 = sigmoid(Z2)
    # Return a dict with keys "Z1", "A1", "Z2", "A2".
    raise NotImplementedError


def compute_loss(A2, Y):
    # TODO: binary cross-entropy averaged over the examples, returned as a float:
    #   -mean( Y log(A2) + (1 - Y) log(1 - A2) )
    # Add a tiny eps (1e-12) inside the logs.
    raise NotImplementedError


def backward(params, cache, X, Y):
    m = X.shape[1]
    # TODO: return a dict with keys "dW1", "db1", "dW2", "db2".
    #   dZ2 = A2 - Y
    #   dW2 = ?          db2 = ?          (remember 1/m and the sum over examples)
    #   dZ1 = ?          (chain rule: W2^T dZ2, times the derivative of tanh)
    #   dW1 = ?          db1 = ?
    raise NotImplementedError


def update(params, grads, lr):
    # TODO: gradient descent: new W = W - lr * dW for every parameter. Return a new dict.
    raise NotImplementedError


def predict(params, X):
    return (forward(params, X)["A2"] > 0.5).astype(int)


def train(X, Y, n_hidden=4, lr=0.5, epochs=5000, seed=0, print_every=1000):
    params = init_params(X.shape[0], n_hidden, Y.shape[0], seed)
    losses = []
    for epoch in range(1, epochs + 1):
        cache = forward(params, X)
        losses.append(compute_loss(cache["A2"], Y))
        grads = backward(params, cache, X, Y)
        params = update(params, grads, lr)
        if print_every and epoch % print_every == 0:
            print(f"epoch {epoch:5d}  loss {losses[-1]:.5f}")
    return params, losses


X_XOR = np.array([[0, 0, 1, 1],
                  [0, 1, 0, 1]], dtype=float)
Y_XOR = np.array([[0, 1, 1, 0]], dtype=float)


if __name__ == "__main__":
    params, losses = train(X_XOR, Y_XOR)
    print("predictions:", predict(params, X_XOR).ravel(), " targets:", Y_XOR.ravel().astype(int))
    print(f"accuracy: {np.mean(predict(params, X_XOR) == Y_XOR):.0%}")
