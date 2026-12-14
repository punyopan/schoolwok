"""Mock exam C1 - SOLUTION
Implement common activation functions and their derivatives with NumPy,
check each derivative numerically, and plot them.

Run:  python q1_activations.py     (saves activations.png next to this file)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- activations
# Every function works element-wise on a NumPy array Z of any shape.

def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def d_sigmoid(Z):
    s = sigmoid(Z)
    return s * (1 - s)                 # max 0.25 at Z = 0


def tanh(Z):
    return np.tanh(Z)


def d_tanh(Z):
    return 1 - np.tanh(Z) ** 2         # max 1 at Z = 0


def relu(Z):
    return np.maximum(0, Z)


def d_relu(Z):
    return (Z > 0).astype(float)       # 1 if Z > 0 else 0


def leaky_relu(Z, alpha=0.01):
    return np.where(Z > 0, Z, alpha * Z)


def d_leaky_relu(Z, alpha=0.01):
    return np.where(Z > 0, 1.0, alpha)


def softmax(Z):
    # Z has shape (classes, examples): each COLUMN becomes probabilities.
    # Subtracting the column max does not change the result but avoids overflow in exp.
    expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return expZ / np.sum(expZ, axis=0, keepdims=True)


ACTIVATIONS = {
    "sigmoid": (sigmoid, d_sigmoid),
    "tanh": (tanh, d_tanh),
    "relu": (relu, d_relu),
    "leaky_relu": (leaky_relu, d_leaky_relu),
}


# ---------------------------------------------------------------- checks

def numerical_derivative(f, Z, h=1e-5):
    # Central difference: (f(z+h) - f(z-h)) / 2h
    return (f(Z + h) - f(Z - h)) / (2 * h)


def check_derivatives():
    # Avoid Z = 0 exactly: ReLU is not differentiable there.
    Z = np.array([-3.0, -1.0, -0.5, 0.3, 1.0, 2.5])
    for name, (f, df) in ACTIVATIONS.items():
        error = np.max(np.abs(df(Z) - numerical_derivative(f, Z)))
        print(f"{name:11s} max |analytic - numerical| = {error:.2e}  {'OK' if error < 1e-6 else 'WRONG'}")

    p = softmax(np.array([[2.0], [1.0], [0.1]]))
    print("softmax([2, 1, 0.1]) =", p.ravel().round(4), " sum =", p.sum().round(6))


def plot():
    Z = np.linspace(-5, 5, 500)
    fig, axes = plt.subplots(1, len(ACTIVATIONS), figsize=(16, 3.5))
    for ax, (name, (f, df)) in zip(axes, ACTIVATIONS.items()):
        ax.plot(Z, f(Z), label="f(z)")
        ax.plot(Z, df(Z), "--", label="f'(z)")
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_title(name)
        ax.set_ylim(-1.5, 3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).resolve().parent / "activations.png")
    print("saved activations.png")


if __name__ == "__main__":
    check_derivatives()
    plot()
