"""Mock exam B1 / C2 - SOLUTION
One sigmoid neuron, one step of backpropagation and gradient descent,
printing every intermediate value so you can compare with your hand calculation.

    z = w1*x1 + w2*x2 + b
    a = sigmoid(z)
    L = 1/2 * (a - y)^2

Run:  python q2_single_neuron.py
"""

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def one_step(x, w, b, y, lr):
    # ---- forward
    z = np.dot(w, x) + b
    a = sigmoid(z)
    L = 0.5 * (a - y) ** 2
    print(f"forward : z = {z:.4f}   a = sigmoid(z) = {a:.4f}   L = {L:.4f}")

    # ---- backward (chain rule): dL/dw = dL/da * da/dz * dz/dw
    dL_da = a - y
    da_dz = a * (1 - a)
    dL_dz = dL_da * da_dz
    dL_dw = dL_dz * x            # dz/dw_i = x_i
    dL_db = dL_dz                # dz/db = 1
    print(f"backward: dL/da = {dL_da:.4f}   da/dz = {da_dz:.4f}   dL/dz = {dL_dz:.4f}")
    print(f"          dL/dw = {np.round(dL_dw, 4)}   dL/db = {dL_db:.4f}")

    # ---- update
    w_new = w - lr * dL_dw
    b_new = b - lr * dL_db
    L_new = 0.5 * (sigmoid(np.dot(w_new, x) + b_new) - y) ** 2
    print(f"update  : w = {np.round(w_new, 4)}   b = {b_new:.4f}")
    print(f"loss    : {L:.4f} -> {L_new:.4f}  ({'decreased' if L_new < L else 'did NOT decrease'})")
    return w_new, b_new


if __name__ == "__main__":
    print("== Mock exam B1: x = [2, -1], w = [0.3, 0.8], b = -0.2, y = 1, lr = 1")
    one_step(x=np.array([2.0, -1.0]), w=np.array([0.3, 0.8]), b=-0.2, y=1, lr=1.0)

    print("\n== Study page example: x = [1, 2], w = [0.5, -0.25], b = 0.1, y = 1, lr = 0.5")
    one_step(x=np.array([1.0, 2.0]), w=np.array([0.5, -0.25]), b=0.1, y=1, lr=0.5)
