"""Mock exam C5 - SOLUTION
Gradient checking: prove that backpropagation is correct by comparing its
gradients with numerical gradients from the definition of the derivative.

    numerical dL/dw  =  (L(w + eps) - L(w - eps)) / (2 * eps)
    relative error   =  |analytic - numerical| / (|analytic| + |numerical|)

A correct backprop gives a relative error around 1e-7 or smaller.
Uses the MNIST network from q4 on small random data (no dataset needed).

Run:  python q5_gradient_check.py
"""

import numpy as np

import q4_mnist_network as net


def loss(params, X, Y):
    W1, b1, W2, b2 = params
    return net.cross_entropy(net.forward_prop(W1, b1, W2, b2, X)[3], Y)


def gradient_check(activation, eps=1e-5):
    net.ACTIVATION = activation
    rng = np.random.default_rng(1)
    X = rng.standard_normal((5, 8))          # 5 inputs, 8 examples
    Y = rng.integers(0, 3, size=8)           # 3 classes
    params = [rng.standard_normal((4, 5)), rng.standard_normal((4, 1)),
              rng.standard_normal((3, 4)), rng.standard_normal((3, 1))]

    W1, b1, W2, b2 = params
    Z1, A1, Z2, A2 = net.forward_prop(W1, b1, W2, b2, X)
    analytic = net.back_prop(Z1, A1, A2, W1, W2, X, Y)

    worst = 0.0
    for name, P, G in zip(["W1", "b1", "W2", "b2"], params, analytic):
        num = np.zeros_like(P)
        for i in np.ndindex(P.shape):        # nudge one number at a time
            old = P[i]
            P[i] = old + eps
            plus = loss(params, X, Y)
            P[i] = old - eps
            minus = loss(params, X, Y)
            P[i] = old
            num[i] = (plus - minus) / (2 * eps)
        rel = np.linalg.norm(G - num) / (np.linalg.norm(G) + np.linalg.norm(num) + 1e-12)
        worst = max(worst, rel)
        print(f"  {name}: relative error {rel:.2e}")
    print(f"{activation}: {'PASS' if worst < 1e-6 else 'FAIL'} (worst {worst:.2e})\n")
    return worst


if __name__ == "__main__":
    for act in ["relu", "sigmoid", "tanh", "leaky_relu"]:
        gradient_check(act)
