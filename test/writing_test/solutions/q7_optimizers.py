"""Mock exam C7 - SOLUTION  (slide set 07: Optimizer)
SGD, Momentum and Adam written by hand, used on the 7-car linear regression.
The formulas are the ones on your teacher's slides:

    SGD:       w = w - alpha * grad
    Momentum:  v = beta * v + grad            (beta = 0.9)
               w = w - alpha * v
    Adam:      m = b1 * m + (1 - b1) * grad           (average gradient)
               v = b2 * v + (1 - b2) * grad^2         (average squared gradient)
               m_hat = m / (1 - b1^t),  v_hat = v / (1 - b2^t)     (bias correction)
               w = w - alpha * m_hat / (sqrt(v_hat) + eps)          (b1 0.9, b2 0.999, eps 1e-8)

Reproduces the slides: SGD 2,000 rounds -> 4.84, Momentum -> 1.47 (overshoots to 132.82 in round 5),
Adam (alpha 0.5) -> 1.47 with a first step of exactly 0.5 for both w and b.

Run:  python q7_optimizers.py
"""

import numpy as np

from q6_gradient_descent import X_CARS, Y_CARS, gradients, mse, predict


class SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, params, grads):
        return [p - self.lr * g for p, g in zip(params, grads)]


class Momentum:
    def __init__(self, lr, beta=0.9):
        self.lr, self.beta = lr, beta
        self.v = None

    def step(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(g) for g in grads]
        # keep 90% of the old direction, add the new gradient (beta = 0 gives plain SGD)
        self.v = [self.beta * v + g for v, g in zip(self.v, grads)]
        return [p - self.lr * v for p, v in zip(params, self.v)]


class Adam:
    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(g) for g in grads]
            self.v = [np.zeros_like(g) for g in grads]
        self.t += 1
        out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g ** 2
            m_hat = self.m[i] / (1 - self.b1 ** self.t)
            v_hat = self.v[i] / (1 - self.b2 ** self.t)
            out.append(p - self.lr * m_hat / (np.sqrt(v_hat) + self.eps))   # eps: never divide by 0
        return out


def run(optimizer, rounds=2000, show=0):
    w, b = np.array(0.0), np.array(0.0)
    losses = []
    for r in range(1, rounds + 1):
        losses.append(float(mse(Y_CARS, predict(w, b, X_CARS))))
        dw, db = gradients(w, b, X_CARS, Y_CARS)
        w, b = optimizer.step([w, b], [dw, db])
        if r <= show:
            print(f"   round {r}: loss {losses[-1]:7.2f}  ->  w = {float(w):5.2f}, b = {float(b):5.2f}")
    return float(w), float(b), losses


if __name__ == "__main__":
    for name, opt in [("SGD (alpha 0.01)", SGD(0.01)),
                      ("Momentum (alpha 0.01, beta 0.9)", Momentum(0.01)),
                      ("Adam (alpha 0.5)", Adam(0.5))]:
        print(f"== {name}")
        w, b, losses = run(opt, show=6)
        print(f"   after 2,000 rounds: loss {mse(Y_CARS, predict(w, b, X_CARS)):.2f}  (w = {w:.2f}, b = {b:.2f})\n")

    print("Momentum round 2 by hand: v = 0.9 * (-119.7) + (-85.3) = -193.0;  w = 1.20 - 0.01 * (-193.0) = 3.13")
