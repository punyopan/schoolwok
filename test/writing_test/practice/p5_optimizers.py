"""PRACTICE 5 - SGD, Momentum and Adam (slide set 07)               (about 25 min)

Each optimizer has a step(params, grads) method that returns the NEW params.
params and grads are lists of NumPy arrays (or numbers), e.g. [w, b] and [dw, db].
Use the formulas from the slides:

    SGD:       w = w - alpha * grad
    Momentum:  v = beta * v + grad,   w = w - alpha * v
    Adam:      m = b1 m + (1 - b1) grad,   v = b2 v + (1 - b2) grad^2
               m_hat = m / (1 - b1^t),     v_hat = v / (1 - b2^t)
               w = w - alpha * m_hat / (sqrt(v_hat) + eps)

Check:  python check.py p5
"""

import numpy as np


class SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, params, grads):
        # TODO
        raise NotImplementedError


class Momentum:
    def __init__(self, lr, beta=0.9):
        self.lr, self.beta = lr, beta
        self.v = None            # one velocity per parameter, start at zeros

    def step(self, params, grads):
        # TODO
        raise NotImplementedError


class Adam:
    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None   # one m and one v per parameter, start at zeros
        self.t = 0               # step counter, used in the bias correction

    def step(self, params, grads):
        # TODO
        raise NotImplementedError
