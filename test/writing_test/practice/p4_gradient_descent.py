"""PRACTICE 4 - loss functions and gradient descent (slide set 06)   (about 20 min)

Linear regression y' = w*x + b on the 7-car data from the slides.
Fill in every TODO. Check:  python check.py p4
When it passes, run this file: the table must match the slide (303.71, 170.84, 103.17, ...).
"""

import numpy as np

X_CARS = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])
Y_CARS = np.array([18, 15, 18, 16, 15, 14, 24], dtype=float)


def mae(y, y_pred):
    # TODO: mean of |y - y_pred|
    raise NotImplementedError


def mse(y, y_pred):
    # TODO: mean of (y - y_pred)^2
    raise NotImplementedError


def rmse(y, y_pred):
    # TODO
    raise NotImplementedError


def binary_cross_entropy(y, p):
    # TODO: -[y log(p) + (1 - y) log(1 - p)]
    raise NotImplementedError


def predict(w, b, x):
    # TODO
    raise NotImplementedError


def gradients(w, b, x, y):
    # TODO: return (dMSE/dw, dMSE/db) for MSE = mean((w*x + b - y)^2)
    # Hint: differentiate the square. Both start with 2 * mean(...)
    raise NotImplementedError


def gradient_descent(x, y, lr=0.01, rounds=6, w=0.0, b=0.0):
    # TODO: repeat `rounds` times: print round, w, b and loss, then update w and b.
    # Return the final w, b.
    raise NotImplementedError


if __name__ == "__main__":
    gradient_descent(X_CARS, Y_CARS, lr=0.01, rounds=6)
