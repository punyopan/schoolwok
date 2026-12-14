"""Mock exam C6 - SOLUTION  (slide set 06: Gradient descent)
Linear regression y' = w*x + b on the 7-car data from the slides, trained with
gradient descent on MSE loss. Reproduces every number on slides 06 and 07:
the round-by-round table (303.71, 170.84, 103.17, ...) and the loss functions.

x = car weight in thousands of pounds, y = miles per gallon (mpg)

Run:  python q6_gradient_descent.py
"""

import numpy as np

X_CARS = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])
Y_CARS = np.array([18, 15, 18, 16, 15, 14, 24], dtype=float)


# ---------------------------------------------------------------- loss functions

def l1(y, y_pred):
    return np.sum(np.abs(y - y_pred))          # sum of |error|


def mae(y, y_pred):
    return np.mean(np.abs(y - y_pred))         # L1 / N


def l2(y, y_pred):
    return np.sum((y - y_pred) ** 2)           # sum of error^2


def mse(y, y_pred):
    return np.mean((y - y_pred) ** 2)          # L2 / N


def rmse(y, y_pred):
    return np.sqrt(mse(y, y_pred))


def binary_cross_entropy(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cross_entropy(logits, true_class):
    p = np.exp(logits - np.max(logits))
    p = p / p.sum()
    return -np.log(p[true_class]), p


# ---------------------------------------------------------------- gradient descent

def predict(w, b, x):
    return w * x + b


def gradients(w, b, x, y):
    # MSE = mean((w*x + b - y)^2)
    # dMSE/dw = 2 * mean((y' - y) * x)      dMSE/db = 2 * mean(y' - y)
    error = predict(w, b, x) - y
    return 2 * np.mean(error * x), 2 * np.mean(error)


def gradient_descent(x, y, lr=0.01, rounds=6, w=0.0, b=0.0, print_rounds=6):
    if print_rounds:
        print(f"{'round':>5} {'w':>7} {'b':>7} {'loss':>9}")
    for r in range(1, rounds + 1):
        loss = mse(y, predict(w, b, x))
        if r <= print_rounds:
            print(f"{r:5d} {w:7.2f} {b:7.2f} {loss:9.2f}")
        dw, db = gradients(w, b, x, y)
        w = w - lr * dw                         # step AGAINST the gradient
        b = b - lr * db
    return w, b


if __name__ == "__main__":
    print("== Slide 06: prediction with the trained model y' = 34 - 4.6x")
    print(f"4,000 lb car (x = 4):    y' = {predict(-4.6, 34, 4):.1f} mpg")
    y_hat = predict(-4.6, 34, 2.37)
    print(f"2,370 lb car (x = 2.37): y' = {y_hat:.1f} mpg, true 24, L2 loss = {(24 - y_hat) ** 2:.2f}")

    print("\n== Loss functions for 'predict 2, true 5':")
    print(f"L1 = {l1(np.array([5.0]), np.array([2.0])):.0f}   L2 = {l2(np.array([5.0]), np.array([2.0])):.0f}   (squaring punishes big errors more)")
    print("MAE / MSE / RMSE of y' = 34 - 4.6x on all 7 cars:",
          f"{mae(Y_CARS, predict(-4.6, 34, X_CARS)):.3f} / {mse(Y_CARS, predict(-4.6, 34, X_CARS)):.3f} / {rmse(Y_CARS, predict(-4.6, 34, X_CARS)):.3f}")

    print("\n== Slide 06: classification losses")
    print(f"BCE, p = 0.8, true y = 1: {binary_cross_entropy(1, 0.8):.2f}   true y = 0: {binary_cross_entropy(0, 0.8):.2f}")
    loss, p = cross_entropy(np.array([2.0, 1.0, 0.1]), 0)
    print(f"Cross-entropy, logits [2, 1, 0.1]: softmax = {p.round(2)}, "
          f"true = 1st class: {loss:.2f}, true = 3rd class: {cross_entropy(np.array([2.0, 1.0, 0.1]), 2)[0]:.2f}")

    print("\n== Slide 06: gradient descent from w = b = 0, alpha = 0.01")
    dw, db = gradients(0.0, 0.0, X_CARS, Y_CARS)
    print(f"round 1 gradients: dw = {dw:.1f}, db = {db:.1f}  ->  w = {-0.01 * dw:.2f}, b = {-0.01 * db:.2f}\n")
    gradient_descent(X_CARS, Y_CARS, lr=0.01, rounds=6)

    w, b = gradient_descent(X_CARS, Y_CARS, lr=0.01, rounds=2000, print_rounds=0)
    print(f"\nafter 2,000 rounds (alpha 0.01): w = {w:.2f}, b = {b:.2f}, loss = {mse(Y_CARS, predict(w, b, X_CARS)):.2f}  (still not at the minimum: slow)")
    w, b = gradient_descent(X_CARS, Y_CARS, lr=0.06, rounds=2000, print_rounds=0)
    print(f"after 2,000 rounds (alpha 0.06): w = {w:.2f}, b = {b:.2f}, loss = {mse(Y_CARS, predict(w, b, X_CARS)):.2f}  (converged)")
    w_best, b_best = np.polyfit(X_CARS, Y_CARS, 1)
    print(f"exact best line (least squares): w = {w_best:.2f}, b = {b_best:.2f}, loss = {mse(Y_CARS, predict(w_best, b_best, X_CARS)):.2f}")

    print("\n== Learning rate too big (alpha = 0.1): the loss grows instead of falling")
    gradient_descent(X_CARS, Y_CARS, lr=0.1, rounds=5)
