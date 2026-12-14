"""Mock exam C9 - SOLUTION  (slide set 07: compare optimizers on MNIST)
Train the 784 -> 128 ReLU -> 10 network with SGD, Momentum and Adam at several
learning rates for 2 epochs, batch size 32 (the setting on the slides), and
compare dev accuracy. The lesson: each optimizer has its own good learning rate.

Uses the network from q4_mnist_network.py and the optimizers from q7_optimizers.py.
Run:  python q9_optimizers_mnist.py        (about 1 minute on a CPU)
"""

import time

import numpy as np

import q4_mnist_network as net
from q7_optimizers import SGD, Momentum, Adam

EPOCHS, BATCH_SIZE = 2, 32
LRS = [0.001, 0.01, 0.1]


def train(make_optimizer, lr, X, Y, X_dev, Y_dev):
    net.rng = np.random.default_rng(0)          # same start for every run
    params = list(net.init_params(X.shape[0]))
    opt = make_optimizer(lr)
    m = Y.size
    start = time.perf_counter()
    for _ in range(EPOCHS):
        order = net.rng.permutation(m)
        for s in range(0, m, BATCH_SIZE):
            idx = order[s:s + BATCH_SIZE]
            Z1, A1, Z2, A2 = net.forward_prop(*params, X[:, idx])
            grads = net.back_prop(Z1, A1, A2, params[0], params[2], X[:, idx], Y[idx])
            params = opt.step(params, list(grads))
    acc = net.accuracy(net.predict(*params, X_dev), Y_dev)
    return acc, (time.perf_counter() - start) / EPOCHS


if __name__ == "__main__":
    X, Y, X_dev, Y_dev = net.load_data()
    optimizers = {"SGD": SGD, "Momentum": Momentum, "Adam": Adam}
    print(f"Dev accuracy after {EPOCHS} epochs, batch {BATCH_SIZE}")
    print(f"{'optimizer':10s}" + "".join(f"{'alpha ' + str(lr):>13}" for lr in LRS) + f"{'s / epoch':>11}")
    for name, cls in optimizers.items():
        row, secs = [], []
        for lr in LRS:
            acc, t = train(cls, lr, X, Y, X_dev, Y_dev)
            row.append(acc)
            secs.append(t)
        print(f"{name:10s}" + "".join(f"{a:13.3f}" for a in row) + f"{np.mean(secs):11.2f}")
    print("\nSGD needs a larger alpha; Adam works best with a small one and can break at 0.1.")
    print("Momentum with beta 0.9 takes steps about 10x bigger than SGD, so its best alpha is smaller.")
