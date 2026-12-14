"""Compare network depth and width using ReLU (the best activation from
compare_activations.py). Trains every combination of 1/2/3 hidden layers and
10/100 units per layer, recording training time and accuracy per epoch.
Data split, seed, learning rate, batch size and L2 are the same as train.py."""

import time

import cupy as cp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import train as t  # reuse load_data, one_hot, cross_entropy, accuracy, hyperparameters

DEPTHS = [1, 2, 3]   # number of hidden layers
WIDTHS = [10, 100]   # units per hidden layer
TARGET = 0.85        # dev accuracy target for the "how fast does it get there" columns
CHECK_EVERY = 10     # mini-batches between dev checks until the target is reached


def relu(Z):
    return cp.maximum(Z, 0)


def deriv_relu(Z):
    return (Z > 0).astype(Z.dtype)


def softmax(Z):
    e = cp.exp(Z - cp.max(Z, axis=0, keepdims=True))
    return e / cp.sum(e, axis=0, keepdims=True)


def init_params(sizes):
    # sizes like [784, 100, 100, 10]; He initialisation for every layer.
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        W = t.rng.standard_normal((n_out, n_in), dtype=t.DTYPE) * t.DTYPE(np.sqrt(2 / n_in))
        b = cp.zeros((n_out, 1), dtype=t.DTYPE)
        params.append((W, b))
    return params


def forward(params, X):
    # Returns the pre-activations Zs and activations As (As[0] is the input).
    Zs, As = [], [X]
    for i, (W, b) in enumerate(params):
        Z = W.dot(As[-1]) + b
        Zs.append(Z)
        As.append(softmax(Z) if i == len(params) - 1 else relu(Z))
    return Zs, As


def backward(params, Zs, As, Y, lam):
    m = Y.size
    grads = [None] * len(params)
    dZ = As[-1] - t.one_hot(Y)  # softmax + cross-entropy
    for i in reversed(range(len(params))):
        W, _ = params[i]
        dW = dZ.dot(As[i].T) / m + lam * W
        db = cp.sum(dZ, axis=1, keepdims=True) / m
        grads[i] = (dW, db)
        if i > 0:
            dZ = W.T.dot(dZ) * deriv_relu(Zs[i - 1])
    return grads


def sgd_step(params, grads, lr):
    return [(W - lr * dW, b - lr * db) for (W, b), (dW, db) in zip(params, grads)]


def predict(params, X):
    return cp.argmax(forward(params, X)[1][-1], axis=0)


def run(depth, width, X, Y, X_dev, Y_dev):
    sizes = [t.N_INPUT] + [width] * depth + [t.N_OUTPUT]
    t.rng = cp.random.RandomState(seed=1)
    params = init_params(sizes)
    m = Y.size

    # Untimed warm-up so CuPy's one-off kernel compilation isn't counted.
    Zs, As = forward(params, X[:, :t.BATCH_SIZE])
    backward(params, Zs, As, Y[:t.BATCH_SIZE], t.LAMBDA)
    cp.cuda.Stream.null.synchronize()

    rows = []
    steps_per_epoch = -(-m // t.BATCH_SIZE)
    step, train_time = 0, 0.0
    hit = {"batches": None, "seconds": None}
    for epoch in range(1, t.EPOCHS + 1):
        start = time.perf_counter()
        check_time = 0.0
        order = t.rng.permutation(m)
        for s in range(0, m, t.BATCH_SIZE):
            idx = order[s:s + t.BATCH_SIZE]
            Zs, As = forward(params, X[:, idx])
            params = sgd_step(params, backward(params, Zs, As, Y[idx], t.LAMBDA), t.LEARNING_RATE)

            # Until 85% dev accuracy is reached, check every CHECK_EVERY batches.
            # The check's own time is excluded from the training time.
            step += 1
            if hit["batches"] is None and step % CHECK_EVERY == 0:
                c0 = time.perf_counter()  # float() below syncs the GPU, so c0 is accurate
                if float(t.accuracy(predict(params, X_dev), Y_dev)) >= TARGET:
                    hit["batches"] = step
                    hit["seconds"] = train_time + (c0 - start - check_time)
                check_time += time.perf_counter() - c0
        cp.cuda.Stream.null.synchronize()  # wait for the GPU before stopping the clock
        epoch_time = time.perf_counter() - start - check_time  # training only
        train_time += epoch_time

        A_out = forward(params, X)[1][-1]
        rows.append({
            "depth": depth, "width": width, "epoch": epoch,
            "epoch_time": epoch_time,
            "loss": float(t.cross_entropy(A_out, Y)),
            "train_acc": float(t.accuracy(cp.argmax(A_out, axis=0), Y)),
            "dev_acc": float(t.accuracy(predict(params, X_dev), Y_dev)),
        })

    n_params = sum(W.size + b.size for W, b in params)
    hit["epochs"] = hit["batches"] / steps_per_epoch if hit["batches"] else None
    print(f"done: {depth} layer(s) x {width} units ({n_params:,} params)")
    return rows, n_params, hit


def label(depth, width):
    return f"{depth} layer{'s' if depth > 1 else ''} x {width}"


if __name__ == "__main__":
    X, Y, X_dev, Y_dev = t.load_data()

    all_rows, n_params, hits = [], {}, {}
    for width in WIDTHS:
        for depth in DEPTHS:
            rows, n_params[(depth, width)], hits[(depth, width)] = run(depth, width, X, Y, X_dev, Y_dev)
            all_rows += rows

    per_epoch = pd.DataFrame(all_rows)
    per_epoch.to_csv(t.DATA_DIR.parent / "depth_comparison_per_epoch.csv", index=False)

    # Summary table: one row per network.
    summary = []
    for (depth, width), g in per_epoch.groupby(["depth", "width"], sort=False):
        first_97 = g.loc[g["dev_acc"] >= 0.97, "epoch"]
        first_85 = g.loc[g["dev_acc"] >= TARGET, "epoch"]
        hit = hits[(depth, width)]
        summary.append({
            "Network": label(depth, width),
            "Params": f"{n_params[(depth, width)]:,}",
            "Median epoch (s)": round(g["epoch_time"].median(), 2),
            "Total train (s)": round(g["epoch_time"].sum(), 1),
            "Final loss": round(g["loss"].iloc[-1], 4),
            "Final train acc": round(g["train_acc"].iloc[-1], 4),
            "Final dev acc": round(g["dev_acc"].iloc[-1], 4),
            "Best dev acc": round(g["dev_acc"].max(), 4),
            "Epoch to 85% dev": int(first_85.iloc[0]) if len(first_85) else "-",
            "Batches to 85%": hit["batches"] or "-",
            "Epochs to 85% (exact)": round(hit["epochs"], 3) if hit["epochs"] else "-",
            "Seconds to 85%": round(hit["seconds"], 2) if hit["seconds"] else "-",
            "Epoch to 97% dev": int(first_97.iloc[0]) if len(first_97) else "-",
        })
    summary = pd.DataFrame(summary)
    print()
    print(summary.to_string(index=False))
    summary.to_csv(t.DATA_DIR.parent / "depth_comparison.csv", index=False)

    # Dev accuracy table: one row per epoch, one column per network.
    acc_table = per_epoch.pivot_table(index="epoch", columns=["depth", "width"], values="dev_acc", sort=False)
    acc_table.columns = [label(d, w) for d, w in acc_table.columns]
    print("\nDev accuracy per epoch")
    print(acc_table.round(4).to_string())

    # Plots: dev accuracy per epoch, time per epoch, accuracy vs cumulative time.
    fig, (ax_acc, ax_time, ax_tradeoff) = plt.subplots(1, 3, figsize=(16, 4.5))
    colors = {10: ["#9ecae1", "#4292c6", "#08519c"], 100: ["#fdae6b", "#f16913", "#a63603"]}
    for (depth, width), g in per_epoch.groupby(["depth", "width"], sort=False):
        ep85 = hits[(depth, width)]["epochs"]
        name = f"{label(depth, width)}  (85% @ {ep85:.2f} ep)" if ep85 else label(depth, width)
        style = dict(color=colors[width][depth - 1], label=name,
                     linestyle="--" if width == 10 else "-")
        ax_acc.plot(g["epoch"], g["dev_acc"], **style)
        ax_time.plot(g["epoch"], g["epoch_time"], marker=".", **style)
        ax_tradeoff.plot(g["epoch_time"].cumsum(), g["dev_acc"], **style)

    ax_acc.set_title("Dev accuracy per epoch")
    ax_acc.set_xlabel("epoch")
    ax_time.set_title("Training time per epoch")
    ax_time.set_xlabel("epoch")
    ax_time.set_ylabel("seconds")
    ax_time.set_ylim(bottom=0)
    ax_tradeoff.set_title("Dev accuracy vs training time")
    ax_tradeoff.set_xlabel("cumulative training seconds")
    for ax in (ax_acc, ax_tradeoff):
        ax.axhline(TARGET, color="gray", linestyle=":", linewidth=1.5)
        ax.annotate(f"{TARGET:.0%} target", xy=(1, TARGET), xycoords=("axes fraction", "data"),
                    xytext=(-4, 3), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8, color="gray")
    for ax in (ax_acc, ax_time, ax_tradeoff):
        ax.grid(alpha=0.3)
    ax_acc.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(t.DATA_DIR.parent / "depth_comparison.png")
