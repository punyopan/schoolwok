"""Train the same 784-128-10 network with different hidden-layer activations
and print a comparison table. Everything except the activation is identical:
same data split, same He initialisation, same seed, same hyperparameters."""

import time

import cupy as cp
import pandas as pd
import matplotlib.pyplot as plt

import train as t  # reuse load_data, init_params, one_hot, update_params, ...


# Each entry: (activation, derivative). Derivatives take Z (the pre-activation).
def sigmoid(Z):
    return 1 / (1 + cp.exp(-Z))


ACTIVATIONS = {
    "Sigmoid":    (sigmoid,                       lambda Z: sigmoid(Z) * (1 - sigmoid(Z))),
    "Tanh":       (cp.tanh,                       lambda Z: 1 - cp.tanh(Z) ** 2),
    "ReLU":       (lambda Z: cp.maximum(Z, 0),    lambda Z: (Z > 0).astype(Z.dtype)),
    "Leaky ReLU": (lambda Z: cp.where(Z > 0, Z, 0.01 * Z),
                   lambda Z: cp.where(Z > 0, 1, 0.01).astype(Z.dtype)),
}


TARGET = 0.85      # dev accuracy target for the "how fast does it get there" columns
CHECK_EVERY = 10   # mini-batches between dev checks until the target is reached


def softmax(Z):
    # Subtract each column's own max for numerical stability.
    e = cp.exp(Z - cp.max(Z, axis=0, keepdims=True))
    return e / cp.sum(e, axis=0, keepdims=True)


def forward(params, X, act):
    W1, b1, W2, b2 = params
    Z1 = W1.dot(X) + b1
    A1 = act(Z1)
    A2 = softmax(W2.dot(A1) + b2)
    return Z1, A1, A2


def backward(params, Z1, A1, A2, X, Y, d_act, lam):
    W1, _, W2, _ = params
    m = Y.size
    dZ2 = A2 - t.one_hot(Y)
    dW2 = dZ2.dot(A1.T) / m + lam * W2
    db2 = cp.sum(dZ2, axis=1, keepdims=True) / m
    dZ1 = W2.T.dot(dZ2) * d_act(Z1)
    dW1 = dZ1.dot(X.T) / m + lam * W1
    db1 = cp.sum(dZ1, axis=1, keepdims=True) / m
    return dW1, db1, dW2, db2


def run(name, X, Y, X_dev, Y_dev):
    act, d_act = ACTIVATIONS[name]
    t.rng = cp.random.RandomState(seed=1)  # same init + batch order for every activation
    params = t.init_params()
    m = Y.size
    hist = {"loss": [], "dev_acc": []}
    steps_per_epoch = -(-m // t.BATCH_SIZE)
    step, batches_85, check_time = 0, None, 0.0
    start = time.perf_counter()

    for epoch in range(t.EPOCHS):
        order = t.rng.permutation(m)
        for s in range(0, m, t.BATCH_SIZE):
            idx = order[s:s + t.BATCH_SIZE]
            Z1, A1, A2 = forward(params, X[:, idx], act)
            grads = backward(params, Z1, A1, A2, X[:, idx], Y[idx], d_act, t.LAMBDA)
            params = t.update_params(*params, *grads, t.LEARNING_RATE)

            # Until 85% dev accuracy is reached, check every CHECK_EVERY batches.
            # The check's own time is subtracted from the training time.
            step += 1
            if batches_85 is None and step % CHECK_EVERY == 0:
                c0 = time.perf_counter()
                if float(t.accuracy(cp.argmax(forward(params, X_dev, act)[2], axis=0), Y_dev)) >= TARGET:
                    batches_85 = step
                check_time += time.perf_counter() - c0

        _, A1, A2 = forward(params, X, act)
        hist["loss"].append(float(t.cross_entropy(A2, Y)))
        hist["dev_acc"].append(float(t.accuracy(cp.argmax(forward(params, X_dev, act)[2], axis=0), Y_dev)))

    cp.cuda.Stream.null.synchronize()
    elapsed = time.perf_counter() - start - check_time
    train_acc = float(t.accuracy(cp.argmax(A2, axis=0), Y))
    dead = float(cp.mean(cp.all(A1 <= 0, axis=1)))  # hidden units that never fire on any image
    first_97 = next((i + 1 for i, a in enumerate(hist["dev_acc"]) if a >= 0.97), None)
    first_85 = next((i + 1 for i, a in enumerate(hist["dev_acc"]) if a >= TARGET), None)

    row = {
        "Activation": name,
        "Train loss": round(hist["loss"][-1], 4),
        "Train acc": round(train_acc, 4),
        "Dev acc": round(hist["dev_acc"][-1], 4),
        "Best dev acc": round(max(hist["dev_acc"]), 4),
        "Epoch to 85% dev": first_85 if first_85 else "-",
        "Batches to 85%": batches_85 if batches_85 else "-",
        "Epochs to 85% (exact)": round(batches_85 / steps_per_epoch, 3) if batches_85 else "-",
        "Epoch to 97% dev": first_97 if first_97 else "-",
        "Dead units": f"{dead:.0%}",
        "Time (s)": round(elapsed, 1),
    }
    print(f"done: {name}")
    return row, hist


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=t.N_HIDDEN, help="hidden layer size")
    t.N_HIDDEN = parser.parse_args().hidden  # init_params reads this
    suffix = "" if t.N_HIDDEN == 128 else f"_{t.N_HIDDEN}"
    print(f"hidden units: {t.N_HIDDEN}")

    X, Y, X_dev, Y_dev = t.load_data()
    # Warm-up: CuPy compiles each GPU kernel on first use. Run every activation
    # once untimed so compile time isn't charged to whichever goes first.
    warm = t.init_params()
    for act, d_act in ACTIVATIONS.values():
        Z1, A1, A2 = forward(warm, X[:, :t.BATCH_SIZE], act)
        backward(warm, Z1, A1, A2, X[:, :t.BATCH_SIZE], Y[:t.BATCH_SIZE], d_act, t.LAMBDA)
        t.cross_entropy(A2, Y[:t.BATCH_SIZE])
    cp.cuda.Stream.null.synchronize()

    rows, hists = [], {}
    for name in ACTIVATIONS:
        row, hists[name] = run(name, X, Y, X_dev, Y_dev)
        rows.append(row)

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False))
    table.to_csv(t.DATA_DIR.parent / f"activation_comparison{suffix}.csv", index=False)

    fig, (ax_loss, ax_acc, ax_time) = plt.subplots(1, 3, figsize=(15, 4))
    colors = {}
    for name, h in hists.items():
        epochs = range(1, len(h["loss"]) + 1)
        line, = ax_loss.plot(epochs, h["loss"], label=name)
        ax_acc.plot(epochs, h["dev_acc"], label=name)
        colors[name] = line.get_color()
    ax_loss.set_title("Training loss")
    ax_acc.set_title("Dev accuracy")
    for ax in (ax_loss, ax_acc):
        ax.set_xlabel("epoch")
        ax.legend()

    # Total training time per activation (all epochs, including per-epoch evaluation).
    names, times = table["Activation"], table["Time (s)"]
    bars = ax_time.bar(names, times, color=[colors[n] for n in names])
    ax_time.bar_label(bars, fmt="%.1f s")
    ax_time.set_title(f"Training time ({t.EPOCHS} epochs, {t.N_HIDDEN} hidden)")
    ax_time.set_ylabel("seconds")
    ax_time.set_ylim(0, max(times) * 1.15)
    fig.tight_layout()
    fig.savefig(t.DATA_DIR.parent / f"activation_comparison{suffix}.png")
