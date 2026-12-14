"""งาน ชุด 07 - Optimizer: SGD, Momentum, Adam

The slide compares the three optimizers on MNIST, 2 epochs, batch 32, at several
learning rates, and concludes: each method has its own best α, and an α that is good
for one method can break another ("SGD best at α = 0.1, Adam best at α = 0.01,
Adam at α = 0.1 only 0.418").

Momentum uses the slide's formula  v = βv + g,  w = w - αv  (β = 0.9).
Adam uses β1 = 0.9, β2 = 0.999, ε = 1e-8 with bias correction.

Run:  python a07_optimizers.py                (9 runs x 2 epochs, about 1 minute)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mnist_lab import OPTIMIZERS, RESULTS, NeuralNetwork, load_mnist, train

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--hidden", type=int, default=64)
args = parser.parse_args()

LEARNING_RATES = [0.001, 0.01, 0.1]
LOG_EVERY = 50                                   # record the loss every 50 batches

data = load_mnist()
results, rows = {}, []
for opt_name, Opt in OPTIMIZERS.items():
    for lr in LEARNING_RATES:
        label = f"{opt_name} α={lr}"
        print(f"\n{label}")
        net = NeuralNetwork([784, args.hidden, 10], activation="relu", seed=0)
        h = train(net, Opt(lr), data, args.epochs, args.batch, label=label, log_every=LOG_EVERY)
        results[(opt_name, lr)] = h
        rows.append({"optimizer": opt_name, "α": lr,
                     "val acc": round(h["val_acc"][-1], 4),
                     "final loss": round(h["train_loss"][-1], 4),
                     "total sec": round(sum(h["sec"]), 2)})

table = pd.DataFrame(rows)
print(f"\n784-{args.hidden}-10 ReLU, {args.epochs} epochs, batch {args.batch}")
pivot = table.pivot(index="optimizer", columns="α", values="val acc").reindex(list(OPTIMIZERS))
print(pivot.to_string())
for opt_name in OPTIMIZERS:
    best = pivot.loc[opt_name].idxmax()
    print(f"best α for {opt_name:<8}: {best}  (val acc {pivot.loc[opt_name, best]:.3f})")
table.to_csv(RESULTS / "a07_optimizers.csv", index=False)

fig, axes = plt.subplots(1, len(LEARNING_RATES), figsize=(17, 4.5), sharey=True)
for ax, lr in zip(axes, LEARNING_RATES):
    for opt_name in OPTIMIZERS:
        trace = np.array(results[(opt_name, lr)]["batch_loss"], dtype=float)
        trace[~np.isfinite(trace)] = np.nan
        ax.plot(np.arange(1, len(trace) + 1) * LOG_EVERY, trace, label=opt_name)
    ax.set(title=f"α = {lr}", xlabel="batches (updates)", yscale="log")
    ax.legend()
axes[0].set_ylabel(f"train loss (mean of {LOG_EVERY} batches, log scale)")
fig.suptitle("Same α, different optimizers")
fig.tight_layout()
fig.savefig(RESULTS / "a07_optimizers.png", dpi=120)
print(f"\nsaved {RESULTS / 'a07_optimizers.csv'} and .png")
