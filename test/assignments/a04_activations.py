"""งาน ชุด 04 - Activation Function

ให้เปรียบเทียบการทำงานของแต่ละ Activation Function ใน hidden layer โดยเปรียบเทียบ
  - Accuracy
  - จำนวน epoch: Activation ใดต้องการ epoch น้อยกว่าให้ถึง Val Accuracy >= 85%
  - ความเร็ว: Activation ไหนทำงานได้เร็วกว่า (Train: วินาที/epoch)

Fair test: everything is the same except the hidden activation
(same data split, same starting seed, same layers, α, batch size and epochs).

Run:  python a04_activations.py               (784-64-10, α 0.01, 20 epochs, about 30 seconds)
      python a04_activations.py --lr 0.1   (bigger steps: everything reaches 85% in epoch 1)
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from mnist_lab import ACTIVATIONS, RESULTS, SGD, TARGET_ACC, NeuralNetwork, load_mnist, reached_text, train

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--hidden", type=int, default=64)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--batch", type=int, default=64)
args = parser.parse_args()

data = load_mnist()
results, rows = {}, []
for name in ACTIVATIONS:
    print(f"\n{name}")
    net = NeuralNetwork([784, args.hidden, 10], activation=name, seed=0)
    h = train(net, SGD(args.lr), data, args.epochs, args.batch, label=name)
    results[name] = h
    rows.append({
        "activation": name,
        "final val acc": round(h["val_acc"][-1], 4),
        "best val acc": round(max(h["val_acc"]), 4),
        f"epochs to {TARGET_ACC:.0%}": reached_text(h["epoch_reached"]),
        "sec/epoch": round(sum(h["sec"]) / len(h["sec"]), 3),
        "total sec": round(sum(h["sec"]), 2),
    })

table = pd.DataFrame(rows)
print(f"\nhidden {args.hidden}, α {args.lr}, batch {args.batch}, {args.epochs} epochs")
print(table.to_string(index=False))
table.to_csv(RESULTS / "a04_activations.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
epochs = range(1, args.epochs + 1)
for name, h in results.items():
    ax[0].plot(epochs, h["val_acc"], marker="o", label=name)
    ax[1].plot(epochs, h["train_loss"], marker="o", label=name)
ax[0].axhline(TARGET_ACC, color="gray", ls="--", label="85%")
ax[0].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy")
ax[1].set(title="Train loss", xlabel="epoch", ylabel="cross-entropy")
ax[2].bar(table["activation"], table["sec/epoch"], color="tab:gray")
ax[2].set(title="Speed (train seconds per epoch)", ylabel="seconds")
ax[0].legend()
ax[1].legend()
fig.tight_layout()
fig.savefig(RESULTS / "a04_activations.png", dpi=120)
print(f"\nsaved {RESULTS / 'a04_activations.csv'} and .png")
