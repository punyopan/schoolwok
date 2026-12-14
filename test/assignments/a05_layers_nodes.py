"""งาน ชุด 05 - Backpropagation / Deep network

ให้เปรียบเทียบการทำงานโดยให้เพิ่ม layer เป็น 1, 2, 3 layer ละ 10, 100 node โดยเปรียบเทียบ
  - Accuracy
  - จำนวน epoch: คู่ใดต้องการ epoch น้อยกว่าให้ถึงระดับ accuracy ที่กำหนด (85%)
  - ความเร็ว: คู่ไหนทำงานได้เร็วกว่า

Uses ReLU (the winner of the ชุด 04 comparison). Only the hidden layers change.

Run:  python a05_layers_nodes.py              (6 networks x 20 epochs, α 0.01, about 30 seconds)
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from mnist_lab import RESULTS, SGD, TARGET_ACC, NeuralNetwork, load_mnist, reached_text, train

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--batch", type=int, default=64)
args = parser.parse_args()

data = load_mnist()
results, rows = {}, []
for nodes in (10, 100):
    for layers in (1, 2, 3):
        sizes = [784] + [nodes] * layers + [10]
        name = f"{layers} layer x {nodes} node"
        print(f"\n{name}   {sizes}")
        net = NeuralNetwork(sizes, activation="relu", seed=0)
        h = train(net, SGD(args.lr), data, args.epochs, args.batch, label=name)
        results[name] = h
        rows.append({
            "layers": layers,
            "nodes": nodes,
            "parameters": sum(p.size for p in net.params()),
            "final val acc": round(h["val_acc"][-1], 4),
            "best val acc": round(max(h["val_acc"]), 4),
            "final train loss": round(h["train_loss"][-1], 4),
            f"epochs to {TARGET_ACC:.0%}": reached_text(h["epoch_reached"]),
            "sec/epoch": round(sum(h["sec"]) / len(h["sec"]), 3),
        })

table = pd.DataFrame(rows)
print(f"\nReLU, α {args.lr}, batch {args.batch}, {args.epochs} epochs")
print(table.to_string(index=False))
table.to_csv(RESULTS / "a05_layers_nodes.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
epochs = range(1, args.epochs + 1)
for name, h in results.items():
    style = "-" if "100 node" in name else "--"
    ax[0].plot(epochs, h["val_acc"], style, marker="o", label=name)
    ax[1].plot(epochs, h["train_loss"], style, marker="o", label=name)
ax[0].axhline(TARGET_ACC, color="gray", ls=":", label="85%")
ax[0].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy")
ax[1].set(title="Train loss", xlabel="epoch", ylabel="cross-entropy")
ax[2].bar(list(results), table["sec/epoch"], color=["tab:orange"] * 3 + ["tab:blue"] * 3)
ax[2].set(title="Speed (train seconds per epoch)", ylabel="seconds")
ax[2].tick_params(axis="x", rotation=45)
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "a05_layers_nodes.png", dpi=120)
print(f"\nsaved {RESULTS / 'a05_layers_nodes.csv'} and .png")
