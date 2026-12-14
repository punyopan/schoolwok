"""งาน ชุด 06 - Loss และ Gradient Descent

ให้ปรับโค้ดเปรียบเทียบการฝึกโมเดล โดยปรับ
  Learning rate  0.001, 0.01, 0.1, 1
  Batch size     1 (SGD), 16 (Mini-batch), ทั้งชุด (Full batch)
เปรียบเทียบ
  - Accuracy
  - กราฟ Loss: ลดเรียบ ช้า แกว่ง หรือเพิ่มขึ้น
  - จำนวน epoch: คู่ใดต้องการ epoch น้อยกว่าให้ถึงระดับ accuracy ที่กำหนด
  - ความเร็ว: คู่ไหนฝึกได้เร็วกว่า

The slide did this on Iris (your aiiv/grade.py). Here it is on the digit-recognizer data.
Batch size 1 means one update per image, which is slow in Python, so by default only
5,000 training images are used. Validation is always the same 8,400 images.

Run:  python a06_lr_batch.py                  (about 2 minutes)
      python a06_lr_batch.py --n-train 33600  (all training images; batch 1 gets slow)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mnist_lab import RESULTS, SGD, TARGET_ACC, NeuralNetwork, load_mnist, reached_text, train

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--n-train", type=int, default=5000)
parser.add_argument("--hidden", type=int, default=32)
args = parser.parse_args()

LEARNING_RATES = [0.001, 0.01, 0.1, 1]
data = load_mnist(n_train=args.n_train)
n = data[1].size
BATCHES = {"SGD (1)": 1, "Mini-batch (16)": 16, f"Full batch ({n})": n}


def describe(losses):
    """Put the loss curve into one of the slide's words."""
    losses = np.asarray(losses)
    if not np.all(np.isfinite(losses)) or losses[-1] > losses[0]:
        return "increases / blows up (เพิ่มขึ้น)"
    if losses[-1] > 2.0:                       # ln(10) = 2.30 is random guessing
        return "stuck: not learning (ไม่ลด)"
    ups = np.sum(np.diff(losses) > 0)
    if ups >= len(losses) // 4:
        return "oscillates (แกว่ง)"
    if losses[-1] > 0.7 * losses[0]:
        return "slow (ช้า)"
    return "smooth (ลดเรียบ)"


results, rows = {}, []
for bname, bs in BATCHES.items():
    for lr in LEARNING_RATES:
        label = f"{bname} α={lr}"
        print(f"\n{label}")
        net = NeuralNetwork([784, args.hidden, 10], activation="relu", seed=0)
        h = train(net, SGD(lr), data, args.epochs, bs, label=label)
        results[(bname, lr)] = h
        rows.append({
            "batch": bname,
            "α": lr,
            "final val acc": round(h["val_acc"][-1], 4) if np.isfinite(h["train_loss"][-1]) else 0.0,
            f"epochs to {TARGET_ACC:.0%}": reached_text(h["epoch_reached"]),
            "loss curve": describe(h["train_loss"]),
            "total sec": round(sum(h["sec"]), 2),
            "updates/epoch": int(np.ceil(n / bs)),
        })

table = pd.DataFrame(rows)
print(f"\n784-{args.hidden}-10 ReLU, plain SGD optimizer, {n} train images, {args.epochs} epochs")
print(table.to_string(index=False))
print("\nAccuracy (like the slide's table):")
pivot = table.pivot(index="batch", columns="α", values="final val acc").reindex(list(BATCHES))
print((pivot * 100).round(1).astype(str).add("%").to_string())
table.to_csv(RESULTS / "a06_lr_batch.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
epochs = range(1, args.epochs + 1)
for ax, bname in zip(axes, BATCHES):
    for lr in LEARNING_RATES:
        loss = np.array(results[(bname, lr)]["train_loss"], dtype=float)
        loss[~np.isfinite(loss)] = np.nan
        ax.plot(epochs, loss, marker="o", ms=3, label=f"α = {lr}")
    ax.set(title=f"{bname}: train loss", xlabel="epoch", yscale="log")
    ax.legend()
axes[0].set_ylabel("cross-entropy (log scale)")
fig.tight_layout()
fig.savefig(RESULTS / "a06_lr_batch_loss.png", dpi=120)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
for ax, bname in zip(axes, BATCHES):
    for lr in LEARNING_RATES:
        ax.plot(epochs, results[(bname, lr)]["val_acc"], marker="o", ms=3, label=f"α = {lr}")
    ax.axhline(TARGET_ACC, color="gray", ls="--")
    ax.set(title=f"{bname}: validation accuracy", xlabel="epoch", ylim=(0, 1))
    ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "a06_lr_batch_acc.png", dpi=120)
print(f"\nsaved {RESULTS / 'a06_lr_batch.csv'}, a06_lr_batch_loss.png, a06_lr_batch_acc.png")
