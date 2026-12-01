"""
เปรียบเทียบการฝึกโมเดล โดยปรับ Learning rate และ Batch size
- Learning rate: 0.001, 0.01, 0.1, 1
- Batch size  : 1 (SGD), 16 (Mini-batch), ทั้งชุด 120 (Full batch)
ข้อมูล: Iris (150 ตัวอย่าง -> train 120 / test 30)

เปรียบเทียบ
  1. Accuracy (บนชุดทดสอบ)
  2. กราฟ Loss : ลดเรียบ / ช้า / แกว่ง / เพิ่มขึ้น
  3. จำนวน epoch ที่ต้องใช้จนถึง accuracy เป้าหมาย
  4. ความเร็วในการฝึก (วินาที)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
EPOCHS = 50
TARGET_ACC = 0.90
LEARNING_RATES = [0.001, 0.01, 0.1, 1]

# ---------------- เตรียมข้อมูล ----------------
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
scaler = StandardScaler().fit(X_train)
X_train = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
X_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)
N_TRAIN = len(X_train)  # 120

BATCH_SIZES = {
    "SGD (1)": 1,
    "Mini-batch (16)": 16,
    f"Full batch ({N_TRAIN})": N_TRAIN,
}


def make_model():
    return nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def train(lr, batch_size):
    torch.manual_seed(SEED)  # ทุกคู่เริ่มจากน้ำหนักเดียวกัน -> เทียบกันได้ยุติธรรม
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    losses, accs = [], []
    epoch_reached = None
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(N_TRAIN)
        total = 0.0
        for i in range(0, N_TRAIN, batch_size):
            idx = perm[i:i + batch_size]
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / N_TRAIN)
        acc = accuracy(model, X_test, y_test)
        accs.append(acc)
        if epoch_reached is None and acc >= TARGET_ACC:
            epoch_reached = epoch
    elapsed = time.perf_counter() - start
    return {
        "losses": losses,
        "accs": accs,
        "final_acc": accs[-1],
        "epoch_reached": epoch_reached,
        "time": elapsed,
    }


def loss_behavior(losses):
    """จัดกลุ่มลักษณะกราฟ loss แบบคร่าว ๆ"""
    l = np.array(losses)
    if not np.all(np.isfinite(l)) or l[-1] > l[0]:
        return "เพิ่มขึ้น"
    diffs = np.diff(l)
    ups = np.sum(diffs > 0) / len(diffs)  # สัดส่วน epoch ที่ loss เด้งขึ้น
    if ups > 0.2:
        return "แกว่ง"
    if (l[0] - l[-1]) / l[0] < 0.3:
        return "ช้า"
    return "ลดเรียบ"


# ---------------- ฝึกทุกคู่ ----------------
results = {}
for name, bs in BATCH_SIZES.items():
    for lr in LEARNING_RATES:
        results[(name, lr)] = train(lr, bs)
        r = results[(name, lr)]
        print(f"{name:<18} lr={lr:<6} acc={r['final_acc']*100:5.1f}%  "
              f"time={r['time']:.2f}s")


# ---------------- ตารางสรุป ----------------
def print_table(title, fmt):
    print(f"\n{title}")
    header = f"{'Batch \\ lr':<18}" + "".join(f"{lr:>10}" for lr in LEARNING_RATES)
    print(header)
    print("-" * len(header))
    for name in BATCH_SIZES:
        row = f"{name:<18}"
        for lr in LEARNING_RATES:
            row += f"{fmt(results[(name, lr)]):>10}"
        print(row)


print_table("1) Accuracy (test)", lambda r: f"{r['final_acc']*100:.0f}%")
print_table("2) ลักษณะกราฟ Loss", lambda r: loss_behavior(r["losses"]))
print_table(f"3) Epoch ที่ถึง {TARGET_ACC*100:.0f}%",
            lambda r: str(r["epoch_reached"]) if r["epoch_reached"] else "ไม่ถึง")
print_table("4) เวลาฝึก (วินาที)", lambda r: f"{r['time']:.2f}")

# สรุปคู่ที่ดีที่สุด
reached = {k: v for k, v in results.items() if v["epoch_reached"]}
if reached:
    k = min(reached, key=lambda k: reached[k]["epoch_reached"])
    print(f"\nถึง {TARGET_ACC*100:.0f}% เร็วสุด (epoch น้อยสุด): {k[0]}, lr={k[1]} "
          f"-> {reached[k]['epoch_reached']} epoch")
k = min(results, key=lambda k: results[k]["time"])
print(f"ฝึกเร็วสุด (เวลา): {k[0]}, lr={k[1]} -> {results[k]['time']:.2f} วินาที")
k = max(results, key=lambda k: results[k]["final_acc"])
print(f"Accuracy สูงสุด: {k[0]}, lr={k[1]} -> {results[k]['final_acc']*100:.0f}%")

# ---------------- กราฟ Loss ----------------
fig, axes = plt.subplots(1, len(BATCH_SIZES), figsize=(16, 4.5), sharey=False)
for ax, name in zip(axes, BATCH_SIZES):
    for lr in LEARNING_RATES:
        ax.plot(range(1, EPOCHS + 1), results[(name, lr)]["losses"], label=f"lr={lr}")
    ax.set_title(name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("Training loss: Learning rate x Batch size")
fig.tight_layout()
fig.savefig("loss_comparison.png", dpi=120)
print("\nบันทึกกราฟไว้ที่ loss_comparison.png")
plt.show()
