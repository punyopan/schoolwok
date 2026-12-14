"""งาน ชุด 02 - Dataset: อ่านไฟล์ MNIST แบบ CSV และลองแสดงภาพหนึ่งตัวอย่าง

Assignment: read the MNIST CSV and show one example image.
Extended with the slide 02 topics:
  1. Features vs Label        (784 pixel columns vs the 'label' column)
  2. Data cleansing checks     (missing values, duplicates, impossible values, label spelling)
  3. Train / Validation / Test split
  4. Data leakage check        (the same image in two splits?)
  5. Scaling learned from Train only, then the same rule for Validation and Test

Run:  python a02_read_mnist.py           (saves pictures to results/)
      python a02_read_mnist.py --show    (also opens the picture windows)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from mnist_lab import RESULTS, find_train_csv

where, df = find_train_csv()
print(f"read {where}")

# ---------------------------------------------------------------- 1. features vs label
print("\n1. FEATURES AND LABEL")
print("shape (rows, columns):", df.shape)                  # (42000, 785)
print(df.iloc[:5, :8])
y = df["label"]                                            # the answer = Label
X = df.drop(columns="label")                               # the inputs  = Features
print(f"features: {X.shape[1]} pixels (28 x 28)   label: digit 0-9   examples: {len(df)}")

# ---------------------------------------------------------------- 2. data cleansing
print("\n2. DATA CLEANSING CHECKS")
print("missing values:", int(df.isna().sum().sum()))
print("duplicate rows:", int(df.duplicated().sum()))
print("pixel min / max:", int(X.values.min()), "/", int(X.values.max()), "(must be 0-255)")
print("non-integer pixels:", int((X.values != np.round(X.values)).sum()))
print("labels present:", sorted(y.unique()), "(must be exactly 0-9)")
print("images per label:")
print(y.value_counts().sort_index().to_string())

# ---------------------------------------------------------------- show one example
i = 8
image = X.iloc[i].to_numpy().reshape(28, 28)
plt.figure(figsize=(3, 3))
plt.imshow(image, cmap="gray")
plt.title(f"Label: {y.iloc[i]}")
plt.axis("off")
plt.savefig(RESULTS / "a02_one_digit.png", dpi=120, bbox_inches="tight")

print(f"\nexample {i} as text (label {y.iloc[i]}):")
for row in image[::2]:                                     # every 2nd row so it fits
    print("".join("#" if v > 128 else "." if v > 0 else " " for v in row[::1]))

fig, axes = plt.subplots(2, 10, figsize=(12, 3))
for digit in range(10):
    for r in range(2):
        idx = np.flatnonzero(y.values == digit)[r]
        axes[r, digit].imshow(X.iloc[idx].to_numpy().reshape(28, 28), cmap="gray")
        axes[r, digit].set_title(str(digit), fontsize=9)
        axes[r, digit].axis("off")
fig.suptitle("Two examples of each label")
fig.savefig(RESULTS / "a02_examples.png", dpi=120, bbox_inches="tight")

# ---------------------------------------------------------------- 3. split
print("\n3. TRAIN / VALIDATION / TEST SPLIT (60 / 20 / 20)")
data = df.to_numpy()
perm = np.random.default_rng(0).permutation(len(data))     # shuffle BEFORE splitting
n = len(data)
train = data[perm[: int(0.6 * n)]]
val = data[perm[int(0.6 * n): int(0.8 * n)]]
test = data[perm[int(0.8 * n):]]
print(f"train {len(train)}   validation {len(val)}   test {len(test)}")
print("Train = learn W, b   Validation = choose settings   Test = final score, used ONCE")

# ---------------------------------------------------------------- 4. leakage
print("\n4. DATA LEAKAGE: is the same image in two splits?")
def image_keys(rows):
    return {r[1:].tobytes() for r in rows}                 # pixels only, ignore the label

k_train, k_val, k_test = image_keys(train), image_keys(val), image_keys(test)
print("train & validation share:", len(k_train & k_val), "images")
print("train & test share:      ", len(k_train & k_test), "images")
print("validation & test share: ", len(k_val & k_test), "images")
print("(0 means no leakage from duplicate images)")

# ---------------------------------------------------------------- 5. scaling
print("\n5. SCALING: learn the numbers from TRAIN only")
X_tr = train[:, 1:].astype(np.float32)
mean, std = X_tr.mean(), X_tr.std()                        # computed from Train ONLY
print(f"train mean {mean:.2f}  std {std:.2f}")
X_val_scaled = (val[:, 1:] - mean) / std                   # same rule on Validation
X_test_scaled = (test[:, 1:] - mean) / std                 # and on Test
print(f"validation after scaling: mean {X_val_scaled.mean():.3f}  std {X_val_scaled.std():.3f}")
print("Wrong way: mean/std of ALL data -> Test information leaks into training.")
print("Simplest safe rule for pixels: divide by 255 (a fixed rule, learned from nothing).")

print(f"\npictures saved: {RESULTS / 'a02_one_digit.png'}, {RESULTS / 'a02_examples.png'}")
if "--show" in sys.argv:
    plt.show()
