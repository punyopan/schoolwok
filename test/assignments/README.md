# Slide assignments (งาน) solved on the digit-recognizer data

Each slide set ends with a task (งาน). Here is each one, solved on the Kaggle digit-recognizer (MNIST) data with plain NumPy, so no GPU is needed.

```bash
cd test/assignments
python a02_read_mnist.py          # then a03 … a07
```

The data is found automatically:
- an unzipped `test/digit-recognizer/` or `week4/digit-recognizer/` folder, or else
- straight out of `test/digit-recognizer.zip` or `aiiv/digit-recognizer.zip`.

Every table and graph is saved in `results/`. All runs use the same split: 33,600 Train and 8,400 Validation images, shuffled with seed 0, so the experiments are compared fairly. The numbers below come from a laptop CPU; the times will differ on another computer, but the order should stay the same.

| File | Slide | The task |
|---|---|---|
| `mnist_lab.py` | | Shared code: data loader, network (Z = WA + b, A = g(Z)), backprop, SGD / Momentum / Adam, training loop |
| `a02_read_mnist.py` | 02 Dataset | อ่านไฟล์ MNIST แบบ CSV, ลองแสดงภาพหนึ่งตัวอย่าง + cleansing, split, leakage |
| `a03_neural_network.py` | 03 Neural Network | Shapes through each layer, Backpropagation once, train (slide: accuracy = 86%) |
| `a04_activations.py` | 04 Activation | Compare activations: accuracy, epochs to Val ≥ 85%, seconds/epoch |
| `a05_layers_nodes.py` | 05 Backpropagation | 1, 2, 3 layers × 10, 100 nodes: accuracy, epochs, speed |
| `a06_lr_batch.py` | 06 Loss & GD | α 0.001, 0.01, 0.1, 1 × batch 1, 16, full: accuracy, loss curve, epochs, speed |
| `a07_optimizers.py` | 07 Optimizer | SGD, Momentum, Adam × α, 2 epochs, batch 32 |

---

## ชุด 02: Dataset (`a02_read_mnist.py`)

- 42,000 rows × 785 columns: 1 **Label** (`label`, digits 0–9) + 784 **Features** (28 × 28 pixels).
- **Cleansing:** 0 missing values, 0 duplicate rows, pixels 0–255, labels exactly 0–9, about 3,800–4,700 images per digit (fairly balanced).
- **Split:** 60 / 20 / 20 gives Train 25,200, Validation 8,400 and Test 8,400. Shuffle before splitting.
- **Leakage:** no identical image appears in two splits.
- **Scaling:** the mean and std come from **Train only** (33.45 / 78.73) and are then applied to Validation and Test. Dividing by 255 is also safe, because it is a fixed rule.
- Pictures: `results/a02_one_digit.png`, `results/a02_examples.png`.

## ชุด 03: Neural Network (`a03_neural_network.py`)

A 784 → 64 → 10 network, ReLU, softmax output:

| Layer | Calculation | Shape (batch of 5) |
|---|---|---|
| input | A0 = X | (784, 5) |
| 1 | Z1 = W1 (64, 784) · A0 + b1 (64, 1), A1 = ReLU(Z1) | (64, 5) |
| 2 | Z2 = W2 (10, 64) · A1 + b2 (10, 1), A2 = softmax(Z2) | (10, 5) |

- Backpropagation gives one gradient for every W and b, each with the same shape. That is 50,890 parameters in total.
- Before training the loss is 2.5, about ln 10, which is guessing.
- After 5 epochs (batch 64, α 0.1): **94.8%** validation accuracy. The slide shows 86%.

## ชุด 04: Activation function (`a04_activations.py`)

784 → 64 → 10, SGD α = 0.01, batch 64, 20 epochs. Only the hidden activation changes.

| Activation | Final val acc | Epochs to 85% | Sec/epoch |
|---|---|---|---|
| sigmoid | 0.897 | **8** | 0.12 |
| tanh | 0.925 | 2 | 0.21 |
| ReLU | **0.930** | 2 | 0.20 |
| Leaky ReLU | 0.929 | 2 | 0.22 |
| ELU | 0.918 | **1** | 0.25 |

- **Accuracy:** ReLU ≈ Leaky ReLU > tanh > ELU > sigmoid.
- **Epochs:** sigmoid needs 4 to 8 times more epochs. Its gradient is at most 0.25, and it is close to 0 for large |z| (vanishing gradient). Its output is also not centred on 0.
- **Speed:** sigmoid has the fastest epochs here, because NumPy's `exp` is cheap at this size. The extra epochs still make it the slowest to *reach* 85%. ELU is the slowest per epoch (it computes `exp` and `where`).
- With `--lr 0.1` every activation reaches 85% in epoch 1, so a smaller α is what makes the epoch comparison meaningful.

## ชุด 05: Layers × nodes (`a05_layers_nodes.py`)

ReLU, SGD α = 0.01, batch 64, 20 epochs.

| Layers × nodes | Parameters | Final val acc | Epochs to 85% | Sec/epoch |
|---|---|---|---|---|
| 1 × 10 | 7,960 | 0.912 | 3 | 0.06 |
| 2 × 10 | 8,070 | 0.922 | 3 | 0.07 |
| 3 × 10 | 8,180 | 0.929 | 3 | 0.08 |
| 1 × 100 | 79,510 | 0.936 | 1 | 0.18 |
| 2 × 100 | 89,610 | 0.951 | 1 | 0.24 |
| 3 × 100 | 99,710 | **0.957** | 1 | 0.28 |

- **More nodes** helps most: 100 nodes reach 85% in 1 epoch, against 3 epochs for 10 nodes.
- **More layers** helps a little at each width, but every layer costs time.
- **Speed:** time grows with the number of parameters. 3 × 100 is about 4.5 times slower per epoch than 1 × 10.
- Watch for overfitting (slide 05 practice question 4). If Train keeps getting better but Validation gets worse, the network is memorising the training data. Choose with Validation, not Train loss.

## ชุด 06: Learning rate × batch size (`a06_lr_batch.py`)

784 → 32 → 10, ReLU, plain SGD optimizer, 20 epochs, 5,000 training images (batch 1 is slow in Python). Use `--n-train 33600` for all of them.

| Batch \ α | 0.001 | 0.01 | 0.1 | 1 |
|---|---|---|---|---|
| SGD (1) | 91.4% | **93.7%** | 76.1% | 9.2% |
| Mini-batch (16) | 85.0% | 90.8% | **93.3%** | 30.5% |
| Full batch (5000) | 8.0% | 17.3% | 70.0% | 40.0% |

**Loss curves** (`results/a06_lr_batch_loss.png`):

| Batch | α = 0.001 | α = 0.01 | α = 0.1 | α = 1 |
|---|---|---|---|---|
| SGD (1) | decreases smoothly | decreases smoothly | oscillates | stuck at about 2.3 (dead network) |
| Mini-batch (16) | slow | decreases smoothly | decreases smoothly | oscillates |
| Full batch | stuck | stuck | slow but smooth | jumps up and down |

**Speed:** batch 1 takes about 6.5 s per run (5,000 updates per epoch), batch 16 about 0.6 s (313 updates), and full batch is the fastest (1 update per epoch).

The pattern matches the slide (Iris):
- α too small makes learning slow.
- α too big makes the loss oscillate or stop learning.
- The smaller the batch, the more updates per epoch. So small batches like a small α, and big batches need a big α.
- Full batch is the fastest per epoch, but 20 updates is far too few.

## ชุด 07: Optimizers (`a07_optimizers.py`)

784 → 64 → 10, ReLU, 2 epochs, batch 32. This is the same setting as the slide. Momentum uses the slide's formula v = βv + g.

| Optimizer \ α | 0.001 | 0.01 | 0.1 |
|---|---|---|---|
| SGD | 0.743 | 0.899 | **0.946** |
| Momentum | 0.900 | 0.940 | **0.948** |
| Adam | **0.949** | 0.945 | 0.627 |

- Each method has its own best α. SGD is best at 0.1, Adam at 0.001–0.01.
- **Adam at α = 0.1 breaks: 0.63.** The slide got 0.418. Adam's step is about α for every weight, so 0.1 is a huge step.
- Momentum ≈ SGD × 10 at small α, because v adds up gradients. With β = 0.9, v → g / (1 − 0.9) = 10g.
- No optimizer is always best. Tune α separately for each one (the slide's conclusion).
