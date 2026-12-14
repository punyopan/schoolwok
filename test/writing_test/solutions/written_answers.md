# Mock exam: model answers for Parts A and B

These answer the questions in [../example_exam.md](../example_exam.md). The Part B numbers were checked by running [q2_single_neuron.py](q2_single_neuron.py) and NumPy.

---

## Part A

**A1.** An activation function g is applied to each neuron's weighted sum: a = g(w·x + b). It adds non-linearity. Without it, every layer is linear, so two layers give W2(W1x + b1) + b2 = Wx + b′, which is still one linear function. However many layers you stack, the network can only draw straight decision boundaries (for example, it cannot solve XOR).

**A2.**

| | Sigmoid | Tanh | ReLU |
|---|---|---|---|
| Formula | 1 / (1 + e⁻ˣ) | (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ) | max(0, x) |
| Derivative | σ(x)(1 − σ(x)), max 0.25 | 1 − tanh²(x), max 1 | 1 if x > 0, else 0 |
| Range | (0, 1) | (−1, 1) | [0, ∞) |
| Advantage | Output reads as a probability (binary output layer) | Zero-centred, stronger gradient than sigmoid | No vanishing gradient for x > 0, very cheap, fast training |
| Disadvantage | Vanishing gradient, saturates, not zero-centred | Still saturates for large \|x\| | Dying ReLU, not zero-centred |

**A3.** Backprop multiplies one derivative per layer. If these are less than 1, the gradient shrinks exponentially as it moves back, so early layers learn very slowly or not at all. Sigmoid is the worst because its derivative is at most 0.25: through 5 layers the gradient is at most 0.25⁵ ≈ 0.001. Fixes: use ReLU-family activations; use He or Xavier initialization; batch normalization; residual (skip) connections.

**A4.** If a ReLU unit's input becomes negative for every example (often after a large update), its output is 0 and its gradient is 0, so it never updates again: it is "dead". Leaky ReLU uses αx (α ≈ 0.01) for x < 0, so the gradient is α instead of 0 and the unit can recover.

**A5.**
1. **Forward pass:** for each layer compute Z = W·A_prev + b and A = g(Z), up to the output; compute the loss from the predictions and the labels. Store Z and A.
2. **Backward pass:** starting from the loss, use the chain rule to compute ∂L/∂W and ∂L/∂b for every layer, from the output back to the input: dZ[l−1] = W[l]ᵀ·dZ[l] ⊙ g′(Z[l−1]), dW = (1/m)·dZ·A_prevᵀ, db = (1/m)·Σ dZ.
3. **Update:** W ← W − α·dW and b ← b − α·db, where α is the learning rate.

**A6.** Softmax turns K scores into probabilities that are positive and sum to 1, so the output can be read as "how likely each class is". Cross-entropy, −Σ yₖ log ŷₖ, strongly punishes a confident wrong answer. Together, their gradient simplifies to ŷ − y, which is simple, numerically stable and stays large when the prediction is very wrong. MSE with softmax would have small gradients in that case.

**A7.** *Batch size* is the number of examples used for one update. An *iteration* is one forward pass, backward pass and update on one batch. An *epoch* is one full pass over the training set (⌈m / batch size⌉ iterations).
- **Batch GD** uses all m examples per step: smooth but slow.
- **Stochastic GD** uses 1 example per step: noisy, many updates.
- **Mini-batch GD** uses 32 to 256 examples: the usual compromise, and fast on GPUs.

**A8.** Overfitting (high variance): the model memorises the training data. Fixes, any three of: more training data or data augmentation, L2 or L1 regularization, dropout, early stopping, a smaller network, batch normalization.

---

## Part B

**B1.**
a) z = 0.3·2 + 0.8·(−1) + (−0.2) = 0.6 − 0.8 − 0.2 = **−0.4**
   a = σ(−0.4) = 1/(1 + e^0.4) = **0.4013**
   L = ½(0.4013 − 1)² = **0.1792**

b) ∂L/∂a = a − y = **−0.5987**
   ∂a/∂z = a(1 − a) = 0.4013 · 0.5987 = **0.2403**
   ∂L/∂z = −0.5987 · 0.2403 = **−0.1438**
   ∂L/∂w₁ = ∂L/∂z · x₁ = −0.1438 · 2 = **−0.2877**
   ∂L/∂w₂ = ∂L/∂z · x₂ = −0.1438 · (−1) = **0.1438**
   ∂L/∂b = ∂L/∂z = **−0.1438**

c) w₁ = 0.3 − 1·(−0.2877) = **0.5877**
   w₂ = 0.8 − 1·(0.1438) = **0.6562**
   b = −0.2 − 1·(−0.1438) = **−0.0562**

d) New z = 0.5877·2 + 0.6562·(−1) − 0.0562 = 0.4630, new a = 0.6137, new L = ½(0.6137 − 1)² = **0.0746**. Yes, the loss went down from 0.1792 to 0.0746.

**B2.**
a) e² = 7.389, e¹ = 2.718, e^0.1 = 1.105; sum = 11.212.
   softmax = [7.389, 2.718, 1.105] / 11.212 = **[0.6590, 0.2424, 0.0986]**
b) L = −log(0.6590) = **0.4170**
c) ∂L/∂z = ŷ − y = [0.6590 − 1, 0.2424, 0.0986] = **[−0.3410, 0.2424, 0.0986]**

**B3.** Each layer has n_in·n_out weights and n_out biases.
- 784 → 64: 784·64 + 64 = 50,176 + 64 = **50,240**
- 64 → 32: 64·32 + 32 = 2,048 + 32 = **2,080**
- 32 → 10: 32·10 + 10 = 320 + 10 = **330**
- Total = **52,650**

**B4.**
a) 60,000 / 128 = 468.75 → **469 iterations** (the last, smaller batch still counts)
b) 469 · 10 = **4,690 updates**

**B5.**
a) Z1 = W1·x + b1 = [0.5·1 − 1·2 + 0, 1·1 + 0.5·2 + 1] = **[−1.5, 3]**
   A1 = ReLU(Z1) = **[0, 3]**
   Z2 = 1·0 + (−2)·3 + 0.5 = **−5.5**
   L = ½(−5.5 − (−4))² = ½(−1.5)² = **1.125**

b) dZ2 = ŷ − y = **−1.5**
   dW2 = dZ2 · A1ᵀ = −1.5 · [0, 3] = **[0, −4.5]**, db2 = **−1.5**
   dA1 = W2ᵀ · dZ2 = [1, −2] · (−1.5) = [−1.5, 3]
   dZ1 = dA1 ⊙ ReLU′(Z1) = [−1.5·0, 3·1] = **[0, 3]**
   dW1 = dZ1 · xᵀ = **[[0, 0], [3, 6]]**, db1 = **[0, 3]**

c) Hidden unit 1. Its Z was −1.5 < 0, so the ReLU derivative is 0 and its gradient is 0. This is how a ReLU unit can "die" if this happens for every example.

d) W2 = [1, −2] − 0.1·[0, −4.5] = **[1, −1.55]**

---

## Paper 2, Part A

**A9.** A *feature* is an input the model uses; a *label* is the correct answer for that example (supervised learning).
- **Iris:** the features are 4 measurements in cm (sepal length and width, petal length and width); the label is the species.
- **MNIST:** the features are the 784 pixel values of a 28 × 28 image; the label is the digit 0–9.

**A10.** **Train** fits the weights and biases. **Validation** chooses the model, hyperparameters and when to stop. **Test** is used once, at the end, to report performance.
- **Data leakage** means using information you shouldn't have while training or choosing, so scores look better than they really are.
- **Examples:** the same image in both train and test, or computing the scaling mean over all data including test.
- **Prevention:** remove duplicates across sets, and compute every learned value (mean, std, fill value) on train only, then apply the same rule to validation and test.

**A11.** MAE = (1/N)Σ|y − ŷ|, MSE = (1/N)Σ(y − ŷ)², RMSE = √MSE. MSE (and RMSE) is pulled more by outliers, because squaring makes big errors much bigger: an error of 3 counts 3 in L1 but 9 in L2.

**A12.** Too small: the loss falls very slowly and needs many epochs. Too large: the steps jump over the minimum, so the loss bounces or grows. On the car data, α = 0.1 grows the loss 303 → 973 → 3,303. The learning rate is a **hyperparameter**: you set it, and training does not learn it.

**A13.**

| | Update | Advantage | Disadvantage |
|---|---|---|---|
| SGD | w = w − α·g | Simplest | Slow near the minimum (steps shrink), zig-zags in narrow valleys |
| Momentum | v = βv + g, w = w − αv (β = 0.9) | Speeds through gentle slopes, smooths zig-zags | Can overshoot the minimum (car loss rose to 132.82 in round 5) |
| Adam | m = β₁m + (1−β₁)g, v = β₂v + (1−β₂)g², w = w − α·m̂/(√v̂ + ε) | Balanced step size for every parameter, no scaling needed | Can still oscillate; needs a smaller α (fails at 0.1 on MNIST) |

**A14.** Cross-entropy depends on *how confident* the model is in the correct class; accuracy only checks whether the top class is right. If the correct class's probability goes from 0.40 to 0.60, the loss falls from 0.92 to 0.51, but if that class was already the top one, the answer, and so the accuracy, does not change.

**A15.**
- (a) House price: a linear output (1 number) with MSE or MAE.
- (b) Spam: a sigmoid output with binary cross-entropy.
- (c) Digits 0–9: a softmax output (10 classes) with cross-entropy.

## Paper 2, Part B

**B6.** y′ = 34 − 4.6(3.5) = 34 − 16.1 = **17.9**. L1 = |18 − 17.9| = **0.1**. L2 = (0.1)² = **0.01**.

**B7.**
a) Predictions are [0, 0, 0], so MSE = (2² + 4² + 6²)/3 = 56/3 = **18.67**
b) y′ − y = [−2, −4, −6]
   ∂MSE/∂w = 2·mean([−2·1, −4·2, −6·3]) = 2·(−28/3) = **−18.67**
   ∂MSE/∂b = 2·mean([−2, −4, −6]) = **−8**
c) w = 0 − 0.05(−18.67) = **0.933**, b = 0 − 0.05(−8) = **0.4**
   New predictions [1.333, 2.267, 3.2], errors [−0.667, −1.733, −2.8], new MSE = **3.76**. The loss fell from 18.67 to 3.76.

**B8.**
- Round 1: v = 0.9·0 + 2 = **2**, w = 1 − 0.1·2 = **0.8**
- Round 2: v = 0.9·2 + 1 = **2.8**, w = 0.8 − 0.1·2.8 = **0.52**

Even though the second gradient (1) is smaller, the step grew, because the velocity remembers the earlier direction.

**B9.** m = 0.9·0 + 0.1·(−50) = **−5**, v = 0.999·0 + 0.001·2,500 = **2.5**
m̂ = −5 / (1 − 0.9) = **−50**, v̂ = 2.5 / (1 − 0.999) = **2,500**, √v̂ = 50
step = 0.1 · (−50) / (50 + 1e-8) = **−0.1**, so w = 0 − (−0.1) = **0.1**

On the first step m̂ = g and √v̂ = |g|, so m̂/√v̂ = ±1 and the step is exactly α in the direction against the gradient, whatever size the gradient is. That's why the slide's first Adam step is 0.5 for both w and b.

**B10.**
a) y = 1: −log(0.9) = **0.105**. y = 0: −log(0.1) = **2.303**. Being confidently wrong is punished heavily.
b) −log(0.40) = **0.916** → −log(0.60) = **0.511**

**B11.**
- (a) 1,000 / 100 = **10**
- (b) ⌈120 / 16⌉ = ⌈7.5⌉ = **8** (the last batch has 8 flowers)
- (c) **1**
- (d) **120**

**B12.**
- W1: **(4, 4096)**, b1: **(4, 1)**, Z1 = W1·X + b1: **(4, 10000)**
- W2: **(1, 4)**, Z2: **(1, 10000)**
- Broadcasting copies b1's single column across all 10,000 examples, so every example gets the same bias for each unit.

---

## Follow-up questions on C4

- **Sigmoid instead of ReLU:** dev accuracy is lower after the same number of epochs (in your week 4 runs, 93.5% vs 97.3% after 20 epochs). It took 5× more batches to reach 85%, and it is a little slower per step because exp is costly. The cause is sigmoid's maximum derivative of 0.25, which slows learning in the first layer.
- **Learning rate 10:** the steps overshoot, the loss jumps around or becomes nan, and many ReLU units die. **Learning rate 0.0001:** the loss falls very slowly, and the model is still underfitting after 10 epochs.
- **Adding L2:** add `+ lam * W1` to `dW1` and `+ lam * W2` to `dW2` in `back_prop`, and optionally add `lam / 2 * (sum(W1**2) + sum(W2**2))` to the printed loss. Biases are usually not regularized.
