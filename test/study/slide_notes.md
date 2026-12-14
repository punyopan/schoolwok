# Slide notes: ว30263 slide sets 02 to 07

A summary of every slide set, with the numbers the slides use, so you can check your own working. Your teacher's own practice questions (โจทย์ฝึกก่อนสอบ) are at the end of sets 04 and 05, with model answers. **These are the most likely exam questions.**

---

## 02 Dataset

- **Dataset**: a collection of data for analysis or training. In a table, **rows = examples** and **columns = features**.
- **Features**: the inputs the model learns from. **Label**: the answer for each example (supervised learning).
  - **Iris**: 150 flowers, 3 species (Setosa, Versicolor, Virginica), 4 features in cm (sepal length and width, petal length and width). The species name is the label, never a feature.
  - **MNIST**: handwritten digits 0–9, 28 × 28 = **784 pixels = 784 features**, label = the digit. The standard set has 60,000 training and 10,000 test images (the Kaggle CSV you use has 42,000).
- **Binary** classification: 2 classes (is it a 5 or not). **Multiclass**: more than 2 (MNIST 10, Iris 3).
- **Train / Validation / Test**:
  - **Train**: fits the parameters.
  - **Validation**: chooses the model and training method.
  - **Test**: evaluated once, after choosing. Never use it to train or choose.
- **Parameters** are values inside the model that training adjusts. **Loss** measures the error against the label. The loop: input → predict → loss → adjust → repeat.
- **Gradient descent** is like walking downhill: height = loss, position = parameter values. Different starting points can end in different places.
- **Data cleansing**: check for duplicates, missing values, units and labels. Find the cause before fixing, and record what you did. Strange data might still be real.
- **Data leakage**: using information you shouldn't have while training or choosing, which makes scores look too good. Example: the same image in both train and test.
  - Compute anything learned from the data (means, fill values, scaling) on **Train only**, then apply the same rule to Validation and Test.
- **Units and missing values**: convert cm and mm to one unit. Fill missing values with something computed from Train.
- **Impossible values**: negative lengths, wrong date formats, labels spelled differently. Check the source first, and keep one rule for new data.

## 03 Neural network

- **Neuron**: z = Σ(input × weight) + bias, then a = g(z) through the activation, passed to the next layer.
- **MLP (multi-layer perceptron)**: a feedforward network, Input → Hidden → Output. Each linear layer connects every unit to the previous layer and has its own W and b.
- The **number of features** fixes the input size, and the **number of answers** fixes the output size (Iris: 3 scores; house-price regression: 1 number). The **hidden size** is your design choice.
  - More hidden units or layers can capture complex patterns, but cost time and raise the risk of **overfitting**.
- **Deep learning** is a part of ML that uses many layers to learn features at several levels. Depth does not guarantee better results; evaluate on data not used for training.
- **Forward propagation**: A0 = X, then for each layer Z = WA + b and A = g(Z), up to the output. Weights are not changed in this step.
- **Shape**: the slides use **features × samples**. PyTorch usually puts the **batch first**. Always check which convention the code uses.
- **Backpropagation** computes gradients backwards through the layers; the **optimizer** uses them to update. These are two separate jobs.
- **The teacher's MNIST network**: 784 → **10 ReLU** → **10 softmax**, written as a class with `forward_prop`, `back_prop`, `fit(X, Y, alpha, n_iters)` and `one_hot`. Accuracy = **86%**. → see `writing_test/solutions/q10_teacher_style_mnist.py`
- **Backprop order on the slide**: find dZ of output → find dW, db of output → find dZ of hidden → find dW, db of hidden → repeat for all hidden layers → update w, b → repeat until converged.
  - dZ_out = A_out − y (softmax, y one-hot), or (A_out − y) · g′(Z_out)
  - dW = (1/m)·dZ·Aᵀ, db = (1/m)·Σ dZ, dZ_hidden = W_outᵀ·dZ_out ⊙ g′(Z_hidden)
  - sigmoid′ = A(1 − A), ReLU′ = 1 if Z > 0

> **Slide warning (the Thailand / Jamaica / Dubai slide):** the weighted sums (−2, 5, 8) and the Step and ReLU outputs are correct, but the Sigmoid, tanh and Softmax numbers are only illustrations. If you are asked to calculate them, use the formulas:
>
> | | Thailand (z = −2) | Jamaica (z = 5) | Dubai (z = 8) |
> |---|---|---|---|
> | Sigmoid | 0.1192 | 0.9933 | 0.9997 |
> | Tanh | −0.9640 | 0.9999 | 1.0000 |
> | Softmax of [−2, 5, 8] | 0.0000 | 0.0474 | 0.9525 |
>
> The slide also lists a bias of 0.01 but leaves it out of the sums.

## 04 Activation function

- a = g(z), z = Wx + b. A non-linear g lets the network learn curved or bent decision boundaries.
- **Linear layers collapse**: y = 2(3x + 1) + 4 = 6x + 6, which is still a straight line.
- **Sigmoid**: 1/(1 + e⁻ᶻ), range (0, 1). sigmoid(0) = 0.5, sigmoid(2) ≈ 0.88. Flat at the ends, so the gradient is small.
- **Tanh**: range (−1, 1), centred on 0. tanh(0) = 0, tanh(2) ≈ 0.96. It still flattens, so the gradient can be small.
- **ReLU**: max(0, z): −2 → 0, 0 → 0, 3 → 3. Cheap and common in hidden layers. The negative side has slope 0, so a unit that always gets negative input stops updating: **Dying ReLU**.
- **Leaky ReLU**: negative side × a small slope (0.01): −2 → −0.02, 3 → 3. **PReLU** lets the model learn that slope.
- **Softmax**: turns multi-class scores into positive values that sum to 1. [2, 1, 0] ≈ [0.67, 0.24, 0.09].
- **Choosing**: hidden layers use ReLU, Tanh or Leaky ReLU. Output layers use Sigmoid for 2 classes and Softmax for many classes.
- **PyTorch**: `BCEWithLogitsLoss` and `CrossEntropyLoss` take **logits** (raw scores), so don't apply Sigmoid or Softmax before them.
- **Assignment**: compare activations in the hidden layer on accuracy, epochs to reach val accuracy ≥ 85%, and seconds per epoch. *(Done in week 4.)*

## 05 Propagation algorithm

- **One training round has 4 jobs**:
  1. **Forward**: predict.
  2. **Loss**: measure the error.
  3. **Backward**: find the gradients.
  4. **Optimizer**: update the parameters.
- **Worked example (ReLU)**: x1 = 1, x2 = 2, w1 = 0.5, w2 = −0.25, b = 0.1
  - z = 1(0.5) + 2(−0.25) + 0.1 = 0.5 − 0.5 + 0.1 = **0.1**, a = ReLU(0.1) = **0.1**. If z were −0.1, a = 0.
- **Notation**: [l] = layer l, (i) = example i, subscript = unit in the layer.
- **Shapes example**:
  - X is (4096, 10000): 4,096 features, 10,000 examples, one column per example.
  - W1 is (4, 4096), so W1·X is (4, 10000).
  - b is (4, 1) and is **broadcast** to every example.
  - The activation is element-wise, so A has the same shape as Z.
- **Output**: multi-class outputs logits; pick the **index of the highest score**. Binary: compare the sigmoid output with **0.5**, which works for scores between 0 and 1, not raw logits. A high score doesn't guarantee a correct answer.
- **Binary cross-entropy in code**: `p = np.clip(A2, eps, 1 - eps)` with eps = 1e-7 (avoids log(0)), `loss = -(Y*np.log(p) + (1-Y)*np.log(1-p))`, `cost = np.mean(loss)`.
- **Backpropagation** computes derivatives with the **chain rule**; it does not update anything itself. In PyTorch, **Autograd** does it.
- **Update example**: w = 2, gradient = 4, α = 0.1, so w_new = 2 − 0.1 × 4 = **1.6**.
- **Every W and b has its own gradient.** How many depends on the model, so don't memorise "6 derivatives". z is an intermediate value: we only update learnable parameters, never z.
- **Batch** = group computed together. **1 epoch** = one full pass over the training data. Use **Validation** to choose the model or when to stop, not train loss alone.
- **Assignment**: compare 1, 2 or 3 layers × 10 or 100 nodes on accuracy, epochs to reach a set accuracy, and speed. *(Done in week 4.)*

## 06 Gradient descent

- **Linear regression**: y = mx + b. Example: predict mpg from car weight (thousands of pounds). The trained model is y′ = 34 − 4.6x₁, so a 4,000 lb car gives 34 − 4.6(4) = **15.6 mpg**.
- **Loss** measures the distance between prediction and truth, ignoring the sign. Predict 2, true 5: difference −3, distance 3.
  - L1 = Σ|true − pred|, **MAE** = L1 / N
  - L2 = Σ(true − pred)², **MSE** = L2 / N, **RMSE** = √MSE
  - Squaring punishes big errors more: an error of 3 gives L1 = 3 but L2 = 9.
- **Example**: x = 2.37, prediction 34 − 4.6(2.37) = 23.1, true 24, L2 = (24 − 23.1)² = **0.81**.
- **MSE vs MAE**: MSE is pulled towards **outliers**, MAE less so. Use MSE to punish big mistakes, MAE when outliers shouldn't matter much.
- **Which loss for which task**:

  | Task | Output | Loss |
  |---|---|---|
  | Regression | a number | MAE, MSE |
  | 2 classes | Sigmoid | Binary cross-entropy |
  | Many classes | Softmax | Cross-entropy |

  The more confidently wrong, the bigger the loss.
- **BCE**, p = 0.8: true y = 1 gives −log(0.8) = **0.22**; true y = 0 gives −log(0.2) = **1.61**.
- **Cross-entropy**, logits [2.0, 1.0, 0.1]:
  - e² = 7.39, e¹ = 2.72, e^0.1 = 1.11, sum = 11.21, p = [0.66, 0.24, 0.10]
  - true = 1st class: −log(0.66) = **0.42**; true = 3rd class: −log(0.10) = **2.30**
  - The loss of a whole set is the average over its examples.
- **Gradient descent, 4 steps**: (1) start w and b near 0, (2) compute the loss, (3) find the direction that lowers it, (4) step a little, then repeat until the loss stops falling.
  - w_new = w − α × (slope of w), b_new = b − α × (slope of b)
- **Worked example, round 1** (7 cars, MSE): w = b = 0 predicts 0 for every car.
  - Loss = (18² + 15² + … + 24²)/7 = **303.71**
  - slope of w = **−119.7**, slope of b = **−34.3**
  - With α = 0.01: w = 0 − 0.01(−119.7) = **1.20**, b = **0.34**
- **Loss by round**:

  | Round | w | b | Loss |
  |---|---|---|---|
  | 1 | 0 | 0 | 303.71 |
  | 2 | 1.20 | 0.34 | 170.84 |
  | 3 | 2.05 | 0.59 | 103.17 |
  | 4 | 2.66 | 0.78 | 68.70 |
  | 5 | 3.09 | 0.91 | 51.13 |
  | 6 | 3.40 | 1.01 | 42.17 |

  → `writing_test/solutions/q6_gradient_descent.py` prints this exact table.
- **Convergence**: a linear model's loss is bowl-shaped (**convex**), and gradient descent rolls down until the slope is 0.
  > **Slide warning:** the slide gives the minimum as w ≈ −5.44, b ≈ 35.94, loss ≈ 5.54. For these 7 cars the true minimum is **w = −4.57, b = 33.59, MSE = 1.47**, which matches the slide's own trained model 34 − 4.6x. The slide's numbers probably come from a larger dataset.
- **Learning rate α** is a **hyperparameter** that sets the step size: step = gradient × α (2.5 × 0.01 = 0.025). Too small → learns very slowly. Too large → jumps over the minimum; the loss bounces or grows.
- **Batch size**: SGD uses 1 example per update (very noisy), mini-batch a small group (less noisy), full batch the whole set. **1,000 examples with batch 100 → 10 updates per epoch.**
- **Assignment**: compare α ∈ {0.001, 0.01, 0.1, 1} × batch ∈ {1, 16, full (120)} on Iris for accuracy, the loss curve, epochs to reach a target and speed.
  - **Teacher's results**: α too small learns slowly; SGD + α = 1 makes the loss swing; mini-batch with α = 1 reached 90% in 3 epochs; full batch is fastest (0.09 s).
  - → `writing_test/solutions/q8_lr_batch_iris.py` (same pattern: SGD at α 0.01 gets 97%, SGD at α 1 gets 67%, mini-batch at α 1 reaches 90% in 3 epochs).

## 07 Optimizer

- **Loss** says how wrong the model is, `backward()` finds the gradient, `step()` updates w and b. **The optimizer is the rule inside step().**
- **SGD**: w = w − α × slope. Like a person who only sees the ground under their feet. Steps shrink as the slope shrinks, so it is slow near the minimum and zig-zags in a narrow valley. After 6 rounds the loss goes 303.71 → 42.17; after 2,000 rounds (α = 0.01) it is **4.84**.
  - α turns the slope into a step. Round 1: α = 0.01 moves 1.20, α = 0.1 moves 11.97.
- **Momentum**: **v = β·v + slope**, **w = w − α·v**, with β = 0.9 (keep 90% of the old direction; β = 0 is plain SGD).
  - Round 1: v = −119.7, w = 1.20
  - Round 2: v = 0.9(−119.7) + (−85.3) = **−193.0**, w = **3.13**
  - It can overshoot: loss is 50.08 in round 3, then rises back to **132.82** in round 5. After 2,000 rounds: **1.47**, better than SGD's 4.84.
  - Like a ball with inertia: fast through gentle slopes, but it can roll past the minimum.
  > Note: your teacher's Momentum has **no (1 − β)** factor. Some books write v = βv + (1 − β)·slope. Use the slide's version in the exam.
- **Adam**: m = average of the slope, v = average of slope²; step = α·m̂ / (√v̂ + ε), where m̂ and v̂ are bias-corrected.
  - Round 1 with α = 0.5: m̂ = −119.72, v̂ = 14,332, √v̂ = 119.7, so the step = 0.5 for **both** w and b, even though their slopes differ 3.5×. That gives w = 0.50, b = 0.50.
  - **ε = 1e-8** stops division by zero when the gradient has been 0.
  - Loss for rounds 1–6: 303.71, 232.10, 171.63, 122.38, 84.21, 56.72. After 2,000 rounds: **1.47**.
  - Steep directions get smaller steps and gentle ones bigger, so it needs no feature scaling. It can still oscillate, so you must choose α.
- **Comparison**: SGD = follow the slope. Momentum = slope + inertia. Adam = inertia + a step size adapted for each parameter. **No method is always best.**
- **Each optimizer has its own good α** (MNIST, 2 epochs, batch 32):
  - SGD is best at α = 0.1 (0.936), Momentum at 0.01–0.1, Adam at 0.001–0.01 (0.949).
  - Adam at α = 0.1 only reaches 0.418. Tune α separately for each method.
  - → `writing_test/solutions/q9_optimizers_mnist.py` gives the same pattern: SGD 0.949 at α 0.1, Adam 0.965 at 0.001, Adam 0.583 at 0.1.
- **Loss can fall while accuracy stays the same**: the correct class's p goes 0.40 → 0.60, so cross-entropy goes 0.92 → 0.51, but the answer doesn't change. Read both loss and accuracy.
- **Schedulers** change α during training: **warmup** slowly raises α at the start, **decay** lowers it later. They are optional; start with a constant α.

---

## Teacher's practice questions (โจทย์ฝึกก่อนสอบ) with model answers

### From set 04
1. **What does ReLU give for z = −2 and z = 3?** ReLU(−2) = max(0, −2) = **0**; ReLU(3) = **3**.
2. **Why are several linear layers not enough?** Linear layers combine into one linear function: y = 2(3x + 1) + 4 = 6x + 6. The network can only learn straight-line relationships, however many layers it has. A non-linear activation is needed for curved or complex patterns.
3. **When comparing activation functions, what must stay the same?** Everything except the activation: the same data and train/validation split, the same network size, the same initialization and random seed, the same learning rate, batch size, number of epochs, loss and optimizer. Measure in the same way (the same accuracy target, timing the same part of the code).

### From set 05
1. **How do forward and backward differ?** Forward computes the prediction from the input with the current weights and changes nothing. Backward starts from the loss and uses the chain rule to compute the gradient of every weight and bias; the optimizer then uses those gradients to update.
2. **If the loss goes up after updating the weights, what should you check?**
   - **The learning rate:** too large overshoots the minimum (06: α = 0.1 on the car data grows the loss from 303 to 973).
   - **The update sign:** it must be w − α·gradient, not +.
   - **The gradients:** use a gradient check (`q5_gradient_check.py`).
   - **The data:** labels and inputs must match, and features should be scaled.
   - **Normal swings:** with SGD or Momentum, one batch's loss can rise temporarily, so look at the trend over epochs.
3. **How do batch and epoch differ?** A batch is the group of examples used for one update. An epoch is one complete pass over all the training data, so 1 epoch = ⌈examples / batch size⌉ updates.
4. **More layers made training better but validation worse. What does that mean?** **Overfitting**: the bigger model memorises the training data and generalises worse. Use the smaller model, or add regularization, more data or early stopping. Choose by validation, not training loss.
