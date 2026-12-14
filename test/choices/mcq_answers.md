# Multiple-choice answers

Answers to [mcq_test.md](mcq_test.md), with the reason for each.

| # | Answer | Why |
|---|---|---|
| 1 | C | Sigmoid's range is (0, 1). Tanh is (−1, 1), ReLU is [0, ∞). |
| 2 | A | tanh is zero-centred: tanh(0) = 0. |
| 3 | C | max(0, −3) = 0. |
| 4 | C | 0.01 × (−5) = −0.05. |
| 5 | D | 1 − tanh²(0) = 1 − 0 = 1. |
| 6 | B | tanh(x) = 2σ(2x) − 1, which is a scaled and shifted sigmoid. |
| 7 | C | Gates need a value between 0 (block) and 1 (let through), which is what sigmoid gives. |
| 8 | C | ReLU's gradient is 1 for every x > 0; sigmoid and tanh flatten out. |
| 9 | B | Equal scores give equal probabilities, 1/4 each. |
| 10 | C | Prices can be any number, so the output must not be squashed. |
| 11 | B | It starts at the loss and works backwards. |
| 12 | B | ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w. |
| 13 | C | (128 × 784)·(784 × 64) = (128 × 64). |
| 14 | C | Every parameter gets one gradient value per entry. |
| 15 | B | Each element of W2ᵀ·dZ2 is multiplied by the matching g′(Z1). |
| 16 | B | For example, dW2 needs A1 and dZ1 needs Z1. |
| 17 | B | Step against the gradient, scaled by α. |
| 18 | A | Same simplification as softmax + cross-entropy. |
| 19 | C | 50 × 20 = 1,000 weights + 20 biases = 1,020. |
| 20 | B | Iterations per epoch = ⌈m / batch size⌉, so a bigger batch means fewer iterations. |
| 21 | B | High error on both sets means the model is too simple or undertrained. |
| 22 | B | Dropout zeroes random units with probability p during training only. |
| 23 | A | The \|w\| penalty pushes small weights all the way to 0. |
| 24 | B | Stop when dev loss stops improving, and keep the best weights. |
| 25 | D | Adam = momentum (gradient average) + RMSprop (squared-gradient average). |
| 26 | B | You set it; backprop does not learn it. |
| 27 | B | The test set is only for the final report, used once. |
| 28 | B | One small filter is reused at every position. |
| 29 | B | The skip path lets the gradient pass straight through, reducing vanishing gradients. |
| 30 | B | It uses mini-batch statistics in training and running averages at test time. |
| 31 | C | The label is the answer; the 4 measurements are the features. |
| 32 | C | 28 × 28 = 784 pixels. |
| 33 | C | Test is only for the final evaluation, after choosing. |
| 34 | B | Information from the test set leaked into training. Compute it from train only. |
| 35 | B | L1 = \|5 − 2\| = 3, L2 = (5 − 2)² = 9. |
| 36 | B | Squaring makes large errors much larger. |
| 37 | B | −log(0.8) = 0.22 (if the label were 0: −log(0.2) = 1.61). |
| 38 | B | The gradient points uphill (loss increases), so we step the other way. |
| 39 | B | 2 − 0.1 × 4 = 1.6 (slide set 05). |
| 40 | B | 1,000 / 100 = 10 (slide set 06). |
| 41 | A | Slide set 07, with β = 0.9. B is SGD and C is Adam. |
| 42 | B | v = gradient, so w = w − α·gradient. |
| 43 | B | If the gradient has been 0, v̂ = 0 and you'd divide by 0. |
| 44 | B | SGD was best at 0.1, Adam at 0.001–0.01. |
| 45 | B | It applies softmax internally (slide sets 04, 05). |
