# Mock exam: Neural networks and deep learning

Two practice papers based on your slide sets 02 to 07. Paper 1 covers activation functions, propagation and neural networks. Paper 2 covers datasets, loss, gradient descent and optimizers. Your teacher's real exam will be different, but it will probably ask questions like these. The teacher's own practice questions (โจทย์ฝึกก่อนสอบ) are in [../study/slide_notes.md](../study/slide_notes.md).

**Time:** about 2 hours. Do it on paper first, then check your answers.
- Model answers for Parts A and B: [solutions/written_answers.md](solutions/written_answers.md)
- Complete code for Part C: [solutions/](solutions/)

| Part | Type | Marks |
|---|---|---|
| A | Short written answers | 30 |
| B | Calculations by hand | 30 |
| C | Writing code | 40 |

---

## Part A: Short written answers (30 marks)

**A1.** (4 marks) What is an activation function? Why does a neural network need a *non-linear* activation in its hidden layers? What happens without one?

**A2.** (6 marks) Compare sigmoid, tanh and ReLU. For each, give the formula, its derivative, its output range, one advantage and one disadvantage.

**A3.** (4 marks) Explain the *vanishing gradient* problem. Which activation function causes it most, and why? Give two ways to reduce it.

**A4.** (3 marks) What is the "dying ReLU" problem? How does Leaky ReLU fix it?

**A5.** (4 marks) Describe the three steps of training a neural network on one mini-batch: the forward pass, the backward pass (backpropagation) and the update.

**A6.** (3 marks) Why do we use softmax in the output layer for multi-class classification? Why do we usually pair it with cross-entropy loss?

**A7.** (3 marks) Define *epoch*, *batch size* and *iteration*. Give the difference between batch, mini-batch and stochastic gradient descent.

**A8.** (3 marks) A model has 99% training accuracy but 88% test accuracy. What is the problem called, and what are three ways to fix it?

---

## Part B: Calculations by hand (30 marks)

Show your working. Round to 4 decimal places.

**B1.** (10 marks) One neuron with a sigmoid activation and loss L = ½(a − y)².
Inputs x = [2, −1], weights w = [0.3, 0.8], bias b = −0.2, target y = 1, learning rate α = 1.

  a) Forward pass: compute z, a and L.
  b) Backward pass: compute ∂L/∂a, ∂a/∂z, ∂L/∂z, ∂L/∂w₁, ∂L/∂w₂ and ∂L/∂b.
  c) Update the weights and bias with one step of gradient descent.
  d) Compute the new loss. Did it go down?

**B2.** (5 marks) The output layer gives scores z = [2.0, 1.0, 0.1].
  a) Compute softmax(z).
  b) The true class is class 0. Compute the cross-entropy loss.
  c) Compute ∂L/∂z for this example.

**B3.** (4 marks) A dense network has layers 784 → 64 → 32 → 10. How many trainable parameters (weights and biases) does it have? Show the count for each layer.

**B4.** (3 marks) A training set has 60,000 images and the batch size is 128.
  a) How many iterations make one epoch?
  b) How many weight updates happen in 10 epochs?

**B5.** (8 marks) A 2-2-1 network has a ReLU hidden layer and a linear output, with loss L = ½(ŷ − y)².
  x = [1, 2]ᵀ
  W1 = [[0.5, −1], [1, 0.5]], b1 = [0, 1]ᵀ
  W2 = [[1, −2]], b2 = [0.5], target y = −4

  a) Forward pass: compute Z1, A1, ŷ = Z2 and L.
  b) Backward pass: compute dZ2, dW2, dZ1, dW1 and db1.
  c) Which hidden unit's weights do not change, and why?
  d) Compute the new W2 with learning rate 0.1.

---

## Part C: Writing code (40 marks)

Use Python and NumPy only (no PyTorch, TensorFlow or Keras).

**C1.** (6 marks) Write functions `sigmoid`, `d_sigmoid`, `tanh`, `d_tanh`, `relu`, `d_relu`, `leaky_relu`, `d_leaky_relu` and a numerically stable `softmax` that works per column.
→ Solution: [solutions/q1_activations.py](solutions/q1_activations.py)

**C2.** (4 marks) Write a program that performs the B1 calculation and prints every step.
→ Solution: [solutions/q2_single_neuron.py](solutions/q2_single_neuron.py)

**C3.** (12 marks) Build a 2-layer network (2 → 4 tanh → 1 sigmoid) from scratch and train it on XOR with binary cross-entropy until it gets 100% accuracy. Explain why a single neuron cannot learn XOR.
→ Solution: [solutions/q3_xor_network.py](solutions/q3_xor_network.py)

**C4.** (12 marks) You are given code that loads the MNIST digit data and runs the training loop. Complete `init_params`, `relu`, `deriv_relu`, `softmax`, `one_hot`, `forward_prop`, `back_prop` and `update_params` for a 784 → 128 → 10 network, train it, and report the dev accuracy.
→ Solution (the complete file): [solutions/q4_mnist_network.py](solutions/q4_mnist_network.py). It reaches about 97% dev accuracy in 10 epochs.

**C5.** (6 marks) Write a gradient check that compares your backprop gradients with numerical gradients, (L(w + ε) − L(w − ε)) / 2ε, and reports the relative error.
→ Solution: [solutions/q5_gradient_check.py](solutions/q5_gradient_check.py)

**Possible follow-up questions on C4** (answers are in written_answers.md):
- Change the hidden activation to sigmoid. What happens to accuracy and speed, and why?
- What happens if the learning rate is 10? And if it is 0.0001?
- Add L2 regularization. Which lines change?

---

# Paper 2: Dataset, loss, gradient descent and optimizers (slide sets 02, 06, 07)

## Part A: Short written answers

**A9.** (3 marks) What is the difference between a *feature* and a *label*? Give the features and the label for Iris and for MNIST.

**A10.** (4 marks) What are the train, validation and test sets each used for? What is *data leakage*? Give one example and one way to prevent it.

**A11.** (3 marks) Write the formulas for MAE, MSE and RMSE. Which one is pulled more by outliers, and why?

**A12.** (3 marks) What happens if the learning rate is too small? And if it is too large? Is the learning rate a parameter or a hyperparameter?

**A13.** (6 marks) Compare SGD, Momentum and Adam: give each update rule, one advantage and one disadvantage.

**A14.** (2 marks) During training the loss went down but the accuracy stayed the same. How is that possible?

**A15.** (3 marks) Which output activation and which loss would you use for (a) predicting a house price, (b) "is this email spam?", (c) recognising digits 0–9?

## Part B: Calculations by hand

**B6.** (3 marks) The model is y′ = 34 − 4.6x. A car weighs 3,500 lb (x = 3.5) and really gets 18 mpg. Compute the prediction, the L1 loss and the L2 loss.

**B7.** (6 marks) Data: x = [1, 2, 3], y = [2, 4, 6]. Model y′ = wx + b with MSE loss, starting at w = 0, b = 0, α = 0.05.
  a) Compute the loss at the start.
  b) Compute ∂MSE/∂w and ∂MSE/∂b. (Use ∂MSE/∂w = 2·mean((y′ − y)·x), ∂MSE/∂b = 2·mean(y′ − y).)
  c) Compute the new w and b, and the new loss.

**B8.** (4 marks) Momentum with β = 0.9, α = 0.1, starting at w = 1, v = 0. The gradients in the first two rounds are 2 and then 1. Use v = βv + gradient and w = w − αv. Compute v and w after each round.

**B9.** (4 marks) Adam with α = 0.1, β₁ = 0.9, β₂ = 0.999, ε = 1e-8, m = v = 0. The first gradient is −50. Compute m, v, m̂, v̂, the step, and the new w if w started at 0. Why is the first Adam step always about α in size?

**B10.** (3 marks)
  a) A sigmoid output gives p = 0.9. Compute the binary cross-entropy if the true label is 1, and if it is 0.
  b) The probability of the correct class rises from 0.40 to 0.60. Compute the cross-entropy before and after.

**B11.** (3 marks) How many parameter updates happen in one epoch for: (a) 1,000 examples, batch 100; (b) Iris with 120 training flowers and batch 16; (c) full batch; (d) SGD (batch 1) on Iris?

**B12.** (3 marks) X has shape (4096, 10000) (features × examples). Layer 1 has 4 units and layer 2 has 1 unit. Give the shapes of W1, b1, Z1, W2 and Z2. What does broadcasting do when b1 is added?

## Part C: Writing code

**C6.** (6 marks) Write gradient descent for linear regression on the 7-car data (MSE loss, w = b = 0, α = 0.01). Print w, b and the loss for 6 rounds. The loss must match the slide: 303.71, 170.84, 103.17, …
→ Solution: [solutions/q6_gradient_descent.py](solutions/q6_gradient_descent.py)

**C7.** (8 marks) Write SGD, Momentum and Adam as classes with a `step(params, grads)` method, and compare them on the car data for 2,000 rounds.
→ Solution: [solutions/q7_optimizers.py](solutions/q7_optimizers.py). It gives SGD 4.84, Momentum 1.47, Adam 1.47, as on the slides.

**C8.** (8 marks) On Iris, compare learning rates 0.001, 0.01, 0.1 and 1 with batch sizes 1, 16 and 120 (full batch). Report accuracy, epochs to reach 90% and time per epoch.
→ Solution: [solutions/q8_lr_batch_iris.py](solutions/q8_lr_batch_iris.py)

**C9.** (6 marks) Compare SGD, Momentum and Adam on MNIST at α = 0.001, 0.01 and 0.1 (2 epochs, batch 32).
→ Solution: [solutions/q9_optimizers_mnist.py](solutions/q9_optimizers_mnist.py)

**C10.** (10 marks) Complete the `NeuralNetwork` class from slide set 03 (784 → 10 ReLU → 10 softmax, full-batch): `forward_prop`, `back_prop` (including the update), `one_hot`, `ReLU`, `deriv_ReLU`, `softmax`.
→ Solution: [solutions/q10_teacher_style_mnist.py](solutions/q10_teacher_style_mnist.py). It reaches 87% dev accuracy; the slide shows 86%.
