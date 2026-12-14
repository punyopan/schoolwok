"""งาน ชุด 03 - Neural Network: Forward propagation, Backpropagation, accuracy ≈ 86%

The slide builds a network for MNIST and reports accuracy = 86%.
This file:
  1. follows the data through each layer and prints the SHAPES (Z = WA + b, A = g(Z))
  2. shows the output: 10 scores -> softmax -> the predicted class
  3. runs Backpropagation once and prints the gradient shapes (one dW, db per layer)
  4. trains the network and reports validation accuracy (beats the slide's 86%)

Run:  python a03_neural_network.py
"""

import numpy as np

from mnist_lab import SGD, NeuralNetwork, cross_entropy, load_mnist, train

LAYERS = [784, 64, 10]              # input 784 pixels -> 64 hidden -> 10 digits
X_train, y_train, X_val, y_val = data = load_mnist()
net = NeuralNetwork(LAYERS, activation="relu", seed=0)

# ---------------------------------------------------------------- 1. forward, layer by layer
print("\n1. FORWARD PROPAGATION on a batch of 5 images (columns = examples)")
X = X_train[:, :5]
A = X
print(f"A0 = X            shape {A.shape}")
for l, (W, b) in enumerate(zip(net.W, net.b), start=1):
    Z = W @ A + b
    last = l == len(net.W)
    A = np.exp(Z - Z.max(0)) / np.exp(Z - Z.max(0)).sum(0) if last else np.maximum(Z, 0)
    print(f"layer {l}: W {W.shape} @ A{l-1} + b {b.shape} = Z{l} {Z.shape}"
          f"  -> A{l} = {'softmax' if last else 'ReLU'}(Z{l}) {A.shape}")

# ---------------------------------------------------------------- 2. output
print("\n2. OUTPUT before training (random weights)")
probs = net.forward(X)
np.set_printoptions(precision=2, suppress=True)
print("softmax of example 0 (10 probabilities, sum = 1):", probs[:, 0], "sum", probs[:, 0].sum())
print("predicted:", probs.argmax(0), "  true labels:", y_train[:5])
print(f"loss before training: {cross_entropy(probs, y_train[:5]):.3f}  (about ln 10 = 2.30 = guessing)")

# ---------------------------------------------------------------- 3. backward once
print("\n3. BACKPROPAGATION once: one gradient for every W and b")
grads = net.backward(y_train[:5])
L = len(net.W)
for l in range(L):
    print(f"dW{l+1} {grads[l].shape} (same as W{l+1})   db{l+1} {grads[L+l].shape} (same as b{l+1})")
n_params = sum(p.size for p in net.params())
print(f"total parameters = {n_params:,} "
      f"(784*64 + 64 + 64*10 + 10)")

# ---------------------------------------------------------------- 4. train
print("\n4. TRAIN: 5 epochs, mini-batch 64, SGD α = 0.1")
hist = train(net, SGD(0.1), data, epochs=5, batch_size=64, label="784-64-10 ReLU")
print(f"\nvalidation accuracy = {hist['val_acc'][-1]:.1%}   (slide 03: 86%)")

print("\n5 validation examples:")
pred = net.predict(X_val[:, :5])
for p, t in zip(pred, y_val[:5]):
    print(f"  predicted {p}  true {t}  {'OK' if p == t else 'WRONG'}")
