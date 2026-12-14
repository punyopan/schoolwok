# Multiple-choice practice test

45 questions, one correct answer each. Write your answers down (for example 1-B, 2-D), then check them with [mcq_answers.md](mcq_answers.md). Aim for 38 or more.

The study page (`../study/exam_prep.html`) has 20 more questions, with explanations shown as you answer.

---

### Activation functions

**1.** Which activation function's output is always between 0 and 1?
A) ReLU  B) Tanh  C) Sigmoid  D) Leaky ReLU

**2.** tanh(0) equals:
A) 0  B) 0.5  C) 1  D) −1

**3.** ReLU(−3) equals:
A) −3  B) 3  C) 0  D) −0.03

**4.** Leaky ReLU with α = 0.01, evaluated at x = −5:
A) 0  B) −5  C) −0.05  D) 0.05

**5.** The derivative of tanh at x = 0 is:
A) 0  B) 0.25  C) 0.5  D) 1

**6.** Which statement about the relationship between tanh and sigmoid is true?
A) tanh(x) = σ(x) − 1  B) tanh(x) = 2σ(2x) − 1  C) tanh(x) = σ(x)²  D) They are unrelated

**7.** Which activation is used inside LSTM gates to decide how much to keep or forget?
A) ReLU  B) Softmax  C) Sigmoid  D) Linear

**8.** Which hidden activation does NOT suffer from saturation for large positive inputs?
A) Sigmoid  B) Tanh  C) ReLU  D) Step

**9.** Softmax applied to z = [1, 1, 1, 1] gives:
A) [1, 1, 1, 1]  B) [0.25, 0.25, 0.25, 0.25]  C) [0, 0, 0, 1]  D) [0.5, 0.5, 0.5, 0.5]

**10.** For a regression output (predicting a house price), the output layer should use:
A) Softmax  B) Sigmoid  C) Linear (no activation)  D) Tanh

### Propagation

**11.** In backpropagation, the gradients are calculated in which order?
A) Input layer to output layer  B) Output layer to input layer  C) Random order  D) All layers at the same time, independently

**12.** The mathematical rule at the heart of backpropagation is:
A) The product rule only  B) The chain rule  C) Bayes' rule  D) L'Hôpital's rule

**13.** If W1 has shape (128, 784) and X has shape (784, 64), Z1 = W1·X has shape:
A) (784, 128)  B) (64, 128)  C) (128, 64)  D) (128, 784)

**14.** dW must always have the same shape as:
A) X  B) Z  C) W  D) b

**15.** In dZ1 = W2ᵀ·dZ2 ⊙ g′(Z1), the symbol ⊙ means:
A) Matrix multiplication  B) Element-wise multiplication  C) Division  D) Transpose

**16.** Why do we store Z and A during the forward pass?
A) To print them  B) The backward pass needs them to compute gradients  C) To save memory  D) They are used to choose the learning rate

**17.** In gradient descent, the weights are updated with:
A) W = W + α·dW  B) W = W − α·dW  C) W = α·dW  D) W = W · dW

**18.** For sigmoid output with binary cross-entropy, ∂L/∂Z of the output is:
A) a − y  B) a(1 − a)  C) y − a  D) (a − y)²

### Neural networks and deep learning

**19.** A layer with 50 inputs and 20 outputs has how many parameters?
A) 70  B) 1,000  C) 1,020  D) 1,050

**20.** Increasing the batch size from 32 to 256 (same data) means:
A) More iterations per epoch  B) Fewer iterations per epoch  C) More epochs  D) More parameters

**21.** Training loss is high and validation loss is also high. This is most likely:
A) Overfitting  B) Underfitting  C) A perfect model  D) Data leakage

**22.** Which technique randomly turns off neurons during training?
A) Batch normalization  B) Dropout  C) L2 regularization  D) Early stopping

**23.** L1 regularization tends to:
A) Make weights exactly zero (sparse)  B) Make all weights equal  C) Increase the learning rate  D) Remove biases

**24.** Early stopping means:
A) Stop when training accuracy is 100%  B) Stop when the validation loss stops improving  C) Train for only one epoch  D) Stop when the learning rate is 0

**25.** Which optimizer keeps moving averages of both the gradient and the squared gradient?
A) SGD  B) Momentum  C) RMSprop  D) Adam

**26.** The learning rate is:
A) A parameter learned by backprop  B) A hyperparameter chosen before training  C) Always 0.1  D) The same as the batch size

**27.** Which set should you use to choose hyperparameters such as the learning rate?
A) Training set  B) Validation (dev) set  C) Test set  D) Any of them

**28.** A convolutional layer has far fewer parameters than a dense layer on the same image because:
A) It uses no biases  B) Its filter weights are shared across the whole image  C) It only uses ReLU  D) It skips pixels

**29.** Residual (skip) connections mainly help to:
A) Reduce the dataset size  B) Train very deep networks by letting gradients flow  C) Replace activation functions  D) Increase overfitting

**30.** Batch normalization normalizes each unit's values using:
A) The whole dataset's mean, during training  B) The current mini-batch's mean and variance  C) The weights' mean  D) The label distribution

### Datasets, loss, gradient descent and optimizers (slide sets 02, 06, 07)

**31.** In the Iris dataset, which is the label?
A) Petal length  B) Sepal width  C) The species name  D) All 4 measurements

**32.** An MNIST image has how many input features?
A) 10  B) 28  C) 784  D) 60,000

**33.** Which set should NEVER be used to train or choose the model?
A) Train  B) Validation  C) Test  D) Mini-batch

**34.** You compute the mean used for scaling from ALL the data (including test). This is an example of:
A) Data cleansing  B) Data leakage  C) Overfitting  D) Regularization

**35.** True value 5, prediction 2. The L1 and L2 losses are:
A) 3 and 3  B) 3 and 9  C) −3 and 9  D) 9 and 3

**36.** Which loss is pulled MORE by outliers?
A) MAE  B) MSE  C) Both equally  D) Neither

**37.** Binary cross-entropy for p = 0.8 when the true label is 1:
A) 0.8  B) 0.22  C) 1.61  D) 0.2

**38.** Gradient descent moves the parameters…
A) In the direction of the gradient  B) Opposite to the gradient  C) To a random place  D) Towards zero

**39.** w = 2, gradient = 4, learning rate 0.1. The new w is:
A) 2.4  B) 1.6  C) 1.8  D) 0.4

**40.** 1,000 training examples with batch size 100 give how many updates per epoch?
A) 1  B) 10  C) 100  D) 1,000

**41.** On your teacher's slides, the Momentum update is:
A) v = βv + gradient, w = w − αv  B) w = w − α·gradient  C) w = w − α·m̂/(√v̂ + ε)  D) v = gradient², w = w − v

**42.** With Momentum, what does β = 0 give?
A) Adam  B) Plain SGD  C) No learning  D) Full batch

**43.** What is ε (1e-8) used for in Adam?
A) The learning rate  B) Stopping division by zero  C) Momentum  D) Weight decay

**44.** On the MNIST slide, Adam at α = 0.1 got only 0.418 accuracy. The best conclusion is:
A) Adam is a bad optimizer  B) Each optimizer needs its own learning rate  C) MNIST is too hard  D) Use more epochs

**45.** In PyTorch, CrossEntropyLoss should receive:
A) Probabilities after softmax  B) Logits (raw scores)  C) One-hot labels only  D) Accuracy values
