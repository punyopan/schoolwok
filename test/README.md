# Exam study folder

Everything for the ว30263 exam, based on your slide sets 02 to 07: datasets, neural networks, activation functions, propagation, gradient descent and optimizers.

## What's in this folder

```
test/
├── ปัญญาประดิษฐ์_02 … _07.pdf   your teacher's slides (on your laptop only, not on GitHub)
├── digit-recognizer.zip         the MNIST data (on your laptop only; GitHub has aiiv/digit-recognizer.zip)
├── exam_prep.html               interactive page: graphs, worked example, optimizer tool, 27-question quiz, formula sheet
├── study/
│   └── slide_notes.md           ★ summary of every slide set + the teacher's practice questions with answers
├── assignments/                 ★ every slide's assignment (งาน), solved on the digit-recognizer data
│   ├── README.md                what each one asks + the results
│   ├── mnist_lab.py             shared code: data loader, network, SGD/Momentum/Adam, training loop
│   ├── a02_read_mnist.py        ชุด 02: read the CSV, show a digit, cleansing + leakage checks
│   ├── a03_neural_network.py    ชุด 03: shapes through each layer, backprop once, train (slide: 86%)
│   ├── a04_activations.py       ชุด 04: compare activations (accuracy, epochs to 85%, sec/epoch)
│   ├── a05_layers_nodes.py      ชุด 05: 1, 2, 3 layers × 10, 100 nodes
│   ├── a06_lr_batch.py          ชุด 06: α 0.001–1 × batch 1, 16, full
│   ├── a07_optimizers.py        ชุด 07: SGD, Momentum, Adam × α
│   └── results/                 the tables (.csv) and graphs (.png) they make
├── weekly_work/                 your own class code from week 3, week 4 and aiiv, with results
├── writing_test/
│   ├── example_exam.md          2 mock papers: written (A), by hand (B), coding (C)
│   ├── solutions/
│   │   ├── written_answers.md   answers for Parts A and B of both papers
│   │   ├── q1_activations.py         activation functions + derivatives
│   │   ├── q2_single_neuron.py       one backprop step, every value printed
│   │   ├── q3_xor_network.py         2-layer network that learns XOR
│   │   ├── q4_mnist_network.py       complete MNIST network (97% dev)
│   │   ├── q5_gradient_check.py      checks backprop with numerical gradients
│   │   ├── q6_gradient_descent.py    slide 06: losses + gradient descent table (303.71, 170.84, …)
│   │   ├── q7_optimizers.py          slide 07: SGD, Momentum, Adam (4.84, 1.47, 1.47)
│   │   ├── q8_lr_batch_iris.py       slide 06 assignment: learning rate × batch size on Iris
│   │   ├── q9_optimizers_mnist.py    slide 07: optimizers × learning rate on MNIST
│   │   └── q10_teacher_style_mnist.py  slide 03: the teacher's NeuralNetwork class (87% dev)
│   └── practice/                YOU write the code here
│       ├── p1_activations.py          (15 min)
│       ├── p2_xor_network.py          (30 min)
│       ├── p3_mnist_network.py        (40 min)
│       ├── p4_gradient_descent.py     (20 min)
│       ├── p5_optimizers.py           (25 min)
│       ├── p6_teacher_style_mnist.py  (30 min)
│       └── check.py                   grades your practice files (48 tests)
└── choices/
    ├── mcq_test.md              45 multiple-choice questions
    └── mcq_answers.md           answer key with reasons
```

## Running the assignments

```bash
cd assignments
python a02_read_mnist.py        # then a03 … a07
```

They find the data by themselves: an unzipped `test/digit-recognizer/` or `week4/digit-recognizer/` folder, or else straight from `test/digit-recognizer.zip` or `aiiv/digit-recognizer.zip`. They use plain NumPy, so no GPU is needed.

## How to practise writing code

1. Open a file in `writing_test/practice/` and replace each `raise NotImplementedError` with your code.
2. Check it from the `practice` folder:
   ```
   cd writing_test/practice
   ../../../../.venv/bin/python check.py p1      (or p2 … p6, or nothing for all)
   ```
   Each test says PASS, FAIL (with what was wrong) or TODO. Many tests use the exact numbers from your slides.
3. When everything passes, run the file itself.
4. Only then compare with `solutions/`.

## Things on the slides that don't add up

`study/slide_notes.md` explains each one:
- **Thailand / Jamaica / Dubai slide (set 03):** the Sigmoid, tanh and Softmax values are illustrations, not real calculations.
- **Gradient descent slide (set 06):** the "minimum" w ≈ −5.44, b ≈ 35.94 doesn't fit the 7 cars. The real minimum is w = −4.57, b = 33.59, MSE = 1.47.
- **Momentum (set 07):** your teacher writes v = βv + g, without (1 − β). Use the slide's version.

## Suggested order for tonight

1. **`study/slide_notes.md`.** Read it all, especially the teacher's practice questions at the end.
2. **Formula sheet** on the study page. Learn the derivatives and the SGD, Momentum and Adam rules.
3. **Both mock papers, Part B**, on paper. Check with `written_answers.md`.
4. **Practice p4 and p5** (gradient descent and optimizers: new material), then p1, p2 and p6.
5. **Part A of both papers**, out loud or in writing.
6. **`choices/mcq_test.md`**, then the study page quiz.
