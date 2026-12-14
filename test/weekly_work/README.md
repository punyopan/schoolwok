# Your weekly work (examples)

Copies of the code you wrote in class, with the results it produced. Use them as worked examples. The cleaner exam versions of the same tasks are in `../assignments/`.

| Folder | What it is | Slide set | Clean version |
|---|---|---|---|
| `week3/code.py` | Read `train.csv` and show one digit | 02 | `assignments/a02_read_mnist.py` |
| `week3/train_numpy.py` | 784 → hidden → 10 network in NumPy, writes `submission.csv` for Kaggle | 03, 05 | `assignments/a03_neural_network.py` |
| `week3/train.py` | Same network on the GPU (CuPy) | 03, 05 | |
| `week4/compare_activations.py` | Compares activations: accuracy, epochs to 85%, seconds/epoch | 04 | `assignments/a04_activations.py` |
| `week4/compare_depth.py` | Compares 1, 2, 3 layers × 10, 100 nodes | 05 | `assignments/a05_layers_nodes.py` |
| `week4/*.csv, *.png` | Results of the two comparisons (`_1024` = 1024 hidden units) | 04, 05 | |
| `aiiv_lr_batch_iris/grade.py` | Learning rate × batch size on **Iris** with PyTorch | 06 | `assignments/a06_lr_batch.py` (same task on digits) |

## Running them

- These scripts look for the data in a `digit-recognizer/` folder **next to the script**. Unzip `test/digit-recognizer.zip` (or `aiiv/digit-recognizer.zip`) into `week3/` or `week4/` here first.
- `train.py`, `compare_activations.py` and `compare_depth.py` use **CuPy**, which needs an NVIDIA GPU. With no GPU, change `import cupy as cp` to `import numpy as cp`.
- `aiiv_lr_batch_iris/grade.py` needs PyTorch: `pip install torch`.
