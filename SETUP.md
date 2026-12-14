# Setting up this repo on another computer

## 1. Get the code

```bash
git clone https://github.com/punyopan/schoolwok.git
cd schoolwok
```

If Git is not installed, download it from https://git-scm.com.
Or skip Git: on the GitHub page click **Code → Download ZIP** and unzip it.

## 2. Install Python packages

Make a virtual environment:

```bash
python -m venv .venv
```

Turn it on:

| System | Command |
|---|---|
| Windows | `.venv\Scripts\activate` |
| Mac / Linux | `source .venv/bin/activate` |

Install the packages:

```bash
pip install numpy pandas matplotlib scikit-learn
```

If `venv` is blocked on a school PC, use this instead:
`pip install --user numpy pandas matplotlib scikit-learn`

## 3. Add the MNIST data

The data files are not in the repo because they are too big.

1. Download `train.csv` and `test.csv` from the Kaggle **Digit Recognizer** competition, or copy them from a USB drive.
2. Put them in `week4/digit-recognizer/`.
3. If you need week3, also put them in `week3/digit-recognizer/`.

## 4. Check that it works

```bash
python test/writing_test/practice/check.py --solutions
```

It should print **48/48 passed**.

## What runs where

| Folder | Needs | Runs on any PC? |
|---|---|---|
| `test/` (exam materials) | numpy, pandas, matplotlib, scikit-learn | Yes |
| `week3/train.py`, week4 `train.py`, `compare_activations.py`, `compare_depth.py` | **CuPy** (needs an NVIDIA GPU) | No. Use the fix below. |

**Fix for a PC with no NVIDIA GPU:** in the script, change

```python
import cupy as cp
```

to

```python
import numpy as cp
```

The script then runs on the CPU. It is slower but works.

If the PC does have an NVIDIA GPU: `pip install cupy-cuda12x`

## Opening the study page

`test/exam_prep.html` is an interactive study page. Open it in a browser by double-clicking it. GitHub only shows its code.

Online version: https://claude.ai/artifact/VF6sZX8yvvAdzbF6nH4r5p

## Pushing changes (optional)

You only need this if you change files and want to upload them.

```bash
git add -A
git commit -m "describe your change"
git push
```

`git push` asks you to sign in:

- **Username:** `punyopan`
- **Password:** a GitHub **personal access token**, not your normal password.

To make a token on github.com: Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate → tick **repo**.

**On a shared school computer, sign out when you finish.** On Windows: Credential Manager → Windows Credentials → remove `git:https://github.com`.
