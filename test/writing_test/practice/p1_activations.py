"""PRACTICE 1 - activation functions and derivatives            (about 15 min)

Fill in every TODO using NumPy only. Every function takes a NumPy array Z
and works element-wise (softmax works per COLUMN).
Do not look at solutions/q1_activations.py until you are done.

Check your work:   python check.py p1
"""

import numpy as np


def sigmoid(Z):
    # TODO: 1 / (1 + e^-z)
    raise NotImplementedError


def d_sigmoid(Z):
    # TODO: derivative of sigmoid. Hint: write it using sigmoid(Z) itself.
    raise NotImplementedError


def tanh(Z):
    # TODO
    raise NotImplementedError


def d_tanh(Z):
    # TODO: derivative of tanh. Hint: also uses tanh itself.
    raise NotImplementedError


def relu(Z):
    # TODO
    raise NotImplementedError


def d_relu(Z):
    # TODO: 1 where Z > 0, else 0. Return floats, not booleans.
    raise NotImplementedError


def leaky_relu(Z, alpha=0.01):
    # TODO
    raise NotImplementedError


def d_leaky_relu(Z, alpha=0.01):
    # TODO
    raise NotImplementedError


def softmax(Z):
    # TODO: Z has shape (classes, examples). Each column must sum to 1.
    # Subtract the max of each column before exp() so large values don't overflow.
    raise NotImplementedError
