"""Grades your practice files.

    python check.py            check all practice files (p1 to p6)
    python check.py p2         check one file
    python check.py --solutions   run the same checks on the solution files (to see what passing looks like)

Each test prints PASS, FAIL (with what was wrong) or TODO (not written yet).
"""

import importlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOLUTIONS = {"p1": "q1_activations", "p2": "q3_xor_network", "p3": "q4_mnist_network",
             "p4": "q6_gradient_descent", "p5": "q7_optimizers", "p6": "q10_teacher_style_mnist"}
results = {"PASS": 0, "FAIL": 0, "TODO": 0}


def test(name, fn):
    try:
        fn()
        status, msg = "PASS", ""
    except NotImplementedError:
        status, msg = "TODO", "not written yet"
    except AssertionError as e:
        status, msg = "FAIL", str(e)
    except Exception as e:
        status, msg = "FAIL", f"{type(e).__name__}: {e}"
    results[status] += 1
    print(f"  [{status}] {name}" + (f"  -> {msg}" if msg else ""))


def close(got, want, what, tol=1e-6):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape, f"{what}: shape {got.shape}, expected {want.shape}"
    assert np.allclose(got, want, atol=tol), f"{what}: got {np.round(got, 4).tolist()}, expected {np.round(want, 4).tolist()}"


def numgrad(f, P, eps=1e-5):
    g = np.zeros_like(P)
    for i in np.ndindex(P.shape):
        old = P[i]
        P[i] = old + eps
        a = f()
        P[i] = old - eps
        b = f()
        P[i] = old
        g[i] = (a - b) / (2 * eps)
    return g


Z = np.array([-3.0, -1.0, -0.2, 0.4, 1.0, 2.5])


# ---------------------------------------------------------------- p1

def check_p1(m):
    s = 1 / (1 + np.exp(-Z))
    test("sigmoid values", lambda: close(m.sigmoid(Z), s, "sigmoid"))
    test("sigmoid(0) = 0.5", lambda: close(m.sigmoid(np.array([0.0])), [0.5], "sigmoid(0)"))
    test("d_sigmoid values", lambda: close(m.d_sigmoid(Z), s * (1 - s), "d_sigmoid"))
    test("d_sigmoid max is 0.25", lambda: close(m.d_sigmoid(np.array([0.0])), [0.25], "d_sigmoid(0)"))
    test("tanh values", lambda: close(m.tanh(Z), np.tanh(Z), "tanh"))
    test("d_tanh values", lambda: close(m.d_tanh(Z), 1 - np.tanh(Z) ** 2, "d_tanh"))
    test("relu values", lambda: close(m.relu(Z), np.maximum(0, Z), "relu"))
    test("d_relu values", lambda: close(m.d_relu(Z), (Z > 0).astype(float), "d_relu"))
    test("leaky_relu values", lambda: close(m.leaky_relu(Z), np.where(Z > 0, Z, 0.01 * Z), "leaky_relu"))
    test("leaky_relu alpha=0.2", lambda: close(m.leaky_relu(Z, 0.2), np.where(Z > 0, Z, 0.2 * Z), "leaky_relu(alpha=0.2)"))
    test("d_leaky_relu values", lambda: close(m.d_leaky_relu(Z), np.where(Z > 0, 1, 0.01), "d_leaky_relu"))

    def softmax_values():
        p = m.softmax(np.array([[2.0, 0.0], [1.0, 0.0], [0.1, 0.0]]))
        close(p[:, 0], [0.65900114, 0.24243297, 0.09856589], "softmax column [2, 1, 0.1]")
        close(p[:, 1], [1 / 3] * 3, "softmax column [0, 0, 0]")

    def softmax_stable():
        p = m.softmax(np.array([[1000.0], [1001.0]]))
        assert np.all(np.isfinite(p)), "got nan/inf for [1000, 1001]: subtract the column max before exp()"
        close(p.ravel(), [0.26894142, 0.73105858], "softmax [1000, 1001]")

    test("softmax values, per column", softmax_values)
    test("softmax with large numbers (no overflow)", softmax_stable)


# ---------------------------------------------------------------- p2

def check_p2(m):
    def shapes():
        p = m.init_params(2, 4, 1)
        for k, s in {"W1": (4, 2), "b1": (4, 1), "W2": (1, 4), "b2": (1, 1)}.items():
            assert k in p, f"missing key {k}"
            assert p[k].shape == s, f"{k} shape {p[k].shape}, expected {s}"
        assert np.any(p["W1"] != 0), "W1 is all zeros: every hidden unit would learn the same thing (symmetry)"
        assert np.all(p["b1"] == 0), "b1 should start at zero"

    def fwd():
        p = {"W1": np.array([[1.0, -1.0], [0.5, 0.5]]), "b1": np.array([[0.0], [-0.5]]),
             "W2": np.array([[2.0, -1.0]]), "b2": np.array([[0.1]])}
        X = np.array([[1.0, 0.0], [0.0, 1.0]])
        c = m.forward(p, X)
        Z1 = p["W1"] @ X + p["b1"]
        A1 = np.tanh(Z1)
        Z2 = p["W2"] @ A1 + p["b2"]
        close(c["Z1"], Z1, "Z1")
        close(c["A1"], A1, "A1 (tanh)")
        close(c["Z2"], Z2, "Z2")
        close(c["A2"], 1 / (1 + np.exp(-Z2)), "A2 (sigmoid)")

    def loss():
        A2 = np.array([[0.9, 0.2, 0.6]])
        Y = np.array([[1.0, 0.0, 1.0]])
        want = -np.mean(Y * np.log(A2) + (1 - Y) * np.log(1 - A2))
        close(m.compute_loss(A2, Y), want, "binary cross-entropy", tol=1e-6)

    def grads():
        rng = np.random.default_rng(3)
        p = {"W1": rng.standard_normal((3, 2)), "b1": rng.standard_normal((3, 1)),
             "W2": rng.standard_normal((1, 3)), "b2": rng.standard_normal((1, 1))}
        X = rng.standard_normal((2, 5))
        Y = (rng.random((1, 5)) > 0.5).astype(float)
        g = m.backward(p, m.forward(p, X), X, Y)
        for k in p:
            want = numgrad(lambda: m.compute_loss(m.forward(p, X)["A2"], Y), p[k])
            close(g["d" + k], want, f"d{k} vs numerical gradient", tol=1e-6)

    def upd():
        p = {"W1": np.ones((2, 2)), "b1": np.zeros((2, 1)), "W2": np.ones((1, 2)), "b2": np.zeros((1, 1))}
        g = {"dW1": np.full((2, 2), 2.0), "db1": np.ones((2, 1)), "dW2": np.ones((1, 2)), "db2": np.ones((1, 1))}
        new = m.update(p, g, 0.1)
        close(new["W1"], np.full((2, 2), 0.8), "W1 after update")
        close(new["b2"], [[-0.1]], "b2 after update")

    def learns_xor():
        params, losses = m.train(m.X_XOR, m.Y_XOR, print_every=0)
        assert losses[-1] < losses[0], f"loss did not go down ({losses[0]:.3f} -> {losses[-1]:.3f})"
        acc = np.mean(m.predict(params, m.X_XOR) == m.Y_XOR)
        assert acc == 1.0, f"XOR accuracy {acc:.0%}, expected 100%"

    test("init_params shapes and not all zero", shapes)
    test("forward pass values", fwd)
    test("binary cross-entropy loss", loss)
    test("backward matches numerical gradients", grads)
    test("update (gradient descent step)", upd)
    test("trains to 100% on XOR", learns_xor)


# ---------------------------------------------------------------- p3

def check_p3(m):
    def init():
        W1, b1, W2, b2 = m.init_params(784, 128, 10)
        assert W1.shape == (128, 784) and b1.shape == (128, 1), f"layer 1 shapes {W1.shape}, {b1.shape}"
        assert W2.shape == (10, 128) and b2.shape == (10, 1), f"layer 2 shapes {W2.shape}, {b2.shape}"
        assert np.all(b1 == 0) and np.all(b2 == 0), "biases should start at zero"
        std = W1.std()
        assert 0.035 < std < 0.065, f"W1 std is {std:.4f}; He init gives about sqrt(2/784) = 0.0505"

    test("init_params shapes and He scale", init)
    test("relu", lambda: close(m.relu(Z), np.maximum(0, Z), "relu"))
    test("deriv_relu", lambda: close(m.deriv_relu(Z), (Z > 0).astype(float), "deriv_relu"))
    test("softmax columns sum to 1", lambda: close(m.softmax(np.array([[2.0, 1000.0], [1.0, 1001.0]])).sum(axis=0), [1, 1], "column sums"))
    test("one_hot", lambda: close(m.one_hot(np.array([3, 0]), 4), [[0, 1], [0, 0], [0, 0], [1, 0]], "one_hot([3, 0], 4)"))

    rng = np.random.default_rng(5)
    X = rng.standard_normal((6, 7))
    Y = rng.integers(0, 3, size=7)
    P = [rng.standard_normal((4, 6)), rng.standard_normal((4, 1)), rng.standard_normal((3, 4)), rng.standard_normal((3, 1))]

    def fwd():
        Z1, A1, Z2, A2 = m.forward_prop(*P, X)
        wZ1 = P[0] @ X + P[1]
        wZ2 = P[2] @ np.maximum(wZ1, 0) + P[3]
        e = np.exp(wZ2 - wZ2.max(axis=0))
        close(Z1, wZ1, "Z1")
        close(A1, np.maximum(wZ1, 0), "A1")
        close(Z2, wZ2, "Z2")
        close(A2, e / e.sum(axis=0), "A2")

    def grads():
        Z1, A1, Z2, A2 = m.forward_prop(*P, X)
        got = m.back_prop(Z1, A1, A2, P[0], P[2], X, Y)
        for name, Pk, G in zip(["dW1", "db1", "dW2", "db2"], P, got):
            want = numgrad(lambda: m.cross_entropy(m.forward_prop(*P, X)[3], Y), Pk)
            close(G, want, f"{name} vs numerical gradient", tol=1e-6)

    def upd():
        ones = [np.ones((2, 2))] * 4
        out = m.update_params(*ones, *[np.full((2, 2), 3.0)] * 4, 0.5)
        for o in out:
            close(o, np.full((2, 2), -0.5), "parameter after update")

    test("forward_prop values", fwd)
    test("back_prop matches numerical gradients", grads)
    test("update_params", upd)


# ---------------------------------------------------------------- p4

XC = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])
YC = np.array([18, 15, 18, 16, 15, 14, 24], dtype=float)


def check_p4(m):
    y, yp = np.array([5.0, 1.0, 3.0]), np.array([2.0, 2.0, 3.0])
    test("mae", lambda: close(m.mae(y, yp), 4 / 3, "mae([5,1,3], [2,2,3])"))
    test("mse", lambda: close(m.mse(y, yp), 10 / 3, "mse([5,1,3], [2,2,3])"))
    test("rmse", lambda: close(m.rmse(y, yp), np.sqrt(10 / 3), "rmse"))
    test("binary cross-entropy (slide: p = 0.8)", lambda: (close(m.binary_cross_entropy(1, 0.8), 0.22314355, "BCE y=1"),
                                                         close(m.binary_cross_entropy(0, 0.8), 1.60943791, "BCE y=0")))
    test("predict (slide: 34 - 4.6 * 4 = 15.6)", lambda: close(m.predict(-4.6, 34, 4), 15.6, "predict"))
    test("gradients at w = b = 0 (slide: -119.7, -34.3)",
         lambda: close(m.gradients(0.0, 0.0, XC, YC), [-119.72, -34.2857], "(dw, db)", tol=0.01))

    def gd():
        w, b = m.gradient_descent(XC, YC, lr=0.01, rounds=5)
        close([w, b], [3.40, 1.01], "w, b after 5 updates (slide round 6)", tol=0.01)

    test("gradient_descent matches the slide table", gd)


# ---------------------------------------------------------------- p5

def gd_run(opt, rounds):
    w, b = np.array(0.0), np.array(0.0)
    for _ in range(rounds):
        e = w * XC + b - YC
        w, b = opt.step([w, b], [2 * np.mean(e * XC), 2 * np.mean(e)])
    return float(w), float(b), float(np.mean((w * XC + b - YC) ** 2))


def check_p5(m):
    test("SGD one step", lambda: close(m.SGD(0.1).step([np.array(2.0)], [np.array(4.0)]), [1.6], "w = 2 - 0.1*4 (slide 05)"))
    test("SGD on cars, 6 rounds (slide: w 3.61, b 1.09)", lambda: close(gd_run(m.SGD(0.01), 6)[:2], [3.61, 1.09], "w, b", tol=0.01))
    test("Momentum round 2 (slide: w = 3.13)", lambda: close(gd_run(m.Momentum(0.01), 2)[0], 3.127, "w", tol=0.01))
    test("Momentum keeps velocity between steps",
         lambda: close(gd_run(m.Momentum(0.01), 4)[2], 132.82, "loss after 4 updates (slide: 132.82)", tol=0.05))
    test("Momentum 2,000 rounds (slide: 1.47)", lambda: close(gd_run(m.Momentum(0.01), 2000)[2], 1.47, "loss", tol=0.01))
    test("Adam first step is alpha for every parameter", lambda: close(gd_run(m.Adam(0.5), 1)[:2], [0.5, 0.5], "w, b"))
    test("Adam 2,000 rounds (slide: 1.47)", lambda: close(gd_run(m.Adam(0.5), 2000)[2], 1.47, "loss", tol=0.01))
    test("Adam eps avoids divide by zero", lambda: close(m.Adam(0.1).step([np.array(1.0)], [np.array(0.0)]), [1.0], "w with zero gradient"))


# ---------------------------------------------------------------- p6

def check_p6(m):
    test("ReLU", lambda: close(m.ReLU(Z), np.maximum(0, Z), "ReLU"))
    test("deriv_ReLU", lambda: close(m.deriv_ReLU(Z), (Z > 0).astype(float), "deriv_ReLU"))
    test("softmax columns sum to 1", lambda: close(m.softmax(np.array([[2.0, 0.0], [1.0, 5.0]])).sum(axis=0), [1, 1], "column sums"))
    test("one_hot", lambda: close(m.one_hot(np.array([3, 0]))[[0, 3]], [[0, 1], [1, 0]], "rows 0 and 3 of one_hot([3, 0])"))

    rng = np.random.default_rng(2)
    X = rng.random((6, 9))
    Y = rng.integers(0, 10, size=9)

    def fwd():
        net = m.NeuralNetwork(6, 5, 10)
        Z1, A1, Z2, A2 = net.forward_prop(X)
        close(Z1, net.W1 @ X + net.b1, "Z1")
        close(A1, np.maximum(Z1, 0), "A1")
        close(A2.sum(axis=0), np.ones(9), "A2 column sums")

    def bp():
        net = m.NeuralNetwork(6, 5, 10)
        before = [net.W1.copy(), net.b1.copy(), net.W2.copy(), net.b2.copy()]

        def loss():
            A = net.forward_prop(X)[3]
            return -np.mean(np.log(A[Y, np.arange(Y.size)]))
        want = [numgrad(loss, p) for p in (net.W1, net.b1, net.W2, net.b2)]
        net.back_prop(*net.forward_prop(X), X, Y, alpha=0.5)
        after = [net.W1, net.b1, net.W2, net.b2]
        for name, b0, a, g in zip(["W1", "b1", "W2", "b2"], before, after, want):
            close(a, b0 - 0.5 * g, f"{name} after one update", tol=1e-5)

    test("forward_prop", fwd)
    test("back_prop updates every parameter correctly", bp)


CHECKS = {"p1": check_p1, "p2": check_p2, "p3": check_p3, "p4": check_p4, "p5": check_p5, "p6": check_p6}


if __name__ == "__main__":
    use_solutions = "--solutions" in sys.argv
    which = [a for a in sys.argv[1:] if a in CHECKS] or list(CHECKS)
    if use_solutions:
        sys.path.insert(0, str(HERE.parent / "solutions"))
    for key in which:
        module_name = SOLUTIONS[key] if use_solutions else next(p.stem for p in HERE.glob(f"{key}_*.py"))
        print(f"\n{module_name}.py")
        CHECKS[key](importlib.import_module(module_name))
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} still TODO")
