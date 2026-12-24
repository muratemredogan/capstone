"""Analytic Hierarchy Process (Saaty, 1990): weights from a pairwise comparison matrix and consistency ratio."""
from __future__ import annotations
import numpy as np

RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp_weights(matrix) -> dict:
    A = np.asarray(matrix, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or not np.allclose(A * A.T, 1.0, atol=1e-6):
        raise ValueError("Pairwise matrix must be square and reciprocal (a_ji = 1 / a_ij).")
    vals, vecs = np.linalg.eig(A)
    i = int(np.argmax(vals.real))
    w = np.abs(vecs[:, i].real); w = w / w.sum()
    lam = float(vals[i].real)
    ci = (lam - n) / (n - 1) if n > 2 else 0.0
    ri = RANDOM_INDEX.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return {"weights": w.tolist(), "lambda_max": lam, "CI": ci, "CR": cr, "consistent": cr <= 0.10}
