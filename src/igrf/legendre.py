"""
src/igrf/legendre.py
====================
Schmidt quasi-normalized associated Legendre functions.

CANONICAL module — do not modify the core logic.

Exports:
  schmidt_legendre(n_max, theta) -> (P, dP)
  compute_legendre               -> alias for schmidt_legendre
"""

import numpy as np


def schmidt_legendre(n_max: int, theta: float):
    """
    Compute Schmidt quasi-normalized associated Legendre functions and their
    derivatives with respect to theta.

    Parameters
    ----------
    n_max : int
        Maximum degree (inclusive).
    theta : float
        Colatitude in radians (0 = North pole).

    Returns
    -------
    P : np.ndarray, shape (n_max+1, n_max+1)
        P[n, m] = Schmidt quasi-normalized P_n^m(cos theta)
    dP : np.ndarray, shape (n_max+1, n_max+1)
        dP[n, m] = d/d(theta) P[n, m]
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    P = np.zeros((n_max + 1, n_max + 1))
    dP = np.zeros((n_max + 1, n_max + 1))

    # Seed values
    P[0, 0] = 1.0
    dP[0, 0] = 0.0

    # Diagonal recurrence: P[n,n]
    for n in range(1, n_max + 1):
        P[n, n] = sin_t * P[n - 1, n - 1] * np.sqrt((2 * n - 1) / (2 * n))
        dP[n, n] = (
            cos_t * P[n - 1, n - 1] * np.sqrt((2 * n - 1) / (2 * n))
            + sin_t * dP[n - 1, n - 1] * np.sqrt((2 * n - 1) / (2 * n))
        )

    # Sub-diagonal and column recurrence: P[n, m] for m < n
    for n in range(1, n_max + 1):
        for m in range(0, n):
            if n == 1 and m == 0:
                P[1, 0] = cos_t * P[0, 0]
                dP[1, 0] = -sin_t * P[0, 0] + cos_t * dP[0, 0]
            else:
                a_nm = np.sqrt(((2 * n - 1) * (2 * n + 1)) / ((n - m) * (n + m)))
                b_nm = np.sqrt(
                    ((2 * n + 1) * (n + m - 1) * (n - m - 1))
                    / ((n - m) * (n + m) * (2 * n - 3))
                )
                P[n, m] = a_nm * cos_t * P[n - 1, m] - b_nm * P[n - 2, m]
                dP[n, m] = a_nm * (
                    -sin_t * P[n - 1, m] + cos_t * dP[n - 1, m]
                ) - b_nm * dP[n - 2, m]

    return P, dP


# Alias so legacy code that calls compute_legendre() still works.
compute_legendre = schmidt_legendre


if __name__ == "__main__":
    P, dP = schmidt_legendre(3, np.deg2rad(45.0))
    print("P shape:", P.shape)
    print("P[0,0]:", P[0, 0])
    assert P[0, 0] == 1.0, "P[0,0] must be 1"
    print("legendre.py self-test passed.")
