"""Exact rational spectral bounds and outward-rounded scalar arithmetic.

Inputs are exact stored binary64 numbers or Fraction objects. Interval endpoints
are converted from their exact binary representation, without an intermediate
conversion through the default-precision mpmath context.
"""
from fractions import Fraction
import math

import numpy as np
from mpmath.ctx_iv import MPIntervalContext


def interval_context(precision=120):
    ctx = MPIntervalContext()
    ctx.prec = precision
    return ctx


def rational(value):
    return value if isinstance(value, Fraction) else Fraction(float(value))


def interval(ctx, value):
    value = rational(value)
    return ctx.mpf(value.numerator) / ctx.mpf(value.denominator)


def _endpoint(raw):
    sign, mantissa, exponent, bits = raw
    if bits < 0:
        raise ValueError("non-finite interval endpoint")
    return (-1 if sign else 1) * Fraction(mantissa) * Fraction(2) ** exponent


def lower(value):
    return _endpoint(value._mpi_[0])


def upper(value):
    return _endpoint(value._mpi_[1])


def spectral_upper(matrix):
    """Return a rational upper bound, verified via positive-definite elimination."""
    M = [[rational(v) for v in row] for row in matrix]
    n = len(M)
    if not n or not M[0] or any(len(row) != len(M[0]) for row in M):
        raise ValueError("expected a nonempty rectangular matrix")
    G = [[sum(a*b for a,b in zip(M[i],M[j])) for j in range(n)] for i in range(n)]
    if not any(G[i][i] for i in range(n)):
        return Fraction(0)
    s = float(np.linalg.svd(np.asarray(M, dtype=float), compute_uv=False)[0])
    if not math.isfinite(s):
        raise ValueError("non-finite spectral estimate")
    for rel in (1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-3):
        t = rational(s * (1 + rel)) + Fraction(1, 10**30)
        A = [[(t*t if i == j else 0) - G[i][j] for j in range(n)] for i in range(n)]
        for k in range(n):
            if A[k][k] <= 0:
                break
            for i in range(k+1,n):
                f = A[i][k] / A[k][k]
                for j in range(k,n):
                    A[i][j] -= f*A[k][j]
        else:
            return t
    # Exact, more conservative fallback: Frobenius norm <= integer upper bound.
    return Fraction(math.isqrt(math.ceil(sum(G[i][i] for i in range(n)))) + 1)


def local_spectral_upper(ctx, W, b, x, radius):
    """Bound ||diag(tanh'(h)) W|| on the Euclidean ball, with outward rounding."""
    r = rational(radius)
    if r < 0:
        raise ValueError("radius must be nonnegative")
    M = []
    for row, bias in zip(W, b):
        h = sum((rational(w)*rational(v) for w,v in zip(row,x)), rational(bias))
        eta = interval(ctx,r)*ctx.sqrt(interval(ctx,sum(rational(w)**2 for w in row)))
        hm = max(Fraction(0),abs(h)-upper(eta))
        e = ctx.exp(-2*interval(ctx,hm))
        d = min(Fraction(1),upper(4*e/(1+e)**2))
        M.append([d*rational(w) for w in row])
    return spectral_upper(M)
