"""Online certificates for the single local-rotation, affine-tanh architecture.

This module is separate from the historical experiment implementation. Its
numerical checks are conditional on the physical and sampling assumptions.
"""
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from .verification import interval_context, interval, lower, upper, rational, spectral_upper, local_spectral_upper

METHODS = ("global_vector", "global_margin", "local_vector", "local_margin")


@dataclass(frozen=True)
class OnlineCertificate:
    label: int
    radius: float
    method: str
    failure_budget: float
    state_assumption: str
    clean_shots: int
    future_shots: int
    future_queries: int
    drift_allowance: float
    numerically_verified: bool
    capped: bool

    @property
    def abstained(self):
        return self.radius == 0.0


def _array(t):
    return np.asarray(t.detach().cpu().double().numpy() if hasattr(t, "detach") else t, dtype=float)


def _shot_vector(z, n):
    # Recover exact marginal sums from the correctly rounded empirical means.
    out = []
    for v in z:
        plus = round((float(v)+1)*n/2)
        f = Fraction(2*plus-n,n)
        if not 0 <= plus <= n or float(f) != float(v):
            raise ValueError("measured_features must be empirical Pauli means for clean_shots")
        out.append(f)
    return out


def certify_online(model, clean_input, measured_features, *, clean_shots,
                   future_shots=None, delta=0.05, state_assumption="general",
                   method="local_margin", max_radius=5.0, future_queries=1,
                   drift_allowance=0.0, iterations=40):
    """Return an outward-rounded numerical lower radius, capped at max_radius.

    Requires model.front to be the affine map before tanh, model.head to be
    linear, and model.q/model.alpha to describe one local Pauli encoding.
    For margin methods all Pauli outcomes must come from the same joint shots.
    General means arbitrary fixed pre-encoding state; product/separable assume
    the corresponding tighter state bound. No physical assumption is inferred.
    max_radius must be within the region on which the assumptions hold.
    The feature-space drift allowance is a justified upper bound, not an estimate.
    """
    future_shots = clean_shots if future_shots is None else future_shots
    for name, value in (("clean_shots",clean_shots),("future_shots",future_shots),
                        ("future_queries",future_queries),("iterations",iterations)):
        if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if method not in METHODS or state_assumption not in ("general","product","separable"):
        raise ValueError("unknown certificate method or state assumption")
    if not 0 < delta < 1 or not math.isfinite(max_radius) or max_radius <= 0:
        raise ValueError("invalid delta or radius cap")
    if not math.isfinite(drift_allowance) or drift_allowance < 0:
        raise ValueError("invalid drift allowance")
    Wf,bf,W,b = map(_array,(model.front.weight,model.front.bias,model.head.weight,model.head.bias))
    x,z = map(_array,(clean_input,measured_features))
    q = int(model.q)
    if q <= 0 or Wf.ndim != 2 or W.ndim != 2 or Wf.shape[0] != q or W.shape[1] != q or W.shape[0] < 2:
        raise ValueError("invalid model dimensions")
    if x.shape != (Wf.shape[1],) or z.shape != (q,) or bf.shape != (q,) or b.shape != (W.shape[0],):
        raise ValueError("invalid input or parameter shape")
    if any(not np.isfinite(a).all() for a in (Wf,bf,W,b,x,z)) or not math.isfinite(model.alpha):
        raise ValueError("non-finite inputs or parameters")
    Wf = [[rational(v) for v in row] for row in Wf]
    bf,x = ([rational(v) for v in a] for a in (bf,x))
    W = [[rational(v) for v in row] for row in W]
    b = [rational(v) for v in b]
    z = _shot_vector(z,clean_shots)
    logits = [sum(wi*zi for wi,zi in zip(row,z))+bi for row,bi in zip(W,b)]
    y = max(range(len(logits)),key=lambda i:(logits[i],-i))
    ctx = interval_context()
    # Interpret the user-specified decimal budget as a rational, e.g. 0.05 = 1/20.
    d = interval(ctx,Fraction(str(delta)))
    alpha = interval(ctx,abs(rational(model.alpha)))
    enc2 = alpha*(ctx.sqrt(q) if state_assumption=="general" else 1)
    C = len(W)
    margin_mode = method.endswith("margin")
    local = method.startswith("local")
    constraints = []
    for j in range(C):
        if j == y:
            continue
        w = [a-b for a,b in zip(W[y],W[j])]
        if not any(w):
            # Identical readout rows: the observed winner's fixed bias/tie rule wins everywhere.
            continue
        c = ctx.sqrt(interval(ctx,sum(v*v for v in w)))
        m = interval(ctx,logits[y]-logits[j])/c
        if margin_mode:
            a = interval(ctx,sum(abs(v) for v in w))/c
            sx = a*ctx.sqrt(2*ctx.log(4*math.comb(C,2)/d)/clean_shots)
            st = a*ctx.sqrt(2*ctx.log(4*(C-1)*future_queries/d)/future_shots)
            k = a*enc2
        else:
            sx = ctx.sqrt(2*q*ctx.log(4*q/d)/clean_shots)
            st = ctx.sqrt(2*q*ctx.log(4*q*future_queries/d)/future_shots)
            k = ctx.sqrt(q)*enc2
        constraints.append((lower(m-sx-st-interval(ctx,drift_allowance)),upper(k)))

    def result(r):
        return OnlineCertificate(y,float(r),method,float(delta),state_assumption,int(clean_shots),
                                 int(future_shots),int(future_queries),float(drift_allowance),
                                 True,float(r)==float(max_radius))
    if any(n <= 0 for n,k in constraints):
        return result(0.0)
    if not constraints:
        return result(max_radius)
    glob = spectral_upper(Wf)
    def passes(r):
        rr = rational(r)
        # Both bounds are valid; selecting their minimum preserves validity.
        L = min(glob,local_spectral_upper(ctx,Wf,bf,x,rr)) if local else glob
        return all(n > k*L*rr for n,k in constraints)
    if passes(max_radius):
        return result(max_radius)
    lo,hi = 0.0,float(max_radius)
    for _ in range(iterations):
        mid = (lo+hi)/2
        if passes(mid):
            lo = mid
        else:
            hi = mid
    # lo is an actual binary64 value checked with exact rational comparisons.
    return result(lo)
