from fractions import Fraction
import numpy as np
import pytest
from types import SimpleNamespace as NS
from qtcert import certify_online
from qtcert.verification import interval_context, lower, upper, spectral_upper

def model(classes=2):
    return NS(q=2,alpha=1.0,
              front=NS(weight=np.array([[1.,0.],[0.,1.]]),bias=np.array([2.,2.])),
              head=NS(weight=np.array([[1.,1.],[-1.,-1.],[0.,-1.]])[:classes],bias=np.zeros(classes)))

def cert(m=None,z=(.5,.5),**kw):
    return certify_online(m or model(),[0.,0.],z,clean_shots=4096,**kw)

def test_exact_interval_endpoints():
    ctx=interval_context()
    x=ctx.mpf(1)/3
    assert lower(x) < Fraction(1,3) < upper(x)
    assert upper(x)-lower(x) < Fraction(1,2**110)
    assert spectral_upper([[3,4]]) >= 5

def test_local_refinement_and_margin():
    g=cert(method="global_vector")
    l=cert(method="local_vector")
    m=cert(method="local_margin")
    assert 0 < g.radius <= l.radius <= m.radius
    assert m.numerically_verified and m.label==0

def test_state_drift_and_future_count():
    g=cert(method="global_margin")
    assert cert(method="global_margin",state_assumption="separable").radius >= g.radius
    assert cert(method="global_margin",state_assumption="product").radius == cert(method="global_margin",state_assumption="separable").radius
    assert cert(method="global_margin",drift_allowance=.1).radius <= g.radius
    assert cert(method="global_margin",future_queries=100).radius <= g.radius

def test_abstention_ties_and_multiclass():
    assert cert(z=(0.,0.)).abstained
    assert cert(model(3),method="local_margin").radius > 0
    m=model()
    m.head.weight[:]=0
    c=cert(m,max_radius=.25)
    assert c.label==0 and c.radius==.25 and c.capped

def test_invalid_shots_and_parameters():
    with pytest.raises(ValueError):
        cert(z=(.123,.5))
    with pytest.raises(ValueError):
        cert(delta=0)
    with pytest.raises(ValueError):
        cert(state_assumption="unknown")
