"""QCert: certified robustness for hybrid quantum models on noisy hardware."""
__version__ = "1.0.0"


def certify_online(*args, **kwargs):
    """Compute a conditional, numerically checked online certificate.

    See qtcert.online.certify_online for the complete signature.
    """
    from .online import certify_online as implementation
    return implementation(*args, **kwargs)
