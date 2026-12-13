"""Time ACF adapted from acf.py (zero padding and N-lag correction)."""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


def dot_sums(x, lags):
    """Sum dot products over time origins and vectors, using the user's FFT identity."""
    n = len(x)
    if not x.size:
        return np.zeros(len(lags))
    flat = np.asarray(x, dtype=np.float64).reshape(n, -1)
    pad = next_fast_len(2*n-1, real=True)
    spectrum = rfft(flat, n=pad, axis=0)
    return irfft((np.abs(spectrum)**2).sum(axis=1), n=pad)[lags]


def ACF(vectors, lags):
    """<b(t)·b(t+lag)> / <|b|²> as in the original ACF."""
    if not vectors.size:
        return np.full(len(lags), np.nan)
    c = dot_sums(vectors, lags) / (len(vectors) - lags)
    return c / (vectors.reshape(len(vectors), -1)**2).sum(axis=1).mean()


def paired_squares(x, lags):
    flat = x.reshape(len(x), -1)
    prefix = np.r_[0., np.cumsum((flat**2).sum(axis=1))]
    return prefix[len(x)-lags] + prefix[-1] - prefix[lags]


def subchain_relaxation(vectors, lags):
    """Pair-normalized C_ee and RMS change in |Ree| on the same fixed lag grid."""
    if not vectors.size:
        return np.full((3, len(lags)), np.nan)
    r = np.linalg.norm(vectors, axis=-1)
    c = 2*dot_sums(vectors, lags) / paired_squares(vectors, lags)
    change = np.maximum(paired_squares(r, lags)-2*dot_sums(r, lags), 0)
    dlen = np.sqrt(change/((len(r)-lags)*r.shape[1]))
    c[lags == 0], dlen[lags == 0] = 1, 0
    return np.stack([c, dlen, dlen / np.sqrt(np.mean(r**2))])
