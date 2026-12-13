"""FFT MSD kernel with next_fast_len padding and per-particle helper."""
import numpy as np
try:
    from scipy.fft import fft as _fft, ifft as _ifft, next_fast_len as _next_fast_len
except ImportError:
    _fft, _ifft = np.fft.fft, np.fft.ifft
    def _next_fast_len(n):
        return n


def msd_per_particle_fft(X):
    """Exact per-particle FFT MSD with shape (n_frames, nmols)."""
    n_frames, nmols, _ = X.shape
    n_fft = _next_fast_len(2 * n_frames)
    denom = np.arange(n_frames, 0, -1, dtype=np.float64).reshape(n_frames, 1)
    S2 = np.sum(
        (_ifft(np.abs(_fft(X, n=n_fft, axis=0)) ** 2, axis=0, n=n_fft).real)[:n_frames],
        axis=-1,
    ) / denom
    Q = np.sum(X ** 2, axis=-1)
    ling = np.zeros((1, nmols), dtype=Q.dtype)
    S1 = 2 * np.sum(Q, axis=0) - np.cumsum(
        np.vstack((ling, Q[:-1])) + np.flip(np.vstack((Q[1:], ling)), axis=0),
        axis=0,
    )
    S1 /= denom
    return S1 - 2 * S2


def msd_calc_fft(X):
    return np.mean(msd_per_particle_fft(X), axis=-1)


def msd_per_particle_fft_torch(X, device='cuda:0'):
    """Mathematically equivalent float64 PyTorch CUDA/CPU per-particle FFT MSD."""
    import torch
    n_frames, nmols, _ = X.shape
    n_fft = _next_fast_len(2 * n_frames)
    dev = torch.device(device)
    with torch.no_grad():
        x_t = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float64), dtype=torch.float64, device=dev)
        denom = torch.arange(n_frames, 0, -1, dtype=torch.float64, device=dev).unsqueeze(1)
        spec = torch.fft.fft(x_t, n=n_fft, dim=0)
        power = spec.real.square() + spec.imag.square()
        del spec
        s2 = torch.fft.ifft(power, n=n_fft, dim=0).real[:n_frames].sum(dim=-1) / denom
        del power
        q_norm = x_t.square().sum(dim=-1)
        del x_t
        zero = torch.zeros((1, nmols), dtype=torch.float64, device=dev)
        head = torch.cat((zero, q_norm[:-1]), dim=0)
        tail = torch.flip(torch.cat((q_norm[1:], zero), dim=0), dims=(0,))
        s1 = (2.0 * q_norm.sum(dim=0, keepdim=True) - torch.cumsum(head + tail, dim=0)) / denom
        return (s1 - 2.0 * s2).cpu().numpy()
