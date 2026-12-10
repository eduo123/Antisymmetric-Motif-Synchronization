"""Signed and cross-epoch quadratic Antisymmetric Motif Synchronization."""
from __future__ import annotations

from operator import index

import numpy as np


def encode_ordinal_d3(epochs: np.ndarray, tau: int = 1) -> np.ndarray:
    """Return order-three ordinal codes, with -1 for ties and nonfinite samples.

    Input has shape (epochs, channels, samples) or (channels, samples).
    A 2D input gains an epoch axis. Tau is the internal embedding delay in samples.
    """
    values = np.asarray(epochs)
    if np.iscomplexobj(values):
        raise ValueError("Ordinal motifs require real-valued samples.")
    if values.ndim == 2:
        values = values[None]
    if values.ndim != 3 or any(size == 0 for size in values.shape):
        raise ValueError("Expected a nonempty (epochs, channels, samples) array.")
    tau = index(tau)
    if tau < 1 or values.shape[-1] <= 2 * tau:
        raise ValueError("Tau must be positive and allow at least one complete motif.")

    left = values[..., :-2 * tau]
    middle = values[..., tau:-tau]
    right = values[..., 2 * tau:]
    finite = np.isfinite(left) & np.isfinite(middle) & np.isfinite(right)
    untied = (left != middle) & (left != right) & (middle != right)
    codes = ((left < middle).astype(np.int8) << 2)
    codes |= (middle < right).astype(np.int8) << 1
    codes |= (left < right).astype(np.int8)
    codes[~(finite & untied)] = -1
    return codes


def band_lag_grid(fs: float, f0: float, min_cycles: float = .05,
                  max_cycles: float = .25) -> np.ndarray:
    """Return all positive integer lags within the requested cycle interval."""
    if not np.isfinite([fs, f0, min_cycles, max_cycles]).all():
        raise ValueError("Sampling frequency, center frequency and cycle bounds must be finite.")
    if fs <= 0 or not 0 < f0 <= fs / 2 or not 0 <= min_cycles <= max_cycles:
        raise ValueError("Require fs > 0, 0 < f0 <= Nyquist and 0 <= min_cycles <= max_cycles.")
    lower = max(1, int(np.ceil(min_cycles * fs / f0)))
    upper = int(np.floor(max_cycles * fs / f0))
    if upper < lower:
        raise ValueError("The interval contains no positive sample lag at this sampling frequency.")
    return np.arange(lower, upper + 1)


def compute_ams_matrix_epoch(motifs_epoch: np.ndarray, lag: int) -> np.ndarray:
    """Compute A(lag) for one epoch, with common support in both channel orders.

    A positive entry means more forward than reverse motif coincidences.
    The diagonal is zero. An off-diagonal pair without common support is NaN.
    Lag zero is identically zero by antisymmetry.
    """
    motifs = np.asarray(motifs_epoch)
    lag = index(lag)
    if motifs.ndim != 2 or any(size == 0 for size in motifs.shape):
        raise ValueError("Expected nonempty motif codes with shape (channels, motif times).")
    if lag < 0 or lag >= motifs.shape[-1]:
        raise ValueError("Lag must be nonnegative and shorter than the motif series.")
    n_channels = motifs.shape[0]
    result = np.zeros((n_channels, n_channels))
    if lag == 0:
        return result

    early, late = motifs[:, :-lag], motifs[:, lag:]
    usable = np.isfinite(early) & np.isfinite(late) & (early >= 0) & (late >= 0)
    for i in range(n_channels - 1):
        others = slice(i + 1, None)
        support = usable[i] & usable[others]
        forward = (early[i] == late[others]) & support
        reverse = (early[others] == late[i]) & support
        count = np.count_nonzero(support, axis=-1)
        difference = np.count_nonzero(forward, axis=-1) - np.count_nonzero(reverse, axis=-1)
        score = np.divide(difference, count, out=np.full(count.size, np.nan), where=count > 0)
        result[i, others] = score
        result[others, i] = -score
    return result


def compute_ams_profile(
    epochs: np.ndarray, fs: float, f0: float, tau: int = 1, lags: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return quadratic and signed estimates per lag, then the realized lag grid.

    Each profile has shape (lags, channels, channels). Supply at least two
    epochs. Undefined off-diagonal pairs propagate as NaN across the affected
    lags. Data should already be processed for the analysis of interest.
    """
    motifs = encode_ordinal_d3(epochs, tau)
    k_epochs = len(motifs)
    if k_epochs < 2:
        raise ValueError("At least two epochs are required for the cross-epoch estimate.")

    grid = band_lag_grid(fs, f0) if lags is None else np.asarray(lags)
    if grid.ndim != 1 or not grid.size or not np.issubdtype(grid.dtype, np.integer):
        raise ValueError("Lags must be a nonempty one-dimensional array of integers.")
    if np.any(grid <= 0) or np.any(grid >= motifs.shape[-1]) or len(np.unique(grid)) != len(grid):
        raise ValueError("Lags must be unique, positive and shorter than the motif series.")

    quadratic = []
    signed = []
    for lag in grid:
        per_epoch = np.stack([compute_ams_matrix_epoch(epoch, lag) for epoch in motifs])
        total = per_epoch.sum(axis=0)
        quadratic.append((total ** 2 - np.square(per_epoch).sum(axis=0)) / (k_epochs * (k_epochs - 1)))
        signed.append(total / k_epochs)
    return np.stack(quadratic), np.stack(signed), grid


def compute_ams_band(
    epochs: np.ndarray, fs: float, f0: float, tau: int = 1, lags: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return lag-mean quadratic and signed matrices, then the realized lag grid.

    Negative quadratic estimates are retained. Undefined pairs remain NaN.
    """
    quadratic, signed, grid = compute_ams_profile(epochs, fs, f0, tau, lags)
    return quadratic.mean(axis=0), signed.mean(axis=0), grid
