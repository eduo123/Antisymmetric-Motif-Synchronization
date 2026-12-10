"""Lag, embedding and band sensitivity of ordinal direction in Alamia EEG."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from alamia_matriz_a import (
    CHANNELS, CHAIN, FS, LAGS, LEFT, RIGHT, get_epochs, ordinal_asymmetry,
    read_struct, field, spectral_metrics, spatial_fft, temporal_fft, test_signs,
)


TAUS = np.array([1, 2, 3, 4, 6, 8])
EXTERNAL = np.arange(1, 17)
BANDS = ('alpha', 'broadband')
# The last column is the pre-existing external-lag average, at each tau.
GRID = [(tau, lag) for tau in TAUS for lag in [0, *EXTERNAL]]
FIXED = 0
SELECT = np.array([i for i, (_, lag) in enumerate(GRID) if lag <= 8])


def correlation_and_accuracy(direction, reference):
    values = rankdata(direction, axis=0)
    target = rankdata(reference)
    values = values - values.mean(axis=0)
    target = target - target.mean()
    denom = np.linalg.norm(values, axis=0) * np.linalg.norm(target)
    # Define constant predictors as having no rank association.
    rho = np.divide(target @ values, denom, out=np.zeros(values.shape[1]), where=denom > 0)
    signs = np.sign(direction)
    correct = signs == np.sign(reference[:, None])
    accuracy = correct.mean(axis=0)
    leg = [correct[reference * sign > 0].mean(axis=0) for sign in (-1, 1) if np.any(reference * sign > 0)]
    balanced_accuracy = np.mean(leg, axis=0) if len(leg) == 2 else np.full(values.shape[1], np.nan)
    return np.stack([rho, accuracy, balanced_accuracy])


def direction_grid(epochs):
    columns = []
    for tau in TAUS:
        by_lag = ordinal_asymmetry(epochs, EXTERNAL, tau, LEFT[CHAIN], RIGHT[CHAIN]).mean(axis=1)
        columns.append(np.column_stack([by_lag[:, LAGS - 1].mean(axis=1), by_lag]))
    return np.concatenate(columns, axis=1)


def analyze(raw, alpha):
    keep = np.isfinite(raw).all(axis=(1, 2)) & np.isfinite(alpha).all(axis=(1, 2))
    keep &= (np.ptp(raw, axis=-1) > 0).all(axis=1)
    raw, alpha = raw[keep], alpha[keep]
    a_old = ordinal_asymmetry(alpha)
    keep = np.isfinite(a_old).all(axis=(1, 2))
    raw, alpha, a_old = raw[keep], alpha[keep], a_old[keep]
    im = spectral_metrics(raw)[0][:, CHAIN].mean(axis=1)
    reference = spatial_fft(temporal_fft(raw))
    grids = [direction_grid(epochs) for epochs in (alpha, raw)]
    np.testing.assert_allclose(grids[0][:, FIXED], a_old[:, CHAIN].mean(axis=(1, 2)), atol=1e-14)
    if not all(np.isfinite(grid).all() for grid in grids):
        raise ValueError('Ordinal grid contains an epoch without common support')
    metrics = np.stack([correlation_and_accuracy(grid, reference) for grid in grids])
    im_metrics = correlation_and_accuracy(im[:, None], reference)[:, 0]
    return len(reference), metrics, im_metrics


def run(args):
    test_signs()
    locs = read_struct(args.data / 'chanLocs.mat', 'labels')
    labels = [str(field(item, 'labels')).strip().casefold() for item in locs[:64]]
    indices = np.array([labels.index(channel.casefold()) for channel in CHANNELS])
    name = {'closed': 'closedEyesData.mat', 'input': 'inputData.mat'}[args.cohort]
    subjects = read_struct(args.data / name, 'data')
    if args.limit:
        subjects = subjects[:args.limit]
    metrics, im, counts, participants = [], [], [], []
    for participant, subject in enumerate(subjects, 1):
        raw, alpha = get_epochs(subject, args.cohort, indices)
        count, estimates, im_metrics = analyze(raw, alpha)
        metrics.append(estimates)
        im.append(im_metrics)
        counts.append(count)
        participants.append(participant)
        print(f'{args.cohort} {participant:02d}/{len(subjects)}: {count} epochs', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f'{args.cohort}_sensitivity.npz',
                        metrics=np.stack(metrics), imcoh=np.stack(im), participants=participants,
                        counts=counts, grid=GRID, selected_grid=SELECT, bands=BANDS, fs=FS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', choices=('closed', 'input'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    run(parser.parse_args())
