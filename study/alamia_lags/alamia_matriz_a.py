"""Reanalysis of the public Alamia & VanRullen (2019) EEG at sensor level."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import fft, io, signal, stats


FS = 160
N = 4 * FS
CHANNELS = ('Oz', 'POz', 'Pz', 'CPz', 'Cz', 'FCz', 'Fz')
MAIN = (0, 2, 4, 6)
PAIRS = np.array(list(combinations(range(len(CHANNELS)), 2)))
LEFT, RIGHT = PAIRS.T
CHAIN = np.where(np.isin(LEFT, MAIN) & (RIGHT == LEFT + 2))[0]
LAGS = np.arange(int(np.ceil(0.005 * FS)), int(np.floor(0.025 * FS)) + 1)
ALPHA = (8, 13)
FREQUENCIES = fft.rfftfreq(N, 1 / FS)
BAND = (FREQUENCIES >= ALPHA[0]) & (FREQUENCIES <= ALPHA[1])
SPATIAL = fft.fftfreq(len(CHANNELS))
TAPERS = signal.windows.dpss(N, 3, Kmax=5, sym=False)
FILTER = signal.butter(4, ALPHA, fs=FS, btype='bandpass', output='sos')


def field(item, name):
    return getattr(item, next(key for key in item._fieldnames if key.casefold() == name))


def read_struct(path, required_field):
    entries = io.loadmat(path, squeeze_me=True, struct_as_record=False)
    candidates = []
    for name, value in entries.items():
        array = np.atleast_1d(value).ravel()
        if not name.startswith('__') and array.size:
            fields = [key.casefold() for key in getattr(array[0], '_fieldnames', ())]
            if required_field in fields:
                candidates.append(array)
    if len(candidates) != 1:
        raise ValueError(f'{path}: expected exactly one MATLAB struct with {required_field!r}')
    return candidates[0]


def get_epochs(subject, cohort, picks):
    values = np.asarray(field(subject, 'data'))[picks]
    if cohort == 'closed':
        block_length = 67328
        if values.ndim != 2 or values.shape[-1] % block_length:
            raise ValueError(f'Invalid closed-eyes structure: {values.shape}')
        blocks = values.reshape(len(picks), -1, block_length).transpose(1, 0, 2)
        blocks = signal.resample_poly(blocks, 5, 32, axis=-1, padtype='line')
        filtered = signal.sosfiltfilt(FILTER, blocks, axis=-1)
        # Leave one second at each block edge and never cross a recorded boundary.
        starts = np.arange(FS, blocks.shape[-1] - FS - N + 1, N)
        return tuple(np.moveaxis(a[..., starts[:, None] + np.arange(N)], 1, 2)
                     .reshape(-1, len(picks), N) for a in (blocks, filtered))

    time = np.asarray(field(subject, 'times'), dtype=float).ravel()
    delta = np.median(np.diff(time))
    if delta >= 1:
        time = time / 1000
    if values.ndim != 3 or len(time) != values.shape[1]:
        raise ValueError(f'Invalid visual EEG structure: {values.shape}')
    if not np.isclose(np.median(np.diff(time)), 1 / FS, rtol=0.001):
        raise ValueError('Unexpected visual EEG sampling rate')
    # The first four seconds after 1 s of stimulus presentation, one window per trial.
    start = np.searchsorted(time, 1.0 - 1e-8)
    if start + N > len(time) or time[start + N - 1] > 6.25:
        raise ValueError('The visual time vector does not cover the fixed stimulus interval')
    trials = values.transpose(2, 0, 1).astype(float)
    filtered = signal.sosfiltfilt(FILTER, trials, axis=-1)
    return trials[..., start:start+N], filtered[..., start:start+N]


def ordinal_asymmetry(epochs, lags=LAGS, tau=1, left=LEFT, right=RIGHT):
    first = epochs[..., :-2*tau]
    second = epochs[..., tau:-tau]
    third = epochs[..., 2*tau:]
    valid = (first != second) & (first != third) & (second != third)
    motifs = (first < second).astype(np.uint8) + 2 * (first < third) + 4 * (second < third)
    a, b = motifs[:, left], motifs[:, right]
    va, vb = valid[:, left], valid[:, right]
    estimates = []
    for lag in lags:
        # A common support gives the two directions identical denominators.
        support = va[..., :-lag] & vb[..., lag:] & vb[..., :-lag] & va[..., lag:]
        forward = (a[..., :-lag] == b[..., lag:]) & support
        backward = (b[..., :-lag] == a[..., lag:]) & support
        estimates.append(divide(forward.sum(axis=-1) - backward.sum(axis=-1), support.sum(axis=-1)))
    return np.stack(estimates, axis=-1)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator > 0)


def debiased(values):
    total = values.sum(axis=0)
    k = len(values)
    return (total**2 - (values**2).sum(axis=0)) / (k * (k-1))


def mean_imag_coherency(csd, auto_left, auto_right):
    # A delayed right channel yields a negative imaginary part for conj(left) * right.
    return divide(-csd.imag, np.sqrt(auto_left * auto_right)).mean(axis=-1)


def spectral_metrics(epochs):
    epochs = epochs - epochs.mean(axis=-1, keepdims=True)
    spectra = fft.rfft(epochs[:, :, None, :] * TAPERS[None, None, :, :], axis=-1)[..., BAND]
    powers = (abs(spectra)**2).mean(axis=2)
    csd = (spectra[:, LEFT].conj() * spectra[:, RIGHT]).mean(axis=2)
    auto_left, auto_right = powers[:, LEFT], powers[:, RIGHT]
    signed = mean_imag_coherency(csd, auto_left, auto_right)
    mean_csd = csd.mean(axis=0)
    aggregate_signed = mean_imag_coherency(mean_csd, auto_left.mean(axis=0), auto_right.mean(axis=0))
    imag = csd.imag
    squares = (imag**2).sum(axis=0)
    wpli2 = divide(imag.sum(axis=0)**2 - squares, abs(imag).sum(axis=0)**2 - squares)
    absolute = divide(abs(mean_csd.imag), np.sqrt(auto_left.mean(axis=0) * auto_right.mean(axis=0)))
    return signed, aggregate_signed, absolute.mean(axis=-1), wpli2.mean(axis=-1)


def temporal_fft(epochs):
    tapered = (epochs - epochs.mean(axis=-1, keepdims=True)) * signal.windows.hann(N, sym=False)
    return fft.rfft(tapered, axis=-1)[..., BAND]


def spatial_fft(temporal):
    spatial = abs(fft.fft(temporal, axis=1))
    forward = spatial[:, SPATIAL < 0].max(axis=(1, 2))
    backward = spatial[:, SPATIAL > 0].max(axis=(1, 2))
    return np.log(np.maximum(forward, 1e-30)) - np.log(np.maximum(backward, 1e-30))


def controls(raw, alpha, a, count, rng):
    # Use at most 24 selected epochs, with the same support for observations and each null.
    take = np.sort(rng.choice(len(alpha), size=min(24, len(alpha)), replace=False))
    original_spec = fft.rfft(alpha[take], axis=-1)
    spatial_spec = temporal_fft(raw[take])
    observed_a = float(debiased(a[take])[CHAIN].mean())
    observed_fft = float(np.mean(np.abs(spatial_fft(spatial_spec))))
    null_a, null_fft = np.empty(count), np.empty(count)
    for repeat in range(count):
        phases = rng.uniform(-np.pi, np.pi, (len(take), 1, N // 2 + 1))
        phases[..., [0, -1]] = 0
        shifted = fft.irfft(original_spec * np.exp(1j * phases), n=N, axis=-1)
        a_shifted = ordinal_asymmetry(shifted)
        null_a[repeat] = debiased(a_shifted)[CHAIN].mean()
        shuffled = spatial_spec[:, rng.permutation(len(CHANNELS)), :]
        null_fft[repeat] = np.mean(np.abs(spatial_fft(shuffled)))
    return observed_a, null_a.tolist(), observed_fft, null_fft.tolist()


def rho(x, y):
    if np.ptp(x) > 0 and np.ptp(y) > 0:
        return float(stats.spearmanr(x, y).statistic)
    return None


def analyze_subject(raw, alpha, count, rng):
    finite = np.isfinite(raw).all(axis=(1, 2)) & np.isfinite(alpha).all(axis=(1, 2))
    variable = (np.ptp(raw, axis=-1) > 0).all(axis=1)
    raw, alpha = raw[finite & variable], alpha[finite & variable]
    a = ordinal_asymmetry(alpha)
    valid = np.isfinite(a).all(axis=(1, 2))
    raw, alpha, a = raw[valid], alpha[valid], a[valid]
    if len(a) < 4:
        return {'epochs': len(a), 'excluded': True}
    im, im_subject, im_abs, dwpli = spectral_metrics(raw)
    direction = spatial_fft(temporal_fft(raw))
    a_ep = a[:, CHAIN].mean(axis=(1, 2))
    im_ep = im[:, CHAIN].mean(axis=1)
    a_pair = a.mean(axis=(0, 2))
    m_pair = debiased(a).mean(axis=-1)
    flow = np.zeros(len(CHANNELS))
    main_pairs = np.isin(LEFT, MAIN) & np.isin(RIGHT, MAIN)
    np.add.at(flow, LEFT[main_pairs], a_pair[main_pairs])
    np.add.at(flow, RIGHT[main_pairs], -a_pair[main_pairs])
    obs_a, null_a, obs_fft, null_fft = controls(raw, alpha, a, count, rng)
    return {'epochs': len(a), 'a_direction': float(a_ep.mean()),
            'imcoh_direction': float(im_ep.mean()), 'fft_direction': float(direction.mean()),
            'm_deb': float(m_pair[CHAIN].mean()), 'abs_imcoh': float(im_abs[CHAIN].mean()),
            'dwpli2': float(dwpli[CHAIN].mean()), 'a_fft_rho': rho(a_ep, direction),
            'imcoh_fft_rho': rho(im_ep, direction), 'a_imcoh_rho': rho(a_ep, im_ep),
            'a_fft_sign_agree': float((np.sign(a_ep) == np.sign(direction)).mean()),
            'imcoh_fft_sign_agree': float((np.sign(im_ep) == np.sign(direction)).mean()),
            'fft_majority': float(max((direction > 0).mean(), (direction < 0).mean())),
            'pair_a': a_pair.tolist(), 'pair_a_lags': a.mean(axis=0).tolist(),
            'pair_m_deb': m_pair.tolist(), 'pair_imcoh_signed': im_subject.tolist(),
            'pair_dwpli2': dwpli.tolist(), 'flow': dict(zip((CHANNELS[i] for i in MAIN), flow[list(MAIN)])),
            'phase_observed': obs_a, 'phase_null': null_a,
            'spatial_observed': obs_fft, 'spatial_null': null_fft}


def test_signs():
    t = np.arange(N) / FS
    offsets = np.arange(len(CHANNELS)) * 0.0125
    wave = np.cos(2*np.pi*10*(t - offsets[:, None]))
    samples = np.stack([wave, wave[:, ::-1]])
    a = ordinal_asymmetry(samples)
    im, *_ = spectral_metrics(samples)
    direction = spatial_fft(temporal_fft(samples))
    assert np.allclose(a[0], -a[1])
    for direction_scores in (a[:, CHAIN].mean(axis=(1, 2)), im[:, CHAIN].mean(axis=1), direction):
        assert direction_scores[0] > 0 > direction_scores[1], direction_scores


def run(args):
    test_signs()
    locs = read_struct(args.data / 'chanLocs.mat', 'labels')
    labels = [str(field(item, 'labels')).strip().casefold() for item in locs[:64]]
    picks = np.array([labels.index(channel.casefold()) for channel in CHANNELS])
    args.output.mkdir(parents=True, exist_ok=True)
    filename = {'closed': 'closedEyesData.mat', 'input': 'inputData.mat'}[args.cohort]
    group = read_struct(args.data / filename, 'data')
    k = min(args.limit, len(group)) if args.limit else len(group)
    for participant, subject in enumerate(group[:k], start=1):
        path = args.output / f'{args.cohort}_{participant:02d}.json'
        if path.exists() and json.loads(path.read_text()).get('surrogates') == args.surrogates:
            continue
        raw, alpha = get_epochs(subject, args.cohort, picks)
        seed = np.random.SeedSequence([12983, int(args.cohort == 'input'), participant])
        result = analyze_subject(raw, alpha, args.surrogates, np.random.default_rng(seed))
        result.update(cohort=args.cohort, participant=participant, surrogates=args.surrogates,
                      lags_samples=LAGS.tolist(), pair_labels=[[CHANNELS[i], CHANNELS[j]] for i,j in PAIRS])
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temp.replace(path)
        print(f'{args.cohort} {participant:02d}/{k}: {result["epochs"]} epochs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', choices=('closed', 'input'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--surrogates', type=int, default=99, choices=range(1, 10000), metavar='N')
    parser.add_argument('--limit', type=int, default=0, help='Process only the first N participants for a pilot')
    run(parser.parse_args())
