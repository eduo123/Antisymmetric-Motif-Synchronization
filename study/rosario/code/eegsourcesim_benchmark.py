"""Connectivity benchmark using the published EEGSourceSim anatomy and MAR model."""

import argparse
import csv
import hashlib
import io
import json
import struct
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import fft, io as sio, signal
from scipy.optimize import linear_sum_assignment


FS = 300
N_EPOCHS = 15
BANDS = {'alpha': (6., 12., 8.), 'beta': (17., 24., 20.)}
SNRS = (-25, -20, -15, -10, -5, 0, 5, 10)
METRICS = ('M_deb', 'abs_imCOH', 'wPLI', 'dwPLI', 'abs_PSI')
TARGETS = ('V1d_L', 'V3d_L', 'TO1_L')
INVERSE = 'mneInv_bem_gcv_regu_TWindow_0_1334_wangROIsCorr.inv'
SOURCE_POW = (5., 25.)
SEED = 3115724


def embedded_objects(content):
    # Expose the unnamed matrix of the little-endian MATLAB v5 MCOS workspace.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Duplicate variable name')
        main = sio.loadmat(io.BytesIO(content), simplify_cells=True)
    workspace = bytearray(main['__function_workspace__'].tobytes())
    if workspace[:8] != b'\x00\x01IM\x00\x00\x00\x00' or workspace[48:56] != b'\x01'+bytes(7):
        raise ValueError('Unexpected MATLAB workspace layout')
    struct.pack_into('<HH4s', workspace, 48, 1, 3, b'obj\x00')
    mini_mat = content[:116] + bytes(8) + workspace[:4] + workspace[8:]
    mcos = sio.loadmat(io.BytesIO(mini_mat), simplify_cells=True)['obj']['MCOS']
    if mcos['s2'][0] != b'FileWrapper__':
        raise ValueError('Unexpected MCOS file wrapper')
    return main, mcos['arr'][0]


def load_mar(path):
    archive, props = embedded_objects(path.read_bytes())
    candidates = [v.transpose(1, 0, 2) for v in props if isinstance(v, np.ndarray) and
                  v.ndim == 3 and v.shape[:2] == (3, 3)]
    # Match the actual recurrence and innovation scale against the supplied trajectories.
    out = {}
    for name in ('TS_connect', 'TS_unconnect'):
        ref = archive[name]
        residuals = []
        for matrix in candidates:
            delay = matrix.shape[-1]
            past = np.lib.stride_tricks.sliding_window_view(ref, delay, axis=-1)[:, :-1, ::-1]
            eps = ref[:, delay:] - np.einsum('ijl,jtl->it', matrix, past)
            residuals.append(eps)
        chosen = np.argmin([np.mean(v**2) for v in residuals])
        matrix, eps = candidates[chosen], residuals[chosen]
        if np.any(np.triu(matrix.transpose(2, 0, 1), k=1)) or np.max(eps.std(axis=1)) > .04:
            raise ValueError('Supplied trajectory and recovered acyclic MAR do not agree')
        out[name] = (matrix, eps.std(axis=1))
    return out


def generate_sources(matrix, sigma, rng, window):
    # Exact triangular MAR recursion via filtering independent innovations in node order.
    count = window*N_EPOCHS + 1200
    series = np.empty((3, count))
    for node in range(3):
        drive = sigma[node] * rng.normal(size=count)
        for parent in range(node):
            drive += signal.lfilter(np.r_[0., matrix[node, parent]], [1.], series[parent])
        series[node] = signal.lfilter([1.], np.r_[1., -matrix[node, node]], drive)
    return series[:, 1200:].reshape(3, N_EPOCHS, window).transpose(1, 0, 2)


def load_anatomy(z, head):
    directory = f'Dataset/anatomy/{head}/Standard/meshes'
    forward = sio.loadmat(io.BytesIO(z.read(f'Dataset/FwdProject/{head}/_MNE_/{head}-fwd.mat')))['fwdMatrix']
    _, props = embedded_objects(z.read(f'{directory}/ROIsClass.mat'))
    entry = next(x for x in props if {'ROIList', 'subID'} <= set(getattr(x, '_fieldnames', ())))
    if entry.subID != head or forward.shape != (128, 20484):
        raise ValueError(f'Mismatched anatomy for {head}')
    wang = [r for r in entry.ROIList if r.Type.casefold() == 'wang']
    rois = {f'{r.Name}_{r.Hemi}': np.atleast_1d(r.meshIndices).astype(int)-1 for r in wang}
    if len(rois) != 50 or not all(v.min() >= 0 and v.max() < forward.shape[1] for v in rois.values() if len(v)):
        raise ValueError(f'Unexpected Wang atlas for {head}')
    rois = {key: vertices for key, vertices in rois.items() if len(vertices)}
    if not set(TARGETS) <= set(rois):
        raise ValueError(f'Unexpected Wang atlas for {head}')
    mesh = sio.loadmat(io.BytesIO(z.read(f'{directory}/defaultCortex.mat')), simplify_cells=True)['msh']
    xyz = mesh['initVertices'].T
    active = []
    for key in TARGETS:
        vertices = rois[key]
        coord = xyz[vertices]
        central = np.argsort(((coord-coord.mean(axis=0))**2).sum(axis=1), kind='stable')[:200]
        active.append(forward[:, vertices[central]].sum(axis=1))
    gain = np.stack(active, axis=1)
    covariance = forward @ forward.T / forward.shape[1]
    covariance /= np.trace(covariance)/len(covariance)
    # Choose distinct scalp electrodes from the forward maps alone, prior to EEG generation.
    column_energy = gain**2 / (gain**2).sum(axis=0, keepdims=True)
    specificity = column_energy / column_energy.sum(axis=1, keepdims=True)
    rows, cols = linear_sum_assignment(-(column_energy*specificity).T)
    assert np.array_equal(rows, np.arange(3))
    return gain, covariance, cols


def mean_power(x, band=SOURCE_POW):
    freq = fft.rfftfreq(x.shape[-1], 1/FS)
    return float(np.mean(abs(fft.rfft(x, axis=-1)[..., (freq >= band[0]) & (freq <= band[1])])**2))


def background_noise(chol, rng, window):
    dims = (N_EPOCHS, len(chol), window)
    f = np.maximum(fft.rfftfreq(window, 1/FS), .5)
    white = rng.normal(size=dims)
    pink = fft.irfft(fft.rfft(white, axis=-1)/np.sqrt(f), n=window, axis=-1)
    cortex = chol @ pink
    sensor = rng.normal(size=dims)
    return (np.sqrt(.9/mean_power(cortex))*cortex + np.sqrt(.1/mean_power(sensor))*sensor)


def phase_matched_null(x, rng):
    spectrum = fft.rfft(x, axis=-1)
    phase = rng.uniform(-np.pi, np.pi, size=spectrum.shape)
    phase[..., (0, -1)] = 0
    return fft.irfft(spectrum*np.exp(1j*phase), n=x.shape[-1], axis=-1)


def bit_planes(motifs):
    # Pad to uint64 boundaries for fast XOR and mismatch counts.
    width = (-motifs.shape[-1]) % 64
    data = np.pad(motifs, [(0, 0)]*(motifs.ndim-1) + [(0, width)])
    return [np.packbits((data >> k) & 1, axis=-1).view(np.uint64) for k in range(3)]


def ordinal_energy(epochs, pairs, lags):
    a, b, c = epochs[..., :-2], epochs[..., 1:-1], epochs[..., 2:]
    if np.any((a == b) | (a == c) | (b == c)):
        raise ValueError('Continuous simulation unexpectedly contains tied ordinal samples')
    motifs = (a < b).astype(np.uint8) + 2*(b < c) + 4*(a < c)
    left, right = pairs
    energies = []
    for lag in lags:
        old = bit_planes(motifs[..., :-lag])
        new = bit_planes(motifs[..., lag:])
        d1 = old[0][:, left] ^ new[0][:, right]
        d2 = old[0][:, right] ^ new[0][:, left]
        for k in (1, 2):
            d1 |= old[k][:, left] ^ new[k][:, right]
            d2 |= old[k][:, right] ^ new[k][:, left]
        gap = (np.bitwise_count(d2).sum(axis=-1, dtype=np.int64) -
               np.bitwise_count(d1).sum(axis=-1, dtype=np.int64)) / (motifs.shape[-1]-lag)
        energies.append((gap.sum(axis=0)**2-(gap**2).sum(axis=0))/(len(epochs)*(len(epochs)-1)))
    return np.mean(energies, axis=0)


def metric_scores(epochs, band):
    lo, hi, center = band
    window = epochs.shape[-1]
    pairs = np.triu_indices(epochs.shape[1], 1)
    lags = np.arange(max(1, int(np.ceil(.05*FS/center))), int(np.floor(.25*FS/center))+1)
    taps = signal.windows.dpss(window, 2, Kmax=3, sym=False)
    centered = epochs - epochs.mean(axis=-1, keepdims=True)
    filt = signal.sosfiltfilt(signal.butter(4, [lo, hi], fs=FS, btype='bandpass', output='sos'),
                              centered, axis=-1)
    f = fft.rfftfreq(window, 1/FS)
    spec = fft.rfft(filt[:, :, None, :]*taps[None, None], axis=-1)[..., (f >= lo) & (f <= hi)]
    csd = (spec[:, pairs[0]].conj()*spec[:, pairs[1]]).mean(axis=2)
    power = (abs(spec)**2).mean(axis=(0, 2))
    coh = csd.mean(axis=0)/np.sqrt(power[pairs[0]]*power[pairs[1]])
    im = csd.imag
    sums, absolutes, squares = im.sum(axis=0), abs(im).sum(axis=0), (im**2).sum(axis=0)
    wpli = abs(sums)/absolutes
    dw = (sums**2-squares)/(absolutes**2-squares)
    psi = abs((coh[:, :-1].conj()*coh[:, 1:]).sum(axis=1).imag)
    return np.stack([ordinal_energy(filt, pairs, lags), abs(coh.imag).mean(axis=1),
                     wpli.mean(axis=1), dw.mean(axis=1), psi])


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_head(z, head, models, reps, head_index, snrs):
    gain, cov, scalp = load_anatomy(z, head)
    noise_factor = np.linalg.cholesky(cov + 1e-8*np.eye(len(cov)))
    rows = []
    example = {}
    for duration in (4, 2):
        window = duration*FS
        for rep in range(reps):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, head_index, rep, duration]))
            sources = generate_sources(*models['TS_connect'], rng, window)
            null_sources = phase_matched_null(sources, rng)
            np.testing.assert_allclose(abs(fft.rfft(sources)), abs(fft.rfft(null_sources)), atol=1e-11)
            eeg_signal = gain @ sources
            eeg_null_signal = gain @ null_sources
            eeg_noise = background_noise(noise_factor, rng, window)
            signal_power = mean_power(eeg_signal)
            eeg_null_signal *= np.sqrt(signal_power/mean_power(eeg_null_signal))
            noise_power = mean_power(eeg_noise)
            for snr in snrs:
                scale = np.sqrt((10**(snr/10))*noise_power/signal_power)
                sensor = scale*eeg_signal[:, scalp]+eeg_noise[:, scalp]
                sensor_null = scale*eeg_null_signal[:, scalp]+eeg_noise[:, scalp]
                if head_index == 0 and rep == 0 and duration == 4 and snr == -10:
                    example = dict(source=sources[0], noise=eeg_noise[0, scalp], sensor=sensor[0],
                                   sensor_null=sensor_null[0], channels_1based=scalp+1)
                for band_name, band in BANDS.items():
                    scores = metric_scores(sensor, band)
                    null_scores = metric_scores(sensor_null, band)
                    for target, pairs in (('network', [0, 1, 2]), ('V1d-TO1', [1])):
                        for metric, a, b in zip(METRICS, scores[:, pairs].mean(axis=1),
                                                null_scores[:, pairs].mean(axis=1)):
                            rows.append(dict(head=head, rep=rep, epoch_seconds=duration, snr_db=snr,
                                             band=band_name, target=target, metric=metric,
                                             connected=float(a), null=float(b)))
    return rows, dict(scalp_indices_egi_1based=(scalp+1).tolist()), example


def test_ordinal_kernel():
    rng = np.random.default_rng(1201)
    x = rng.normal(size=(5, 3, 79))
    a, b, c = x[..., :-2], x[..., 1:-1], x[..., 2:]
    mot = (a < b).astype(np.uint8)+2*(b < c)+4*(a < c)
    one, two = np.triu_indices(3, 1)
    lags = [2, 4, 9]
    expected = []
    for lag in lags:
        g = (mot[:, one, :-lag] == mot[:, two, lag:]).mean(axis=-1) - (mot[:, two, :-lag] == mot[:, one, lag:]).mean(axis=-1)
        expected.append((g.sum(axis=0)**2-(g**2).sum(axis=0))/(len(x)*(len(x)-1)))
    np.testing.assert_allclose(ordinal_energy(x, (one, two), lags), np.mean(expected, axis=0), atol=1e-15)


def head_from_archive(item):
    dataset, head, models, reps, index, snrs = item
    with ZipFile(dataset) as z:
        return run_head(z, head, models, reps, index, snrs)


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(args):
    test_ordinal_kernel()
    models = load_mar(args.signals)
    args.out.mkdir(parents=True, exist_ok=True)
    all_sensor, info = [], {}
    with ZipFile(args.dataset) as z:
        heads = sorted({f.split('/')[2] for f in z.namelist() if f.startswith('Dataset/FwdProject/') and f.endswith(INVERSE)})
    if len(heads) != 10:
        raise ValueError(f'Expected the ten prepared inverses, got {len(heads)}')
    if args.limit_heads:
        heads = heads[:args.limit_heads]
    snrs = SNRS if not args.one_snr else (-10,)
    items = [(args.dataset, head, models, args.reps, j, snrs) for j, head in enumerate(heads)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for head, (sensor, meta, example) in zip(heads, pool.map(head_from_archive, items)):
            all_sensor.extend(sensor)
            info[head] = meta
            if example:
                np.savez_compressed(args.out/'example_epoch.npz', **example)
            print(f'{head}: {args.reps} realizations × {len(snrs)} SNRs', flush=True)
    write_csv(args.out/'sensor_scores.csv', all_sensor)
    design = {'heads': info, 'replicates_per_head': args.reps, 'seed': SEED, 'bands': BANDS,
              'snrs': snrs, 'n_epochs': N_EPOCHS, 'fs_hz': FS, 'epoch_seconds': [4, 2],
              'file_sha256': {p.name: sha256(p) for p in (args.dataset, args.signals)}, 'methods': METRICS}
    (args.out/'design.json').write_text(json.dumps(design, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('signals', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--reps', type=int, default=40)
    parser.add_argument('--limit-heads', type=int, default=0)
    parser.add_argument('--one-snr', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    run(parser.parse_args())
