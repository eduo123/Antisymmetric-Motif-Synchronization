# Antisymmetric Motif Synchronization (AMS)

Code and archived benchmark results for *Antisymmetric motif synchronization as an ordinal analog of imaginary connectivity in scalp EEG*.

AMS compares coincident ordinal motifs at each lag with the channel order reversed. The signed matrix represents a sine transform of the imaginary cross-spectrum of ordinal indicators. The population statistic vanishes under joint time reversibility. A cross-epoch quadratic estimator summarizes lagged asymmetry for detection, with epoch covariance potentially contributing residual bias.

## Use

The analyses were verified in Python 3.12. The environment is pinned in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

```python
import numpy as np
from src.ams import compute_ams_band, compute_ams_profile

# Example input of shape (epochs, channels, samples).
# Apply any band-specific filter before computing AMS.
epochs = np.random.default_rng(7).normal(size=(15, 4, 1000))
quadratic, signed, lags = compute_ams_band(epochs, fs=250, f0=10)
quadratic_by_lag, signed_by_lag, lags = compute_ams_profile(epochs, fs=250, f0=10)
```

By default, the lag grid contains the positive sample lags within 0.05–0.25 cycles. For example, at 250 Hz and 10 Hz the grid is 2–6 samples. To reproduce the original oscillator analysis, supply `lags=np.arange(1, 7)` explicitly. The spectra and realized lag grids of the other studies are documented in each study folder. For pairs with any tied or nonfinite motifs, both channel orders use the same valid times. A pair without support is missing. An undefined value is returned as NaN. Negative values of the quadratic estimator are retained.

## Reproducing the manuscript

| Folder | Contents |
| --- | --- |
| `study/oscillators` | Stuart–Landau models, numerical-integration audit, waveform controls, and intermediate results |
| `study/alamia_validation` | Public EEG reanalysis pipeline, subject-level derived summaries, and hashes of public EEG inputs |
| `study/alamia_lags` | Lag and motif-embedding sensitivity analysis and cross-cohort parameter transfer |
| `study/eegsourcesim` | Anatomical benchmark scripts, input hashes, and scores from ten head models |
| `study/paired_epochs` | Matching durations and epoch lengths on the same simulated samples |
| `study/rosario` | Direct AMS comparison with Motif Synchronization, all scores, and the follow-up under strong instantaneous mixing |
| `results/figures` | Figures 1, 2, and S1–S3 at 17 cm width, with vector PDFs |
| `tests/` | Checks for common support, lag conventions, missing values, and numerical equivalence with benchmark code |

The historical analysis files keep their original internal variable names and lag conventions so that previously archived figures and statistics remain reproducible. The revised source module uses the convention in the current manuscript. The raw EEG and anatomical models are available from their original repositories and are fetched separately.

- [Alamia and VanRullen, open EEG and original analysis](https://osf.io/nc4rg/).
- [EEGSourceSim anatomical models](https://doi.org/10.17605/OSF.IO/FMUAE) and [versioned network inputs](https://github.com/svndl/EEGSourceSim/tree/cb9ed339340fd431fc54474ee76dec5b12db6261).

The figures and empirical summary checks run from archived analysis outputs without raw EEG or forward models. Run the commands below from the repository root. For end-to-end runs, use the README in the relevant study folder and run its commands from that folder. Each external-input README identifies the download and the SHA-256 checksum for the files used in the paper.

```bash
python study/auditar_secao_empirica_figura2.py study/alamia_validation.zip study/alamia_lags.zip results/empirical-audit
python study/figures_for_chaos.py
python study/rosario/code/strong_mixing.py study/rosario/results/hopf_scores.npz results/strong-mixing
```

In the strong-mixture follow-up, applying the threshold from the original weaker mixture preserved very low rejection under the stronger null and also reduced AMS power. At gain 0.8 the transferred threshold detected 0 of 800 coupled records. Calibrating under the stronger mixture gave 33.13% power for AMS and 6.88% for the original Motif Synchronization strength, with independent test-null rejection rates of 4.08% and 5.00%. The figures and comparisons concern the specified simulations and sensor-space analyses.

The MIT file applies to original repository code. Upstream recordings, anatomical models and source data remain governed by their original terms.
