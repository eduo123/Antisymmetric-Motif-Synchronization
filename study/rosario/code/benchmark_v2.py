import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, windows
from sklearn.metrics import roc_auc_score

# ==============================================================================
# BENCHMARK SINTETICO V2 - MATRIZ A COMO ANALOGO ORDINAL DA PARTE IMAGINARIA
# ==============================================================================

def encode_ordinal_d3_batch(epochs, tau=1):
    """
    Codifica padroes ordinais (d=3, atraso interno tau) em lote.
    epochs: shape (K, n_ch, n_t)
    Retorna: shape (K, n_ch, n_t - 2*tau)
    """
    x0 = epochs[:, :, :-2 * tau]
    x1 = epochs[:, :, tau:-tau]
    x2 = epochs[:, :, 2 * tau:]
    c0 = (x0 < x1).astype(np.int8)
    c1 = (x1 < x2).astype(np.int8)
    c2 = (x0 < x2).astype(np.int8)
    return (c0 << 2) | (c1 << 1) | c2


def pair_ordinal_metrics(epochs, fs, f0, tau=1, lags=None):
    """
    Calcula M_deb, A_bar e A_curve(lag) para um par de canais (n_ch=2).
    Convencao de sinal: A_01(l) > 0 quando canal 0 precede canal 1.
    """
    K = epochs.shape[0]
    if lags is None:
        T0 = 1.0 / f0
        l_min = max(1, int(np.round(0.05 * T0 * fs)))
        l_max = max(l_min + 1, int(np.round(0.25 * T0 * fs)))
        lags = np.arange(l_min, l_max + 1)

    m = encode_ordinal_d3_batch(epochs, tau=tau)
    M_lags = np.zeros(len(lags))
    A_lags = np.zeros(len(lags))

    for idx, lag in enumerate(lags):
        p01 = np.mean(m[:, 0, :-lag] == m[:, 1, lag:], axis=1)
        p10 = np.mean(m[:, 1, :-lag] == m[:, 0, lag:], axis=1)
        a_k = p01 - p10
        sum_a = np.sum(a_k)
        sum_a2 = np.sum(a_k ** 2)
        M_lags[idx] = (sum_a ** 2 - sum_a2) / (K * (K - 1))
        A_lags[idx] = sum_a / K

    return float(np.mean(M_lags)), float(np.mean(A_lags)), A_lags, lags


def pair_spectral_metrics(epochs, fs, fmin, fmax):
    """
    Calcula imCOH assinada (0->1 positivo), |imCOH|, debiased wPLI e PSI (0->1 positivo).
    """
    _, _, n_t = epochs.shape
    win = windows.hann(n_t)[None, None, :]
    X = np.fft.rfft(epochs * win, axis=-1)
    freqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
    mask = (freqs >= fmin) & (freqs <= fmax)
    X_b = X[:, :, mask]

    # S_01(k, f) = X_0 * conj(X_1) -> Im(S_01) > 0 quando 0 precede 1
    S01 = X_b[:, 0, :] * np.conj(X_b[:, 1, :])
    S00 = np.abs(X_b[:, 0, :]) ** 2
    S11 = np.abs(X_b[:, 1, :]) ** 2

    S01_m = np.mean(S01, axis=0)
    S00_m = np.mean(S00, axis=0)
    S11_m = np.mean(S11, axis=0)

    denom = np.sqrt(S00_m * S11_m)
    coh = np.divide(S01_m, denom, out=np.zeros_like(S01_m), where=denom > 1e-15)
    imcoh_signed = float(np.mean(np.imag(coh)))
    abs_imcoh = float(np.mean(np.abs(np.imag(coh))))

    # Debiased wPLI (Vinck et al., 2011)
    imS = np.imag(S01)
    sum_im = np.sum(imS, axis=0)
    sum_abs = np.sum(np.abs(imS), axis=0)
    sum_im2 = np.sum(imS ** 2, axis=0)
    num = sum_im ** 2 - sum_im2
    den = sum_abs ** 2 - sum_im2
    dwpli_f = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-15)
    dwpli = float(np.mean(dwpli_f))

    # Phase Slope Index (Nolte et al., 2008)
    if len(coh) >= 2:
        psi = float(np.imag(np.sum(np.conj(coh[:-1]) * coh[1:])))
    else:
        psi = 0.0

    return imcoh_signed, abs_imcoh, dwpli, psi


def bandpass_filter(data, fs, fmin, fmax, order=4):
    b, a = butter(order, [fmin / (0.5 * fs), fmax / (0.5 * fs)], btype="band")
    return filtfilt(b, a, data, axis=-1)


def segment_epochs(data, epoch_len, guard=0, max_K=None):
    _, n_t = data.shape
    step = epoch_len + guard
    K = (n_t - epoch_len) // step + 1
    if max_K is not None:
        K = min(K, max_K)
    return np.stack([data[:, k * step : k * step + epoch_len] for k in range(K)], axis=0)


def common_phase_surrogate(data, rng):
    _, n_t = data.shape
    X = np.fft.rfft(data, axis=-1)
    rp = rng.uniform(0, 2 * np.pi, size=X.shape[-1])
    rp[0] = 0.0
    if n_t % 2 == 0:
        rp[-1] = 0.0
    return np.fft.irfft(X * np.exp(1j * rp)[None, :], n=n_t, axis=-1)


def simulate_hopf_pair(n_samples, fs, f0=10.0, a=-2.5, g=1.0, delay_ms=15.0, sigma=1.0, rng=None):
    """
    Dois osciladores de Hopf estocasticos em banda alfa (a=-2.5 -> tempo de
    correlacao ~0.4 s, compativel com epocas independentes de 4 s).
    """
    dt = 1.0 / fs
    w = 2 * np.pi * f0
    d_s = int(np.round(delay_ms * 1e-3 * fs))
    burn = int(2 * fs)
    total = n_samples + burn
    z1 = np.zeros(total, dtype=np.complex128)
    z2 = np.zeros(total, dtype=np.complex128)
    sdt = np.sqrt(dt)
    n1 = sigma * (rng.standard_normal(total) + 1j * rng.standard_normal(total)) * sdt
    n2 = sigma * (rng.standard_normal(total) + 1j * rng.standard_normal(total)) * sdt
    c_lin = a + 1j * w
    for t in range(1, total):
        z1p = z1[t - 1]
        z2p = z2[t - 1]
        z1d = z1[t - 1 - d_s] if t - 1 - d_s >= 0 else 0.0
        z1[t] = z1p + dt * (c_lin * z1p - (z1p.real**2 + z1p.imag**2) * z1p) + n1[t]
        z2[t] = z2p + dt * (c_lin * z2p - (z2p.real**2 + z2p.imag**2) * z2p + g * z1d) + n2[t]
    return np.vstack([z1[burn:].real, z2[burn:].real])


def simulate_nongaussian_counterexample(n_samples, rng, p_advance=0.99):
    """
    Contraexemplo de mistura instantanea nao gaussiana irreversivel:
    Q_ij(f) = 0, A_ij(1) ~ 0.122208.
    """
    cycle = np.array([0.0, 2.0, 3.0, 1.0])
    states = np.empty(n_samples, dtype=np.int8)
    states[0] = rng.integers(0, 4)
    u_rand = rng.random(n_samples)
    resets = rng.integers(0, 4, size=n_samples)
    for t in range(1, n_samples):
        if u_rand[t] < p_advance:
            states[t] = (states[t - 1] + 1) & 3
        else:
            states[t] = resets[t]
    U = cycle[states] + rng.uniform(-0.01, 0.01, size=n_samples)
    V = rng.choice([-1.25, 1.25], size=n_samples)
    return np.vstack([U, U + V])


def verify_spectral_identity(rng):
    """Verificacao numerica da identidade A_ij(l) = -2 * integral Q_ord(f) sin(2*pi*f*l/fs) df."""
    N = 4096
    x = simulate_hopf_pair(N, 250.0, g=1.5, delay_ms=15.0, rng=rng)
    m = encode_ordinal_d3_batch(x[None, :, :], tau=1)[0]
    T = m.shape[1]
    states = np.unique(m)
    lag = 4
    p01 = np.mean(m[0] == np.roll(m[1], -lag))
    p10 = np.mean(m[1] == np.roll(m[0], -lag))
    A_direct = p01 - p10

    Q_ord = np.zeros(T)
    for s in states:
        I0 = (m[0] == s).astype(float)
        I1 = (m[1] == s).astype(float)
        I0 -= I0.mean()
        I1 -= I1.mean()
        S01 = (np.conj(np.fft.fft(I0)) * np.fft.fft(I1)) / T
        Q_ord += np.imag(S01)
    freqs = np.fft.fftfreq(T)
    A_spec = -2.0 * np.mean(Q_ord * np.sin(2 * np.pi * freqs * lag))
    return float(A_direct), float(A_spec), float(abs(A_direct - A_spec))


def run_benchmark_v2(seed=2026):
    rng = np.random.default_rng(seed)
    fs = 250.0
    fmin, fmax, f0 = 8.0, 13.0, 10.0
    epoch_len = int(4 * fs)
    n_samples = int(60 * fs)
    summary = {}

    # 0. Identidade espectral exata nos indicadores ordinais
    a_dir, a_sp, a_err = verify_spectral_identity(rng)
    summary["spectral_identity"] = {"A_direct": a_dir, "A_spectral": a_sp, "abs_err": a_err}
    print(f"[0] Identidade espectral: A_dir={a_dir:.6f}, A_spec={a_sp:.6f}, err={a_err:.2e}")

    # A. Controles nulos separados: Gaussiano vs Nao-gaussiano irreversivel (N=100)
    N_A = 100
    null_gauss = {k: np.zeros(N_A) for k in ["A_bar", "M_deb", "imcoh_signed", "dwpli"]}
    null_ng = {k: np.zeros(N_A) for k in ["A_lag1", "M_deb_lag1", "imcoh_signed", "dwpli"]}

    for r in range(N_A):
        s1 = bandpass_filter(rng.standard_normal(n_samples), fs, fmin, fmax)
        s2 = bandpass_filter(rng.standard_normal(n_samples), fs, fmin, fmax)
        s1 /= s1.std(); s2 /= s2.std()
        xg = np.vstack([0.8 * s1 + 0.2 * s2 + 0.1 * rng.standard_normal(n_samples),
                        0.7 * s1 + 0.3 * s2 + 0.1 * rng.standard_normal(n_samples)])
        ep_g_ord = segment_epochs(bandpass_filter(xg, fs, fmin, fmax), epoch_len)
        ep_g_raw = segment_epochs(xg, epoch_len)
        m_deb, a_bar, _, _ = pair_ordinal_metrics(ep_g_ord, fs, f0)
        imc_s, _, dw, _ = pair_spectral_metrics(ep_g_raw, fs, fmin, fmax)
        null_gauss["A_bar"][r] = a_bar
        null_gauss["M_deb"][r] = m_deb
        null_gauss["imcoh_signed"][r] = imc_s
        null_gauss["dwpli"][r] = dw

        xng = simulate_nongaussian_counterexample(n_samples, rng, p_advance=0.99)
        ep_ng = segment_epochs(xng, epoch_len)
        m_deb_ng, a_bar_ng, _, _ = pair_ordinal_metrics(ep_ng, fs, f0, tau=1, lags=np.array([1]))
        imc_ng, _, dw_ng, _ = pair_spectral_metrics(ep_ng, fs, 1.0, 120.0)
        null_ng["A_lag1"][r] = a_bar_ng
        null_ng["M_deb_lag1"][r] = m_deb_ng
        null_ng["imcoh_signed"][r] = imc_ng
        null_ng["dwpli"][r] = dw_ng

    summary["exp_A_gauss"] = {k: (float(v.mean()), float(v.std())) for k, v in null_gauss.items()}
    summary["exp_A_nongauss"] = {k: (float(v.mean()), float(v.std())) for k, v in null_ng.items()}
    print("[A] Gaussiano:", summary["exp_A_gauss"])
    print("[A] Nao-gaussiano:", summary["exp_A_nongauss"])

    # B. Curvas por lag sob atraso conhecido (10, 15, 25 ms) vs imCOH assinada
    lags_curve = np.arange(1, 26)
    lags_ms = lags_curve * (1000.0 / fs)
    delays_B = [10.0, 15.0, 25.0]
    curves_B = {}
    N_B = 40
    for d_ms in delays_B:
        A_mat = np.zeros((N_B, len(lags_curve)))
        imcoh_vals = np.zeros(N_B)
        for r in range(N_B):
            xh = simulate_hopf_pair(n_samples, fs, f0=f0, a=-2.5, g=2.0, delay_ms=d_ms, rng=rng)
            ep_ord = segment_epochs(bandpass_filter(xh, fs, fmin, fmax), epoch_len)
            ep_raw = segment_epochs(xh, epoch_len)
            _, _, a_c, _ = pair_ordinal_metrics(ep_ord, fs, f0, lags=lags_curve)
            imc_s, _, _, _ = pair_spectral_metrics(ep_raw, fs, fmin, fmax)
            A_mat[r] = a_c
            imcoh_vals[r] = imc_s
        curves_B[d_ms] = {
            "A_mean": A_mat.mean(axis=0),
            "A_sd": A_mat.std(axis=0),
            "imcoh_mean": float(imcoh_vals.mean()),
            "imcoh_sd": float(imcoh_vals.std()),
        }
    print("[B] imCOH assinada media:", {d: round(curves_B[d]["imcoh_mean"], 4) for d in delays_B})

    # C. Poder de deteccao calibrado a FPR=5% e AUC-ROC vs forca de acoplamento g
    g_grid = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]
    N_C = 120
    metrics_C = ["M_deb", "|imCOH|", "dwPLI", "|PSI|"]
    scores_C = {g: {m: np.zeros(N_C) for m in metrics_C} for g in g_grid}

    for g_val in g_grid:
        for r in range(N_C):
            xh = simulate_hopf_pair(n_samples, fs, f0=f0, a=-2.5, g=g_val, delay_ms=15.0, rng=rng)
            x_mix = np.vstack([0.85 * xh[0] + 0.15 * xh[1], 0.15 * xh[0] + 0.85 * xh[1]])
            ep_ord = segment_epochs(bandpass_filter(x_mix, fs, fmin, fmax), epoch_len)
            ep_raw = segment_epochs(x_mix, epoch_len)
            m_deb, _, _, _ = pair_ordinal_metrics(ep_ord, fs, f0)
            _, aic, dw, psi = pair_spectral_metrics(ep_raw, fs, fmin, fmax)
            scores_C[g_val]["M_deb"][r] = m_deb
            scores_C[g_val]["|imCOH|"][r] = aic
            scores_C[g_val]["dwPLI"][r] = dw
            scores_C[g_val]["|PSI|"][r] = abs(psi)

    thresholds_C = {m: float(np.percentile(scores_C[0.0][m], 95)) for m in metrics_C}
    power_C = {m: [] for m in metrics_C}
    auc_C = {m: [] for m in metrics_C}
    for g_val in g_grid[1:]:
        y_true = np.concatenate([np.zeros(N_C), np.ones(N_C)])
        for m in metrics_C:
            power_C[m].append(float(np.mean(scores_C[g_val][m] > thresholds_C[m])))
            y_score = np.concatenate([scores_C[0.0][m], scores_C[g_val][m]])
            auc_C[m].append(float(roc_auc_score(y_true, y_score)))

    summary["exp_C_g"] = g_grid[1:]
    summary["exp_C_power_fpr5"] = power_C
    summary["exp_C_auc"] = auc_C
    print("[C] Poder @ FPR=5%:", {m: [round(x, 3) for x in power_C[m]] for m in metrics_C})
    print("[C] AUC-ROC:", {m: [round(x, 3) for x in auc_C[m]] for m in metrics_C})

    # D. Vies residual de M_deb sob dependencia entre epocas (variando intervalo de guarda)
    guards_s = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    N_D = 150
    K_fixed = 15
    max_guard_samp = int(max(guards_s) * fs)
    total_D = K_fixed * (epoch_len + max_guard_samp) + int(2 * fs)
    guard_results = {}
    for g_s in guards_s:
        g_samp = int(np.round(g_s * fs))
        vals = np.zeros(N_D)
        for r in range(N_D):
            s1 = bandpass_filter(rng.standard_normal(total_D), fs, fmin, fmax)
            s2 = bandpass_filter(rng.standard_normal(total_D), fs, fmin, fmax)
            x = np.vstack([0.8 * s1 + 0.2 * s2, 0.7 * s1 + 0.3 * s2])
            ep = segment_epochs(x, epoch_len, guard=g_samp, max_K=K_fixed)
            m_deb, _, _, _ = pair_ordinal_metrics(ep, fs, f0)
            vals[r] = m_deb
        guard_results[g_s] = {
            "mean": float(vals.mean()),
            "sem": float(vals.std(ddof=1) / np.sqrt(N_D)),
            "sd": float(vals.std(ddof=1)),
        }
    summary["exp_D_guard"] = guard_results
    print("[D] Vies residual por guarda (s):", {k: (round(v["mean"], 6), round(v["sem"], 6)) for k, v in guard_results.items()})

    # E1. Robustez severa: sinh(3x) + 1% spikes (amplitude 100x DP)
    N_E = 60
    rob_clean = {m: np.zeros(N_E) for m in metrics_C}
    rob_sev = {m: np.zeros(N_E) for m in metrics_C}
    for r in range(N_E):
        xh = simulate_hopf_pair(n_samples, fs, f0=f0, a=-2.5, g=2.5, delay_ms=15.0, rng=rng)
        ep_c_ord = segment_epochs(bandpass_filter(xh, fs, fmin, fmax), epoch_len)
        ep_c_raw = segment_epochs(xh, epoch_len)
        rob_clean["M_deb"][r], _, _, _ = pair_ordinal_metrics(ep_c_ord, fs, f0)
        _, rob_clean["|imCOH|"][r], rob_clean["dwPLI"][r], p_c = pair_spectral_metrics(ep_c_raw, fs, fmin, fmax)
        rob_clean["|PSI|"][r] = abs(p_c)

        xs = np.copy(xh)
        xs[0] = np.sinh(3.0 * xs[0] / xs[0].std())
        n_sp = int(0.01 * n_samples)
        idx_sp = rng.choice(n_samples, size=n_sp, replace=False)
        xs[1, idx_sp] += rng.choice([-1.0, 1.0], size=n_sp) * 100.0 * xs[1].std()
        ep_s = segment_epochs(xs, epoch_len)
        rob_sev["M_deb"][r], _, _, _ = pair_ordinal_metrics(ep_s, fs, f0)
        _, rob_sev["|imCOH|"][r], rob_sev["dwPLI"][r], p_s = pair_spectral_metrics(ep_s, fs, fmin, fmax)
        rob_sev["|PSI|"][r] = abs(p_s)

    rob_retention = {m: float(100.0 * rob_sev[m].mean() / rob_clean[m].mean()) for m in metrics_C}
    summary["exp_E1_retention_pct"] = rob_retention
    print("[E1] Retencao sob estresse severo (%):", {k: round(v, 1) for k, v in rob_retention.items()})

    # E2. Varredura de tau no cenario nao-senoidal (original vs common-phase)
    taus = [1, 2, 3, 4, 5, 6]
    N_T = 50
    t_vec = np.arange(n_samples) / fs
    lag_ns = int(0.012 * fs)
    tau_cohen_d = {}
    for tau_val in taus:
        m_orig = np.zeros(N_T)
        m_surr = np.zeros(N_T)
        for r in range(N_T):
            ph = 2 * np.pi * f0 * t_vec + np.cumsum(0.05 * rng.standard_normal(n_samples))
            w = np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph)
            ns = np.vstack([w[:-lag_ns] + 0.2 * rng.standard_normal(n_samples - lag_ns),
                            w[lag_ns:] + 0.2 * rng.standard_normal(n_samples - lag_ns)])
            ns_s = common_phase_surrogate(ns, rng)
            m_orig[r], _, _, _ = pair_ordinal_metrics(segment_epochs(ns, epoch_len), fs, f0, tau=tau_val)
            m_surr[r], _, _, _ = pair_ordinal_metrics(segment_epochs(ns_s, epoch_len), fs, f0, tau=tau_val)
        pooled_sd = np.sqrt(0.5 * (m_orig.var(ddof=1) + m_surr.var(ddof=1)))
        d_val = (m_surr.mean() - m_orig.mean()) / (pooled_sd + 1e-15)
        tau_cohen_d[tau_val] = {
            "orig_mean": float(m_orig.mean()),
            "surr_mean": float(m_surr.mean()),
            "cohen_d": float(abs(d_val)),
        }
    summary["exp_E2_tau_sweep"] = tau_cohen_d
    print("[E2] Varredura de tau (|Cohen d|):", {k: round(v["cohen_d"], 2) for k, v in tau_cohen_d.items()})

    with open("benchmark_v2_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ==========================================================================
    # GERACAO DO PAINEL VISUAL (6 SUBPAINEIS, 300 DPI)
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5))
    plt.rcParams.update({"font.size": 9.5})

    # Painel A: Controles nulos separados (Gaussiano vs Nao-gaussiano irreversivel)
    ax = axes[0, 0]
    labels_a = ["Gaussiano\nA_bar", "Gaussiano\nimCOH ass.", "Nao-gauss.\nA(l=1)", "Nao-gauss.\nimCOH ass.", "Nao-gauss.\ndwPLI"]
    vals_a = [null_gauss["A_bar"], null_gauss["imcoh_signed"], null_ng["A_lag1"], null_ng["imcoh_signed"], null_ng["dwpli"]]
    cols_a = ["#2b7bba", "#d95f02", "#984ea3", "#d95f02", "#1b9e77"]
    bp = ax.boxplot(vals_a, patch_artist=True, widths=0.5, showfliers=False,
                    medianprops=dict(color="black", linewidth=1.5))
    for patch, c in zip(bp["boxes"], cols_a):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.axhline(0, color="gray", ls="--", lw=0.9)
    ax.axhline(0.122208, color="#984ea3", ls=":", lw=1.2, label="Teorico (~0.1222)")
    ax.set_xticklabels(labels_a, fontsize=8.0)
    ax.set_ylabel("Valor da metrica")
    ax.set_title("A. Controles nulos: Gaussiano vs. Nao-gaussiano", fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", ls=":", alpha=0.5)

    # Painel B: Curvas por lag vs imCOH assinada
    ax = axes[0, 1]
    pal_b = {10.0: "#1b9e77", 15.0: "#2b7bba", 25.0: "#d95f02"}
    ax.axvspan(5, 25, color="#2b7bba", alpha=0.10, label=r"Grade $\mathcal{L}_\alpha$ (5-25 ms)")
    for d_ms in delays_B:
        c = pal_b[d_ms]
        m_c = curves_B[d_ms]["A_mean"]
        s_c = curves_B[d_ms]["A_sd"]
        ax.plot(lags_ms, m_c, color=c, lw=1.8, label=f"A(l), lag={int(d_ms)}ms (imCOH={curves_B[d_ms]['imcoh_mean']:+.2f})")
        ax.fill_between(lags_ms, m_c - s_c, m_c + s_c, color=c, alpha=0.15)
    ax.axhline(0, color="gray", ls="--", lw=0.9)
    ax.axvline(50, color="crimson", ls=":", lw=1.0, alpha=0.7)
    ax.text(52, -0.32, r"$T_0/2$ (50 ms)", color="crimson", fontsize=8)
    ax.set_xlabel("Lag externo l (ms)")
    ax.set_ylabel("A_ij(l) medio (+- DP)")
    ax.set_title("B. Perfil de A(l) por lag e sinal alinhado a imCOH", fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.grid(ls=":", alpha=0.5)

    # Painel C: Poder de deteccao calibrado a FPR = 5%
    ax = axes[0, 2]
    pal_m = {"M_deb": "#2b7bba", "|imCOH|": "#d95f02", "dwPLI": "#1b9e77", "|PSI|": "#7570b3"}
    markers_m = {"M_deb": "o", "|imCOH|": "s", "dwPLI": "^", "|PSI|": "D"}
    for m in metrics_C:
        ax.plot(g_grid[1:], power_C[m], color=pal_m[m], marker=markers_m[m], lw=2.0, label=m)
    ax.set_xlabel("Forca de acoplamento g (Hopf + mistura instantanea)")
    ax.set_ylabel("Poder de deteccao (TPR @ FPR = 5%)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("C. Poder calibrado a FPR = 5% (mistura + atraso)", fontweight="bold")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.grid(ls=":", alpha=0.5)

    # Painel D: Vies residual de M_deb por intervalo de guarda
    ax = axes[1, 0]
    g_means = [guard_results[g]["mean"] * 1e4 for g in guards_s]
    g_sems = [guard_results[g]["sem"] * 1e4 for g in guards_s]
    ax.errorbar(guards_s, g_means, yerr=[1.96 * s for s in g_sems], fmt="o-", color="#2b7bba", capsize=4, lw=1.8)
    ax.axhline(0, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Intervalo de guarda entre epocas (s)")
    ax.set_ylabel(r"$M_{\mathrm{deb}}$ sob $H_0$ ($\times 10^{-4}$, media +- IC95%)")
    ax.set_title("D. Vies residual sob dependencia entre epocas", fontweight="bold")
    ax.grid(ls=":", alpha=0.5)

    # Painel E: Robustez sob estresse severo (% retencao)
    ax = axes[1, 1]
    x_pos = np.arange(len(metrics_C))
    ret_vals = [rob_retention[m] for m in metrics_C]
    bars = ax.bar(x_pos, ret_vals, color=[pal_m[m] for m in metrics_C], alpha=0.85, width=0.55)
    ax.axhline(100, color="gray", ls="--", lw=0.9)
    for b, v in zip(bars, ret_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics_C)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Retencao do sinal limpo (%)")
    ax.set_title("E. Robustez: sinh(3x) + 1% spikes (100x DP)", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5)

    # Painel F: Varredura de tau (nao-senoidal original vs common-phase)
    ax = axes[1, 2]
    tau_ms = [tv * (1000.0 / fs) for tv in taus]
    d_vals = [tau_cohen_d[tv]["cohen_d"] for tv in taus]
    ax.plot(tau_ms, d_vals, "o-", color="#984ea3", lw=2.0, markersize=7)
    for x_t, y_d in zip(tau_ms, d_vals):
        ax.text(x_t, y_d + 0.35, f"{y_d:.1f}", ha="center", fontsize=8.5)
    ax.set_xlabel(r"Atraso interno $\tau$ (ms, $d=3$)")
    ax.set_ylabel("|d de Cohen| (Original vs. Common-Phase)")
    ax.set_ylim(0, max(d_vals) * 1.18)
    ax.set_title(r"F. Sensibilidade nao-linear vs. $\tau$ (nao-senoidal)", fontweight="bold")
    ax.grid(ls=":", alpha=0.5)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Benchmark Sintetico v2: Matriz Ordinal A(l) vs. imCOH, dwPLI e PSI", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig("benchmark_v2_painel.png", dpi=300, bbox_inches="tight")
    print("Figura salva: benchmark_v2_painel.png")


if __name__ == "__main__":
    run_benchmark_v2(seed=2026)
