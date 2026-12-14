"""predict.py: inference functions for the submission (renamed from predict_template.py).

The grader imports this file, so it must work on its own: no internet, no files outside
this folder, and no code that runs at import time except loading weights.
Predict each sample independently. Do not retrain or compute statistics on the inputs.

Task 1: atrial fibrillation (AFib) from a single 10 s Lead I ECG at 100 Hz
==========================================================================
The notebook imports this module for training, so preprocessing and features are guaranteed to
be identical at training and inference time.

Feature-based models (logistic regression baseline, XGBoost)
  1. clean_signal      repair NaN/inf samples, zero-phase Butterworth band-pass 0.5-40 Hz
  2. robust_scale      per-record median/IQR scaling, clipped. Removes gain differences between
                       devices; uses only the record itself, never statistics across inputs
  3. detect_r_peaks    polarity-invariant QRS detector on the squared-derivative energy envelope
  4. extract_features  33 features in four groups:
                       - RR irregularity (AFib is "irregularly irregular")
                       - atrial activity: P-wave consistency and fibrillatory (f-) wave power
                         after cancelling the QRS-T complex
                       - spectral band powers and spectral entropy
                       - fractal dimension (Higuchi, Katz) of the signal and atrial residual
  5. model             predict_ecg_lr / predict_ecg_xgb

Neural network
  preprocess_batch (steps 1-2, vectorized) -> ECGResNet, a 1D residual CNN on the waveform.

Ensemble
  predict_ecg_ens averages the XGBoost and CNN probabilities. The two make different errors:
  XGBoost depends on R-peak detection, the CNN learns waveform shape directly.

Which model predict_ecg uses, and the frozen decision threshold, are read from
weights/ecg_config.json, which the notebook writes after comparing models on fold 9.

Task 2: seven-class dermatoscopic image classification (DermaMNIST-C)
=====================================================================
  derm_preprocess      per image: Shades-of-Gray colour constancy -> resize -> ImageNet
                       normalization (fixed constants, no statistics computed on the inputs)
  derm_color_features  47 colour/texture features for the logistic-regression baseline
  build_convnext       torchvision ConvNeXt-Tiny with a 7-way head, fine-tuned from ImageNet
  derm_predict_proba   softmax averaged over flip/rotation views (test-time augmentation)

The final model, resolution and number of TTA views are read from weights/derm_config.json,
which the notebook writes after the grid search on the validation set.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")   # all model files are loaded relative to this file

FS = 100  # sampling rate of the input signals (Hz); 1000 samples = 10 s

# Trapezoidal integration: np.trapezoid in NumPy >= 2.0, np.trapz in older versions
# (same function, renamed), so predict.py also runs if the grader has NumPy 1.x
_trapz = getattr(np, "trapezoid", None) or np.trapz

# ---------------------------------------------------------------------------
# 1-2. Preprocessing
# ---------------------------------------------------------------------------
# Band-pass 0.5-40 Hz, 3rd-order Butterworth in second-order sections (numerically stable).
#   - 0.5 Hz high-pass removes baseline wander (breathing, electrode motion).
#   - 40 Hz low-pass removes muscle noise and mains hum. At 100 Hz sampling, the highest
#     representable frequency is 50 Hz, so 50 Hz mains sits exactly at that limit.
#   - The band is deliberately wide: AFib f-waves (~4-9 Hz) and P waves must survive filtering.
# sosfiltfilt runs the filter forward and backward, so it adds no phase shift (waves stay aligned).
_SOS = butter(3, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")


def clean_signal(x):
    """Repair non-finite samples, remove baseline wander and high-frequency noise.

    Parameters
    ----------
    x : array (L,)  raw Lead I in mV

    Returns
    -------
    array (L,) float64, band-passed signal. An all-NaN record becomes all zeros, so a corrupt
    input still yields a prediction instead of an error.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        # linear interpolation across gaps (edges are held at the nearest valid value)
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    x = x - np.median(x)   # remove DC offset first to reduce filter edge transients
    return sosfiltfilt(_SOS, x)


def robust_scale(x, clip=20.0):
    """Per-record median/IQR scaling, clipped to +-clip.

    Median and IQR are robust to the tall QRS spikes (a mean/SD would be dominated by them).
    Dividing by the record's own spread removes amplitude differences between devices and
    electrode placements. Clipping limits the effect of large motion artifacts.
    Falls back to SD (plus epsilon) when the IQR is ~0, e.g. for a flat signal.
    """
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    iqr = q75 - q25
    if iqr < 1e-6:
        iqr = np.std(x) + 1e-6
    return np.clip((x - q50) / iqr, -clip, clip)


def preprocess_batch(signals, clip=20.0):
    """Vectorized clean_signal + robust_scale: (n, L) raw mV -> (n, L) float32.

    Used for the CNN, where whole training sets are preprocessed every epoch. Each row is
    still processed on its own (no statistics shared across records). Matches the per-record
    functions to within ~1e-6.
    """
    x = np.asarray(signals, dtype=np.float64).reshape(len(signals), -1).copy()
    # NaN repair is per row and rare, so only loop over rows that need it
    bad_rows = np.flatnonzero(~np.isfinite(x).all(axis=1))
    for i in bad_rows:
        bad = ~np.isfinite(x[i])
        if bad.all():
            x[i] = 0.0
        else:
            idx = np.arange(x.shape[1])
            x[i, bad] = np.interp(idx[bad], idx[~bad], x[i, ~bad])
    x = x - np.median(x, axis=1, keepdims=True)
    x = sosfiltfilt(_SOS, x, axis=-1)
    q25, q50, q75 = np.percentile(x, [25, 50, 75], axis=1, keepdims=True)
    iqr = q75 - q25
    iqr = np.where(iqr < 1e-6, x.std(axis=1, keepdims=True) + 1e-6, iqr)
    return np.clip((x - q50) / iqr, -clip, clip).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. R-peak detection
# ---------------------------------------------------------------------------
def detect_r_peaks(x):
    """Return R-peak sample indices of a cleaned, scaled signal.

    A simplified Pan-Tompkins detector:
      1. Squared first derivative: emphasizes the steep QRS slopes, and squaring makes the
         detector work for upright and inverted QRS complexes alike (polarity invariant).
      2. 120 ms moving-window integration (12 samples): merges each QRS into one energy bump.
      3. Peaks above 25% of the envelope's 99th percentile, at least 250 ms apart
         (refractory period, i.e. at most 240 bpm). A percentile, not the max, so one
         artifact spike does not raise the threshold above every real beat.
      4. Each detection is moved to the largest |amplitude| within +-60 ms, the R peak itself.
      5. Detections that collapsed to within 250 ms of each other are merged, keeping the
         larger one.
    Returns an empty array for a flat signal.
    """
    # Steps 1-2: squared derivative, smoothed by a 120 ms moving average
    d = np.diff(x, prepend=x[0])
    env = np.convolve(d ** 2, np.ones(12) / 12, mode="same")
    # Step 3: candidate beats = envelope peaks above 25% of its 99th percentile, >= 250 ms apart
    ref = np.percentile(env, 99)
    if ref <= 0:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(env, height=0.25 * ref, distance=int(0.25 * FS))
    # Step 4: move each detection to the largest |amplitude| within +-60 ms (the R peak itself)
    w = int(0.06 * FS)
    refined = []
    for p in peaks:
        lo, hi = max(0, p - w), min(len(x), p + w + 1)
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    refined = np.unique(refined)
    # merge detections that collapsed to within the refractory period
    if len(refined) > 1:
        keep = [refined[0]]
        for p in refined[1:]:
            if p - keep[-1] >= int(0.25 * FS):
                keep.append(p)
            elif abs(x[p]) > abs(x[keep[-1]]):
                keep[-1] = p
        refined = np.array(keep)
    return refined.astype(int)


# ---------------------------------------------------------------------------
# 4. Features
# ---------------------------------------------------------------------------
def _rr_features(peaks):
    """Heart-rate and RR-interval irregularity features (17 values).

    AFib's hallmark is an irregularly irregular ventricular rhythm, so most features measure
    beat-to-beat variability. Most are divided by the mean RR interval so that they describe
    relative irregularity and do not simply track heart rate.

    Features (RR = interval between consecutive R peaks, in seconds):
      n_beats           number of detected beats in 10 s
      hr_mean, rr_mean  mean heart rate (bpm) and mean RR
      rr_sdnn, rr_cv    SD of RR, and SD / mean (coefficient of variation)
      rr_rmssd(_norm)   root mean square of successive RR differences (short-term variability)
      rr_madsd_norm     median |successive difference| / mean RR (robust to one missed beat)
      rr_pnn50          fraction of successive differences > 50 ms
      rr_pnn10pct       fraction of successive differences > 10% of the preceding RR
      rr_range_norm     (max RR - min RR) / mean RR
      poincare_sd1/sd2  spread of the Poincare plot (RR[i+1] vs RR[i]) across / along the
                        identity line: short- vs long-term variability. AFib -> large, round cloud
      poincare_ratio    sd1 / sd2
      rr_hist_entropy   Shannon entropy of the normalized RR histogram (AFib -> spread out)
      rr_turning_ratio  fraction of RR values that are a local max/min (random series ~ 2/3)
      rr_sampen         sample entropy of normalized RR (unpredictability of the sequence)

    With fewer than 3 RR intervals (e.g. failed detection) all but n_beats are NaN.
    """
    f = {}
    rr = np.diff(peaks) / FS  # seconds
    f["n_beats"] = len(peaks)
    keys = ["hr_mean", "rr_mean", "rr_sdnn", "rr_cv", "rr_rmssd", "rr_rmssd_norm",
            "rr_madsd_norm", "rr_pnn50", "rr_pnn10pct", "rr_range_norm", "poincare_sd1",
            "poincare_sd2", "poincare_ratio", "rr_hist_entropy", "rr_turning_ratio",
            "rr_sampen"]
    if len(rr) < 3:
        return {**f, **{k: np.nan for k in keys}}
    m = rr.mean()
    drr = np.diff(rr)   # successive differences
    f["hr_mean"] = 60.0 / m
    f["rr_mean"] = m
    f["rr_sdnn"] = rr.std()
    f["rr_cv"] = rr.std() / m
    f["rr_rmssd"] = np.sqrt(np.mean(drr ** 2))
    f["rr_rmssd_norm"] = f["rr_rmssd"] / m
    f["rr_madsd_norm"] = np.median(np.abs(drr)) / m
    f["rr_pnn50"] = np.mean(np.abs(drr) > 0.05)
    f["rr_pnn10pct"] = np.mean(np.abs(drr) / rr[:-1] > 0.10)
    f["rr_range_norm"] = (rr.max() - rr.min()) / m
    # Poincare descriptors from their closed forms: SD1^2 = Var(dRR)/2, SD2^2 = 2 Var(RR) - SD1^2
    sd1 = np.std(drr) / np.sqrt(2)
    sd2 = np.sqrt(max(2 * rr.var() - sd1 ** 2, 0.0))
    f["poincare_sd1"] = sd1 / m
    f["poincare_sd2"] = sd2 / m
    f["poincare_ratio"] = sd1 / (sd2 + 1e-6)
    # entropy of normalized RR histogram (16 bins over +-50% of mean RR)
    h, _ = np.histogram(rr / m, bins=16, range=(0.5, 1.5))
    p = h[h > 0] / h.sum()
    f["rr_hist_entropy"] = float(-(p * np.log2(p)).sum())
    # turning points: an interior RR that is higher or lower than both neighbours.
    # A random series has ~2/3 turning points; a regular or slowly varying rhythm has fewer.
    if len(rr) >= 3:
        tp = np.sum((rr[1:-1] - rr[:-2]) * (rr[1:-1] - rr[2:]) > 0)
        f["rr_turning_ratio"] = tp / (len(rr) - 2)
    f["rr_sampen"] = _sample_entropy(rr / m, m=1, r=0.1)
    return f


def _sample_entropy(x, m=1, r=0.1):
    """Sample entropy SampEn(m, r) = -ln(A / B).

    B = number of pairs of length-m templates within tolerance r (Chebyshev distance),
    A = the same for length m+1. Higher = less predictable. m=1 because a 10 s record has only
    ~8-20 RR intervals; r=0.1 is relative to the mean RR because x is normalized by it.
    When no length-(m+1) matches exist the value is undefined; ln(n - m), the upper bound,
    is returned instead so that very irregular series still get a high value.
    """
    n = len(x)
    if n < m + 2:
        return np.nan

    def count(k):
        # all pairwise Chebyshev distances between length-k templates; exclude self-matches
        t = np.array([x[i:i + k] for i in range(n - k)])
        d = np.max(np.abs(t[:, None, :] - t[None, :, :]), axis=2)
        return (np.sum(d <= r) - len(t)) / 2

    b, a = count(m), count(m + 1)
    if a == 0 or b == 0:
        return np.log(n - m) if b > 0 else np.nan  # undefined -> treat as highly irregular
    return float(-np.log(a / b))


def _beat_features(x, peaks):
    """Morphology and atrial-activity features from beat-aligned segments (7 values).

    Each beat is cut from 300 ms before to 400 ms after its R peak, and the median over beats
    forms a template (the median ignores the occasional ectopic beat).

      qrs_corr_mean/min   correlation of each QRS (+-80 ms) with the template. Low values
                          flag ectopic beats or noise, which can mimic RR irregularity.
      p_corr_mean         correlation of each beat's P-wave window (300-80 ms before R) with
                          the template. Sinus rhythm has a repeatable P wave -> high; AFib has
                          no P wave, only chaotic f-waves -> low. The single strongest feature.
      p_energy_ratio      amplitude of the template's P window relative to its QRS. Averaging
                          cancels f-waves, so AFib templates have a flat P window.
      resid_fwave_ratio   QRS-T cancellation: subtract the template from every beat, leaving
                          the atrial activity. Fraction of residual power in 4-9 Hz, the
                          typical f-wave band.
      resid_rel_power     residual variance / signal variance (how much is left unexplained).
      resid_higuchi_fd    complexity of the residual: f-waves are more irregular than an
                          isoelectric baseline.

    Beats too close to the record edges are dropped. Fewer than 3 usable beats -> all NaN.
    """
    keys = ["qrs_corr_mean", "qrs_corr_min", "p_corr_mean", "p_energy_ratio",
            "resid_fwave_ratio", "resid_rel_power", "resid_higuchi_fd"]
    pre, post = int(0.30 * FS), int(0.40 * FS)   # 30 samples before R, 40 after
    peaks = peaks[(peaks - pre >= 0) & (peaks + post < len(x))]
    if len(peaks) < 3:
        return {k: np.nan for k in keys}
    beats = np.stack([x[p - pre:p + post] for p in peaks])   # (n_beats, 70)
    tmpl = np.median(beats, axis=0)
    f = {}
    # QRS consistency (+-80 ms around R): ectopic beats lower it
    q = slice(pre - 8, pre + 8)
    qc = [_corr(b[q], tmpl[q]) for b in beats]
    f["qrs_corr_mean"], f["qrs_corr_min"] = float(np.nanmean(qc)), float(np.nanmin(qc))
    # P-wave window: 300 ms to 80 ms before R. Consistent P waves -> high correlation
    pw = slice(0, pre - 8)
    pc = [_corr(b[pw], tmpl[pw]) for b in beats]
    f["p_corr_mean"] = float(np.nanmean(pc))
    # energy of the averaged P window relative to QRS: AFib averages out to ~flat
    f["p_energy_ratio"] = float(np.std(tmpl[pw]) / (np.std(tmpl[q]) + 1e-6))
    # QRS-T cancellation: subtract the template, keep the atrial residual
    # (samples outside any beat window are left as they are)
    resid = x.copy()
    for p, b in zip(peaks, beats):
        resid[p - pre:p + post] = b - tmpl
    fr, pr = welch(resid, fs=FS, nperseg=min(256, len(resid)))
    tot = _trapz(pr, fr) + 1e-12
    band = (fr >= 4) & (fr <= 9)
    f["resid_fwave_ratio"] = float(_trapz(pr[band], fr[band]) / tot)
    f["resid_rel_power"] = float(np.var(resid) / (np.var(x) + 1e-12))
    # complexity of the atrial residual: fibrillatory waves are more irregular than an isoelectric baseline
    f["resid_higuchi_fd"] = higuchi_fd(resid)
    return f


def higuchi_fd(x, kmax=10):
    """Higuchi fractal dimension (1 = smooth line, 2 = space-filling noise).

    For each scale k = 1..kmax the curve is subsampled every k points (k offsets m), and its
    normalized length L(k) is averaged over offsets. For a fractal curve L(k) ~ k^(-D), so the
    dimension D is the slope of log L(k) vs log(1/k). Sanity checks: a straight line gives
    1.0, white noise ~2.0.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    ks = np.arange(1, kmax + 1)
    lk = []
    for k in ks:
        lm = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if len(idx) < 2:
                continue
            # length of the subsampled curve, rescaled so all (m, k) are comparable
            norm = (n - 1) / ((len(idx) - 1) * k)
            lm.append(np.abs(np.diff(x[idx])).sum() * norm / k)
        lk.append(np.mean(lm))
    lk = np.asarray(lk)
    if np.any(lk <= 0):   # flat signal: log undefined
        return np.nan
    slope = np.polyfit(np.log(1.0 / ks), np.log(lk), 1)[0]
    return float(slope)


def katz_fd(x):
    """Katz fractal dimension of the waveform.

    D = log10(n) / (log10(n) + log10(d / L)), with L the total curve length (sum of |steps|),
    d the largest distance from the first sample, and n the number of steps. Unlike Higuchi,
    the value is not bounded by 2 for noisy signals; it is used only as a relative measure.
    """
    x = np.asarray(x, dtype=np.float64)
    steps = np.abs(np.diff(x))
    total = steps.sum()
    if total <= 0:
        return np.nan
    n = len(steps)
    d = np.max(np.abs(x - x[0]))
    if d <= 0:
        return np.nan
    return float(np.log10(n) / (np.log10(n) + np.log10(d / total)))


def _corr(a, b):
    """Pearson correlation; NaN if either segment is constant (avoids division by zero)."""
    sa, sb = a.std(), b.std()
    if sa < 1e-8 or sb < 1e-8:
        return np.nan
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def _spectral_features(x):
    """Frequency-domain and complexity features of the whole record (9 values).

      psd_<lo>_<hi>     fraction of power (Welch PSD) in 0.5-3, 3-4, 4-9, 9-15 and 15-40 Hz.
                        Relative powers, so independent of amplitude.
      spectral_entropy  flatness of the spectrum, normalized to [0, 1] (noise -> 1)
      zero_cross_rate   fraction of samples where the scaled signal changes sign
      higuchi_fd        Higuchi fractal dimension of the whole signal
      katz_fd           Katz fractal dimension of the whole signal
    """
    # Power spectral density (Welch, 2.56 s windows) and total power
    fr, p = welch(x, fs=FS, nperseg=256)
    tot = _trapz(p, fr) + 1e-12
    f = {}
    # Relative power in each band
    for lo, hi in [(0.5, 3), (3, 4), (4, 9), (9, 15), (15, 40)]:
        b = (fr >= lo) & (fr < hi)
        f[f"psd_{lo}_{hi}"] = float(_trapz(p[b], fr[b]) / tot)
    # Spectral entropy: treat the normalized PSD as a probability distribution
    pn = p / (p.sum() + 1e-12)
    pn = pn[pn > 0]
    f["spectral_entropy"] = float(-(pn * np.log2(pn)).sum() / np.log2(len(p)))
    # Time-domain complexity measures
    f["zero_cross_rate"] = float(np.mean(np.diff(np.sign(x)) != 0))
    f["higuchi_fd"] = higuchi_fd(x)
    f["katz_fd"] = katz_fd(x)
    return f


def extract_features(signal):
    """Feature dict for one raw Lead I record (1000 samples, mV): clean -> scale -> R peaks
    -> RR, beat-morphology and spectral features (33 in total, ordered as FEATURE_NAMES)."""
    # Preprocess, find beats, then compute the three feature groups
    x = robust_scale(clean_signal(signal))
    peaks = detect_r_peaks(x)
    return {**_rr_features(peaks), **_beat_features(x, peaks), **_spectral_features(x)}


# Column order of the feature matrix, taken from a synthetic spiky signal so it is fixed at
# import time. The saved LR and XGBoost models rely on this order.
FEATURE_NAMES = list(extract_features(np.sin(np.linspace(0, 60, 1000)) ** 15).keys())


def extract_features_batch(signals):
    """(n, 1000) -> (n, n_features) float32 matrix; NaN marks undefined features.

    XGBoost handles NaN natively; the logistic regression pipeline imputes the training median.
    About 2 ms per record on a CPU.
    """
    signals = np.asarray(signals, dtype=np.float32).reshape(len(signals), -1)
    # One feature dict per record, then stack in FEATURE_NAMES column order
    rows = [extract_features(s) for s in signals]
    return np.array([[r[k] for k in FEATURE_NAMES] for r in rows], dtype=np.float32)


# ---------------------------------------------------------------------------
# Neural network: 1D ResNet on the preprocessed waveform
# ---------------------------------------------------------------------------
class _ResBlock(nn.Module):
    """Residual block: conv-BN-ReLU-dropout-conv-BN, plus a shortcut, then ReLU.

    The first convolution uses `stride` to downsample. When the shape changes (stride > 1 or
    a different channel count), the shortcut is a 1x1 strided convolution so it can be added.
    Kernel size 7 = 70 ms at 100 Hz; padding k // 2 keeps the length (before striding).
    """

    def __init__(self, c_in, c_out, stride, k=7, p_drop=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
            nn.BatchNorm1d(c_out), nn.ReLU(inplace=True), nn.Dropout(p_drop),
            nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False), nn.BatchNorm1d(c_out))
        self.skip = (nn.Identity() if stride == 1 and c_in == c_out else
                     nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                                   nn.BatchNorm1d(c_out)))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class ECGResNet(nn.Module):
    """Input (n, 1, 1000) -> AFib logit (n, 1). Receptive field covers several beats, and
    global average + max pooling make the output independent of where beats fall.

    Layout (time length in brackets, ~300k parameters):
      stem    conv k=11, stride 2, 16 channels               [1000 -> 500]
      blocks  4 residual blocks, each stride 2:
              16->32 [250], 32->64 [125], 64->64 [63], 64->128 [32]
      head    concat(global mean, global max) over time -> 256 -> dropout 0.3 -> linear -> logit

    Mean pooling summarizes the rhythm over the whole record; max pooling keeps short local
    events (e.g. a single irregular beat). Returns a logit; apply a sigmoid for a probability
    (see cnn_predict_proba). The training loss is BCEWithLogitsLoss.
    """

    def __init__(self, widths=(16, 32, 64, 64, 128), p_drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, widths[0], 11, stride=2, padding=5, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(*[_ResBlock(a, b, stride=2)
                                      for a, b in zip(widths[:-1], widths[1:])])
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(2 * widths[-1], 1))

    def forward(self, x):
        # (n, 1, 1000) -> stem -> residual blocks -> (n, 128, 32)
        h = self.blocks(self.stem(x))   # (n, 128, 32)
        # Pool over time (mean and max), concatenate -> (n, 256), then dropout + linear -> logit
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


def cnn_predict_proba(model, x_pre, batch_size=512):
    """x_pre: preprocessed (n, L) array (from preprocess_batch) -> (n,) probabilities.

    Runs in eval mode (dropout off, BatchNorm uses its stored training statistics, so each
    record's prediction does not depend on the others in the batch) and without gradients.
    Uses whatever device the model is on.
    """
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_pre), batch_size):
            # add the channel dimension: (batch, L) -> (batch, 1, L)
            xb = torch.as_tensor(x_pre[i:i + batch_size], dtype=torch.float32)[:, None].to(device)
            out.append(torch.sigmoid(model(xb)).squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------------------
# 5. Models (weights saved by the notebook into weights/)
# ---------------------------------------------------------------------------
# Loaded lazily on first use and cached, so importing this module stays fast and only the
# models actually needed are read from disk.
_MODELS = {}


def _load(name):
    """Return the saved model `name` ("lr", "xgb" or "cnn"), loading it on first use.

    Files in weights/:
      ecg_lr.joblib  sklearn Pipeline: median imputer -> StandardScaler -> LogisticRegression
      ecg_xgb.json   XGBoost model in its native JSON format (keeps the early-stopping
                     best_iteration, which predict_proba uses automatically)
      ecg_cnn.pt     ECGResNet state_dict (loaded with weights_only=True: tensors only,
                     no arbitrary code); runs on GPU when available, else CPU
    """
    if name not in _MODELS:
        if name == "lr":
            import joblib
            _MODELS[name] = joblib.load(os.path.join(WEIGHTS, "ecg_lr.joblib"))
        elif name == "xgb":
            import xgboost as xgb
            m = xgb.XGBClassifier()
            m.load_model(os.path.join(WEIGHTS, "ecg_xgb.json"))
            _MODELS[name] = m
        elif name == "cnn":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            m = ECGResNet()
            m.load_state_dict(torch.load(os.path.join(WEIGHTS, "ecg_cnn.pt"),
                                         map_location=device, weights_only=True))
            _MODELS[name] = m.to(device).eval()
    return _MODELS[name]


# Each predictor takes raw signals (n, 1000) in mV and returns (n,) probabilities in [0, 1].
# NaN probabilities (should not happen, but would score 0 points) are replaced by 0.
def predict_ecg_lr(signals):
    """Baseline: logistic regression on handcrafted features. Returns (n,) AFib probabilities."""
    p = _load("lr").predict_proba(extract_features_batch(signals))[:, 1]
    return np.clip(np.nan_to_num(p, nan=0.0), 0, 1)


def predict_ecg_xgb(signals):
    """XGBoost on handcrafted features. Returns (n,) AFib probabilities."""
    p = _load("xgb").predict_proba(extract_features_batch(signals))[:, 1]
    return np.clip(np.nan_to_num(p, nan=0.0), 0, 1)


def predict_ecg_cnn(signals):
    """1D ResNet on the band-passed, robust-scaled waveform. Returns (n,) AFib probabilities."""
    p = cnn_predict_proba(_load("cnn"), preprocess_batch(signals))
    return np.clip(np.nan_to_num(p, nan=0.0), 0, 1)


def predict_ecg_ens(signals):
    """Mean of XGBoost and CNN probabilities (equal weights, no parameters fitted)."""
    return (predict_ecg_xgb(signals) + predict_ecg_cnn(signals)) / 2


# Short names used in weights/ecg_config.json and in the notebook
ECG_PREDICTORS = {"lr": predict_ecg_lr, "xgb": predict_ecg_xgb,
                  "cnn": predict_ecg_cnn, "ens": predict_ecg_ens}

# Final model and thresholds are chosen on fold 9 and written to weights/ecg_config.json
# by the notebook. Defaults apply only before training.
#   {"final_model": "ens", "thresholds": {"lr": ..., "xgb": ..., "cnn": ..., "ens": ...}}
# Each threshold maximizes F1 on fold 9 for that model. Thresholds are high (~0.8) because
# up-weighting AFib during training shifts all probabilities upward.
_cfg_path = os.path.join(WEIGHTS, "ecg_config.json")
_cfg = json.load(open(_cfg_path)) if os.path.exists(_cfg_path) else {}
ECG_FINAL_MODEL = _cfg.get("final_model", "xgb")
ECG_THRESHOLDS = _cfg.get("thresholds", {})

# Task 1: threshold chosen on PTB-XL fold 9 (validation), then frozen.
ECG_THRESHOLD = float(ECG_THRESHOLDS.get(ECG_FINAL_MODEL, 0.5))


def predict_ecg(signals):
    """signals: float32 array (n, 1000), Lead I, 10 s at 100 Hz, in mV.
    Returns an array (n,) with the probability of atrial fibrillation (values in [0, 1]).

    Dispatches to the model named in weights/ecg_config.json (ECG_FINAL_MODEL)."""
    return ECG_PREDICTORS[ECG_FINAL_MODEL](signals)


# =====================================================================================
# Task 2: seven-class classification of dermatoscopic images (DermaMNIST-C)
# =====================================================================================
# Pipeline (identical in training and at inference; every step uses only the image itself):
#   uint8 RGB (n, H, W, 3) -> float [0, 1], (n, 3, H, W)
#   -> Shades-of-Gray colour constancy (per image; removes the colour cast of the light source
#      and camera, a major source of shift between dermoscopes and sites)
#   -> resize to the model resolution (no-op at 224)
#   -> normalize with the fixed ImageNet mean/std that the pretrained weights expect
#      (constants from ImageNet, not statistics computed on our data or on the inputs)
# Models: logistic regression on colour/texture features (baseline) and ConvNeXt-Tiny
# (torchvision, ImageNet-1k pretrained, fine-tuned). Test-time augmentation (TTA) averages the
# softmax over flips/rotations of each image; lesions have no canonical orientation.

DERM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def derm_to_tensor(images, device="cpu"):
    """uint8 (n, H, W, 3) numpy array or tensor -> float32 tensor (n, 3, H, W) in [0, 1]."""
    x = torch.as_tensor(np.asarray(images) if not torch.is_tensor(images) else images)
    return x.to(device).permute(0, 3, 1, 2).float().div_(255.0)


def shades_of_gray(x, p=6, eps=1e-6):
    """Shades-of-Gray colour constancy (Finlayson & Trezzi 2004), applied to each image separately.

    The illuminant colour is estimated per image and channel as the Minkowski p-norm mean
    e_c = mean(x_c ** p) ** (1/p) (p=1 is gray-world, p=inf is max-RGB; p=6 is the usual choice
    for dermoscopy). e is rescaled so a white illuminant gives (1, 1, 1), and each channel is
    divided by its e_c. Overall brightness is roughly preserved; a colour cast is removed.

    x: float tensor (n, 3, H, W) in [0, 1]. Returns a tensor of the same shape, clipped to [0, 1].
    """
    x = x.float()
    e = x.clamp_min(0).pow(p).mean(dim=(2, 3), keepdim=True).pow(1.0 / p)   # (n, 3, 1, 1)
    e = e / (e.norm(dim=1, keepdim=True) + eps) * np.sqrt(3.0)
    return (x / (e + eps)).clamp_(0.0, 1.0)


def derm_preprocess(x, size=224, color_constancy=True):
    """float [0, 1] tensor (n, 3, H, W) -> network input (n, 3, size, size).

    Colour constancy (optional, on by default) -> antialiased bilinear resize if needed ->
    ImageNet normalization. Works on whatever device x is on.
    """
    if color_constancy:
        x = shades_of_gray(x)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = nn.functional.interpolate(x, size=(size, size), mode="bilinear",
                                      align_corners=False, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# --- Baseline: logistic regression on handcrafted colour / texture features ---
def derm_color_features(images, batch_size=256):
    """Simple per-image features for the baseline. images: uint8 (n, H, W, 3) -> (n, 47) float32.

    Computed on a 64 x 64 colour-constancy-corrected copy of each image:
      - RGB and HSV channel means, SDs and 10/50/90th percentiles (30)
      - 4-bin histogram of hue and of saturation (8)
      - lesion/surround contrast: centre-crop mean minus border mean, per RGB channel (3)
      - grayscale texture: mean and SD of the gradient magnitude, centre and whole image (4)
      - fraction of dark pixels (gray < 0.3) and of near-white pixels (gray > 0.9) (2)
    """
    out = []
    for i in range(0, len(images), batch_size):          # batches keep memory use small
        # downsample to 64 x 64 (enough for colour statistics, and fast), then colour constancy
        x = derm_to_tensor(images[i:i + batch_size])
        x = nn.functional.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False, antialias=True)
        x = shades_of_gray(x)
        n = x.shape[0]
        # HSV from RGB (vectorized)
        mx, _ = x.max(1); mn, _ = x.min(1); d = mx - mn
        r, g, b = x[:, 0], x[:, 1], x[:, 2]
        h = torch.where(mx == r, ((g - b) / (d + 1e-6)) % 6,
                        torch.where(mx == g, (b - r) / (d + 1e-6) + 2, (r - g) / (d + 1e-6) + 4)) / 6
        s = d / (mx + 1e-6)
        # distribution statistics of R, G, B, H, S, V (V = max channel) over all pixels
        chans = torch.stack([r, g, b, h, s, mx], 1).flatten(2)                 # (n, 6, 4096)
        q = torch.quantile(chans, torch.tensor([0.1, 0.5, 0.9]), dim=2).permute(1, 2, 0)  # (n, 6, 3)
        f = [chans.mean(2), chans.std(2), q.flatten(1)]
        # 4-bin histograms of hue and saturation (fraction of pixels per bin)
        f += [torch.stack([((h >= a) & (h < a + 0.25)).float().mean((1, 2)) for a in (0, .25, .5, .75)], 1),
              torch.stack([((s >= a) & (s < a + 0.25 + 1e-6)).float().mean((1, 2)) for a in (0, .25, .5, .75)], 1)]
        # lesions are usually centred: mean colour of the centre minus the outer 8-pixel ring
        centre = x[:, :, 16:48, 16:48].mean((2, 3))
        border = (x.sum((2, 3)) - x[:, :, 8:56, 8:56].sum((2, 3))) / (64 * 64 - 48 * 48)
        f.append(centre - border)
        # texture: gradient magnitude of the grayscale image (whole image and centre)
        gray = x.mean(1, keepdim=True)
        gx = gray[..., :, 1:] - gray[..., :, :-1]; gy = gray[..., 1:, :] - gray[..., :-1, :]
        gm = (gx[..., :-1, :] ** 2 + gy[..., :, :-1] ** 2).sqrt().squeeze(1)   # (n, 63, 63)
        gmc = gm[:, 16:47, 16:47]
        f.append(torch.stack([gm.flatten(1).mean(1), gm.flatten(1).std(1),
                              gmc.flatten(1).mean(1), gmc.flatten(1).std(1)], 1))
        # dark (pigment) and near-white (glare, scale) pixel fractions
        f.append(torch.stack([(gray < 0.3).float().flatten(1).mean(1), (gray > 0.9).float().flatten(1).mean(1)], 1))
        out.append(torch.cat([t.reshape(n, -1) for t in f], 1).numpy())   # (n, 47) for this batch
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 47), np.float32)


# --- ConvNeXt-Tiny ---
def build_convnext(num_classes=7, pretrained=False, drop_path=0.1):
    """torchvision ConvNeXt-Tiny (Liu et al. 2022) with a new num_classes-way linear head.

    pretrained=True downloads the ImageNet-1k weights (training only, in the notebook).
    predict.py always builds it with pretrained=False and loads our fine-tuned state_dict, so
    inference needs no internet. drop_path = stochastic depth rate (regularization, training only).
    """
    from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
    m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None,
                      stochastic_depth_prob=drop_path)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    return m


# The 8 symmetries of the square (dihedral group D4). TTA with n views uses the first n.
# Order: identity, horizontal flip, vertical flip, rotations by 90/180/270, the two diagonal flips.
D4 = [lambda t: t,
      lambda t: t.flip(3),
      lambda t: t.flip(2),
      lambda t: t.rot90(1, (2, 3)),
      lambda t: t.rot90(2, (2, 3)),
      lambda t: t.rot90(3, (2, 3)),
      lambda t: t.transpose(2, 3),
      lambda t: t.rot90(2, (2, 3)).transpose(2, 3)]


def derm_predict_proba(model, images, size=224, color_constancy=True, tta=1, batch_size=64):
    """uint8 images (n, H, W, 3) -> (n, 7) softmax probabilities, float64, rows summing to 1.

    Each batch is preprocessed with derm_preprocess, and the softmax is averaged over the first
    `tta` views in D4. Eval mode (no dropout / stochastic depth); each image is predicted
    independently. Uses whatever device the model is on.
    """
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            x = derm_preprocess(derm_to_tensor(images[i:i + batch_size], device), size, color_constancy)
            # average the softmax over the TTA views (flipped / rotated copies of the batch)
            p = sum(torch.softmax(model(f(x).contiguous(memory_format=torch.channels_last)).float(), 1)
                    for f in D4[:tta]) / tta
            out.append(p.double().cpu().numpy())
    p = np.concatenate(out) if out else np.zeros((0, len(DERM_CLASSES)))
    return p / p.sum(1, keepdims=True)   # renormalize in float64 so rows sum to 1 exactly


# Settings of the final model, written by the notebook after the grid search on validation:
#   {"final_model": "convnext", "img_size": 224, "color_constancy": true, "tta": 1, ...}
_derm_cfg_path = os.path.join(WEIGHTS, "derm_config.json")
DERM_CONFIG = json.load(open(_derm_cfg_path)) if os.path.exists(_derm_cfg_path) else {}
DERM_FINAL_MODEL = DERM_CONFIG.get("final_model", "convnext")


def _load_derm(name):
    """Return the saved Task 2 model `name` ("derm_lr" or "derm_convnext"), loading it on first use.

    Files in weights/:
      derm_lr.joblib     sklearn Pipeline: StandardScaler -> LogisticRegression (baseline)
      derm_convnext.pt   ConvNeXt-Tiny state_dict (weights_only=True); GPU if available, else CPU
    """
    if name not in _MODELS:
        if name == "derm_lr":
            import joblib
            _MODELS[name] = joblib.load(os.path.join(WEIGHTS, "derm_lr.joblib"))
        elif name == "derm_convnext":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            m = build_convnext(len(DERM_CLASSES), pretrained=False)
            m.load_state_dict(torch.load(os.path.join(WEIGHTS, "derm_convnext.pt"),
                                         map_location=device, weights_only=True))
            _MODELS[name] = m.to(device).to(memory_format=torch.channels_last).eval()
    return _MODELS[name]


def _safe_proba(p):
    """Replace non-finite rows by the uniform distribution and renormalize rows to sum to 1."""
    p = np.asarray(p, dtype=np.float64)
    bad = ~np.isfinite(p).all(1)
    p[bad] = 1.0 / p.shape[1]
    p = np.clip(p, 0, None)
    return p / p.sum(1, keepdims=True)


def predict_derm_lr(images):
    """Baseline: logistic regression on colour/texture features. Returns (n, 7) probabilities."""
    return _safe_proba(_load_derm("derm_lr").predict_proba(derm_color_features(images)))


def predict_derm_convnext(images):
    """Fine-tuned ConvNeXt-Tiny with the TTA and preprocessing in derm_config.json. Returns (n, 7)."""
    return _safe_proba(derm_predict_proba(_load_derm("derm_convnext"), images,
                                          size=DERM_CONFIG.get("img_size", 224),
                                          color_constancy=DERM_CONFIG.get("color_constancy", True),
                                          tta=DERM_CONFIG.get("tta", 1)))


DERM_PREDICTORS = {"lr": predict_derm_lr, "convnext": predict_derm_convnext}


def predict_derm(images):
    """images: uint8 array (n, 224, 224, 3), RGB.
    Returns an array (n, 7) of class probabilities in label order 0 to 6; each row sums to 1.

    Dispatches to the model named in weights/derm_config.json (DERM_FINAL_MODEL)."""
    return DERM_PREDICTORS[DERM_FINAL_MODEL](images)
