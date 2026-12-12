"""Rename this file to predict.py and include it in your submission zip.

The grader imports this file, so it must work on its own: no internet, no files outside
this folder, and no code that runs at import time except loading weights.
Predict each sample independently. Do not retrain or compute statistics on the inputs.

Task 1 pipeline (identical at training and inference time; the notebook imports these functions):
  1. clean_signal      NaN/inf repair, zero-phase Butterworth band-pass 0.5-40 Hz
  2. robust_scale      per-record median/IQR scaling, clipped (removes device gain differences;
                       uses only the record itself, never statistics across inputs)
  3. detect_r_peaks    polarity-invariant energy-envelope QRS detector
  4. extract_features  RR-irregularity, atrial-activity (P-wave / f-wave), spectral and
                       fractal-dimension (Higuchi, Katz) features
  5. model             logistic regression (baseline) or XGBoost on the features
Neural network path: preprocess_batch (steps 1-2, vectorized) -> ECGResNet (1D residual CNN)
on the waveform itself. "ens" averages the XGBoost and CNN probabilities.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")

FS = 100  # Hz

# ---------------------------------------------------------------------------
# 1-2. Preprocessing
# ---------------------------------------------------------------------------
_SOS = butter(3, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")


def clean_signal(x):
    """Repair non-finite samples, remove baseline wander and high-frequency noise."""
    x = np.asarray(x, dtype=np.float64).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    x = x - np.median(x)
    return sosfiltfilt(_SOS, x)


def robust_scale(x, clip=20.0):
    """Per-record median/IQR scaling, clipped to +-clip."""
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    iqr = q75 - q25
    if iqr < 1e-6:
        iqr = np.std(x) + 1e-6
    return np.clip((x - q50) / iqr, -clip, clip)


def preprocess_batch(signals, clip=20.0):
    """Vectorized clean_signal + robust_scale: (n, L) raw mV -> (n, L) float32.
    Each row is still processed on its own (no statistics shared across records)."""
    x = np.asarray(signals, dtype=np.float64).reshape(len(signals), -1).copy()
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

    Uses the squared derivative (polarity invariant), a 120 ms moving-window integration,
    and a refractory period of 250 ms (max 240 bpm). Each detection is then moved to the
    largest |amplitude| within +-60 ms.
    """
    d = np.diff(x, prepend=x[0])
    env = np.convolve(d ** 2, np.ones(12) / 12, mode="same")
    ref = np.percentile(env, 99)
    if ref <= 0:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(env, height=0.25 * ref, distance=int(0.25 * FS))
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
    drr = np.diff(rr)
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
    sd1 = np.std(drr) / np.sqrt(2)
    sd2 = np.sqrt(max(2 * rr.var() - sd1 ** 2, 0.0))
    f["poincare_sd1"] = sd1 / m
    f["poincare_sd2"] = sd2 / m
    f["poincare_ratio"] = sd1 / (sd2 + 1e-6)
    # entropy of normalized RR histogram (16 bins over +-50% of mean RR)
    h, _ = np.histogram(rr / m, bins=16, range=(0.5, 1.5))
    p = h[h > 0] / h.sum()
    f["rr_hist_entropy"] = float(-(p * np.log2(p)).sum())
    # turning points: random series -> ~2/3 of interior points
    if len(rr) >= 3:
        tp = np.sum((rr[1:-1] - rr[:-2]) * (rr[1:-1] - rr[2:]) > 0)
        f["rr_turning_ratio"] = tp / (len(rr) - 2)
    f["rr_sampen"] = _sample_entropy(rr / m, m=1, r=0.1)
    return f


def _sample_entropy(x, m=1, r=0.1):
    n = len(x)
    if n < m + 2:
        return np.nan

    def count(k):
        t = np.array([x[i:i + k] for i in range(n - k)])
        d = np.max(np.abs(t[:, None, :] - t[None, :, :]), axis=2)
        return (np.sum(d <= r) - len(t)) / 2

    b, a = count(m), count(m + 1)
    if a == 0 or b == 0:
        return np.log(n - m) if b > 0 else np.nan  # undefined -> treat as highly irregular
    return float(-np.log(a / b))


def _beat_features(x, peaks):
    """Morphology / atrial-activity features from beat-aligned segments."""
    keys = ["qrs_corr_mean", "qrs_corr_min", "p_corr_mean", "p_energy_ratio",
            "resid_fwave_ratio", "resid_rel_power", "resid_higuchi_fd"]
    pre, post = int(0.30 * FS), int(0.40 * FS)
    peaks = peaks[(peaks - pre >= 0) & (peaks + post < len(x))]
    if len(peaks) < 3:
        return {k: np.nan for k in keys}
    beats = np.stack([x[p - pre:p + post] for p in peaks])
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
    resid = x.copy()
    for p, b in zip(peaks, beats):
        resid[p - pre:p + post] = b - tmpl
    fr, pr = welch(resid, fs=FS, nperseg=min(256, len(resid)))
    tot = np.trapezoid(pr, fr) + 1e-12
    band = (fr >= 4) & (fr <= 9)
    f["resid_fwave_ratio"] = float(np.trapezoid(pr[band], fr[band]) / tot)
    f["resid_rel_power"] = float(np.var(resid) / (np.var(x) + 1e-12))
    # complexity of the atrial residual: fibrillatory waves are more irregular than an isoelectric baseline
    f["resid_higuchi_fd"] = higuchi_fd(resid)
    return f


def higuchi_fd(x, kmax=10):
    """Higuchi fractal dimension (1 = smooth line, 2 = space-filling noise)."""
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
            norm = (n - 1) / ((len(idx) - 1) * k)
            lm.append(np.abs(np.diff(x[idx])).sum() * norm / k)
        lk.append(np.mean(lm))
    lk = np.asarray(lk)
    if np.any(lk <= 0):
        return np.nan
    slope = np.polyfit(np.log(1.0 / ks), np.log(lk), 1)[0]
    return float(slope)


def katz_fd(x):
    """Katz fractal dimension of the waveform."""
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
    sa, sb = a.std(), b.std()
    if sa < 1e-8 or sb < 1e-8:
        return np.nan
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def _spectral_features(x):
    fr, p = welch(x, fs=FS, nperseg=256)
    tot = np.trapezoid(p, fr) + 1e-12
    f = {}
    for lo, hi in [(0.5, 3), (3, 4), (4, 9), (9, 15), (15, 40)]:
        b = (fr >= lo) & (fr < hi)
        f[f"psd_{lo}_{hi}"] = float(np.trapezoid(p[b], fr[b]) / tot)
    pn = p / (p.sum() + 1e-12)
    pn = pn[pn > 0]
    f["spectral_entropy"] = float(-(pn * np.log2(pn)).sum() / np.log2(len(p)))
    f["zero_cross_rate"] = float(np.mean(np.diff(np.sign(x)) != 0))
    f["higuchi_fd"] = higuchi_fd(x)
    f["katz_fd"] = katz_fd(x)
    return f


def extract_features(signal):
    """Feature dict for one raw Lead I record (1000 samples, mV)."""
    x = robust_scale(clean_signal(signal))
    peaks = detect_r_peaks(x)
    return {**_rr_features(peaks), **_beat_features(x, peaks), **_spectral_features(x)}


FEATURE_NAMES = list(extract_features(np.sin(np.linspace(0, 60, 1000)) ** 15).keys())


def extract_features_batch(signals):
    """(n, 1000) -> (n, n_features) float32 matrix; NaN marks undefined features."""
    signals = np.asarray(signals, dtype=np.float32).reshape(len(signals), -1)
    rows = [extract_features(s) for s in signals]
    return np.array([[r[k] for k in FEATURE_NAMES] for r in rows], dtype=np.float32)


# ---------------------------------------------------------------------------
# Neural network: 1D ResNet on the preprocessed waveform
# ---------------------------------------------------------------------------
class _ResBlock(nn.Module):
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
    global average + max pooling make the output independent of where beats fall."""

    def __init__(self, widths=(16, 32, 64, 64, 128), p_drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, widths[0], 11, stride=2, padding=5, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(*[_ResBlock(a, b, stride=2)
                                      for a, b in zip(widths[:-1], widths[1:])])
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(2 * widths[-1], 1))

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


def cnn_predict_proba(model, x_pre, batch_size=512):
    """x_pre: preprocessed (n, L) array -> (n,) probabilities."""
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_pre), batch_size):
            xb = torch.as_tensor(x_pre[i:i + batch_size], dtype=torch.float32)[:, None].to(device)
            out.append(torch.sigmoid(model(xb)).squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------------------
# 5. Models (weights saved by the notebook into weights/)
# ---------------------------------------------------------------------------
_MODELS = {}


def _load(name):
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
    """Mean of XGBoost and CNN probabilities."""
    return (predict_ecg_xgb(signals) + predict_ecg_cnn(signals)) / 2


ECG_PREDICTORS = {"lr": predict_ecg_lr, "xgb": predict_ecg_xgb,
                  "cnn": predict_ecg_cnn, "ens": predict_ecg_ens}

# Final model and thresholds are chosen on fold 9 and written to weights/ecg_config.json
# by the notebook. Defaults apply only before training.
_cfg_path = os.path.join(WEIGHTS, "ecg_config.json")
_cfg = json.load(open(_cfg_path)) if os.path.exists(_cfg_path) else {}
ECG_FINAL_MODEL = _cfg.get("final_model", "xgb")
ECG_THRESHOLDS = _cfg.get("thresholds", {})

# Task 1: threshold chosen on PTB-XL fold 9 (validation), then frozen.
ECG_THRESHOLD = float(ECG_THRESHOLDS.get(ECG_FINAL_MODEL, 0.5))


def predict_ecg(signals):
    """signals: float32 array (n, 1000), Lead I, 10 s at 100 Hz, in mV.
    Returns an array (n,) with the probability of atrial fibrillation (values in [0, 1])."""
    return ECG_PREDICTORS[ECG_FINAL_MODEL](signals)


def predict_derm(images):
    """images: uint8 array (n, 224, 224, 3), RGB.
    Returns an array (n, 7) of class probabilities in label order 0 to 6; each row sums to 1."""
    #   model = load_model(os.path.join(HERE, "weights", "derm_model.pt"))
    raise NotImplementedError
