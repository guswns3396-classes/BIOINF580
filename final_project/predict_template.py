"""Rename this file to predict.py and include it in your submission zip.

The grader imports this file, so it must work on its own: no internet, no files outside
this folder, and no code that runs at import time except loading weights.
Predict each sample independently. Do not retrain or compute statistics on the inputs.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Task 1: threshold chosen on PTB-XL fold 9 (validation), then frozen.
ECG_THRESHOLD = 0.5   # replace with your validation threshold


def predict_ecg(signals):
    """signals: float32 array (n, 1000), Lead I, 10 s at 100 Hz, in mV.
    Returns an array (n,) with the probability of atrial fibrillation (values in [0, 1])."""
    # Example pattern: load weights saved during training from weights/
    #   model = load_model(os.path.join(HERE, "weights", "ecg_model.pt"))
    raise NotImplementedError


def predict_derm(images):
    """images: uint8 array (n, 224, 224, 3), RGB.
    Returns an array (n, 7) of class probabilities in label order 0 to 6; each row sums to 1."""
    #   model = load_model(os.path.join(HERE, "weights", "derm_model.pt"))
    raise NotImplementedError
