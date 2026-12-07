"""Find the trend and predict future glucose readings."""

from pathlib import Path

import numpy as np
import torch

from module_3.model import WINDOW, GlucoseLSTM

SAVED = Path(__file__).parent / "saved"


def load_model():
    checkpoint = torch.load(SAVED / "glucose_lstm.pt")
    model = GlucoseLSTM()
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    return model, checkpoint["std"]


def forecast(readings, model, std, days=7):
    """Predict one day at a time, feeding each prediction back into the model.
    The model predicts the difference from the person's own average of the last 14 days.
    """
    values = list(readings)

    for _ in range(days):
        window = np.array(values[-WINDOW:])
        average = window.mean()
        x = torch.tensor((window - average) / std, dtype=torch.float32).view(1, WINDOW, 1)
        with torch.no_grad():
            values.append(average + model(x).item() * std)

    return values[-days:]


def find_trend(readings):
    """Returns a label and the change in mg/dL per day."""
    (slope, _), covariance = np.polyfit(range(len(readings)), readings, deg=1, cov=True)
    uncertainty = 2 * np.sqrt(covariance[0, 0])
    if abs(slope) <= max(0.1, uncertainty):
        return "Stable", slope
    return ("Rising" if slope > 0 else "Falling"), slope
