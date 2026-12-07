"""load the trained ANN and predict risk for one patient."""

from pathlib import Path

import joblib
import pandas as pd
import torch

from module_1.model import FEATURES, RiskANN

SAVED = Path(__file__).parent / "saved"


def load_model():
    model = RiskANN()
    model.load_state_dict(torch.load(SAVED / "risk_ann.pt"))
    model.eval()
    preprocessing = joblib.load(SAVED / "preprocessing.joblib")
    return model, preprocessing


def predict_risk(patient, model, preprocessing):
    """Returns the risk 0 to 1 and true if it is above the threshold"""
    row = pd.DataFrame([patient])[FEATURES]
    scaled = preprocessing["scaler"].transform(row)
    x = torch.tensor(scaled, dtype=torch.float32)

    with torch.no_grad():
        risk = torch.sigmoid(model(x)).item()

    return risk, risk >= preprocessing["threshold"]
