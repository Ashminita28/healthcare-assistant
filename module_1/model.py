"""ANN model to predict heart disease risk."""

import torch.nn as nn


FEATURES = ["male", "age", "cigsPerDay", "sysBP", "diaBP", "BMI", "glucose"]
TARGET = "TenYearCHD"


class RiskANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURES), 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),  
        )

    def forward(self, x):
        return self.layers(x)
