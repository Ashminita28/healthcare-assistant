"""LSTM model that predicts the next glucose reading."""

import torch.nn as nn

WINDOW = 14  

class GlucoseLSTM(nn.Module):

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        all_steps, _ = self.lstm(x)
        return self.output(all_steps[:, -1])  
