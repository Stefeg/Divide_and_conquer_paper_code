"""The LSTM that labels every site of a trajectory."""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """An LSTM over the sites of a trajectory, followed by a linear layer giving per-site class scores.

    Each trajectory in a batch is run separately on its unpadded sites, so padding never enters the
    recurrent state. The output is re-padded with zeros to the batch's length.
    """

    def __init__(self, input_size, hidden_size, output_size, num_layers, dropout=0, bidirectional=False):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, dropout=dropout,
                            bidirectional=bidirectional, batch_first=True)
        self.fc = nn.Linear(hidden_size * 2 if bidirectional else hidden_size, output_size)

    def zero_hidden_states(self, x):
        num_directions = 2 if self.lstm.bidirectional else 1
        shape = (self.lstm.num_layers * num_directions, x.size(0), self.lstm.hidden_size)
        return torch.zeros(shape).to(x.device), torch.zeros(shape).to(x.device)

    def forward(self, x, mask):
        """
        Args:
            x: (batch_size, seq_length, input_size) features.
            mask: (batch_size, seq_length), 1 for real sites and 0 for padding.

        Returns:
            (batch_size, seq_length, num_classes) scores, zero at padded sites.
        """
        output = torch.zeros(x.shape[0], x.shape[1], self.fc.out_features).to(x.device)
        for i in range(x.shape[0]):
            seq = x[i][mask[i] == 1].unsqueeze(0)
            h0, c0 = self.zero_hidden_states(seq)
            out, _ = self.lstm(seq, (h0, c0))
            out = self.fc(out)
            padding_size = x.shape[1] - out.shape[1]
            out = torch.cat([out, torch.zeros(out.shape[0], padding_size, out.shape[2]).to(out.device)], dim=1)
            output[i] = out
        return output
