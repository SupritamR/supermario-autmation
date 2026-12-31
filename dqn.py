import torch
import torch.nn as nn


class DQN(nn.Module):
    """Convolutional Q-Network mapping stacked game frames to action Q-values."""

    def __init__(self, input_shape, action_dim):
        super().__init__()
        channels, height, width = input_shape

        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute flattened feature size dynamically from input_shape
        with torch.no_grad():
            conv_out_dim = self.conv(torch.zeros(1, channels, height, width)).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(conv_out_dim, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )

    def forward(self, x):
        return self.fc(self.conv(x))
