import torch
import torch.nn as nn

class BaseConvBlock(nn.Module):
    def __init__(self, in_chanels, out_chanels, pool_size, **kwargs):
        super().__init__()
        
        self.conv = nn.Conv2d(in_chanels, out_chanels, **kwargs)
        self.pool = nn.AvgPool2d(pool_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv(x)
        x = self.sigmoid(x)
        x = self.pool(x)
        return x

class LeNet(nn.Module):
    def __init__(self, num_class=10):
        super().__init__()

        self.b1 = BaseConvBlock(1, 6, 2, kernel_size=5, padding=2)

        self.b2 = BaseConvBlock(6, 16, 2, kernel_size=5)

        self.fc1 = nn.Linear(16*5*5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_class)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.b1(x)
        x = self.b2(x)

        x = x.view(x.size(0), -1)

        x = self.sigmoid(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        x = self.fc3(x)
        return x