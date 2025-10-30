import torch
import torch.nn as nn

class BaseConvBlock(nn.Module):
    def __init__(self, in_chanels, out_chanels, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_chanels, out_chanels, **kwargs)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x

class InceptionBlocks(nn.Module):
    def __init__(self, in_chanels, out_1x1, red_3x3, out_3x3, red_5x5, out_5x5, pool_proj):
        super().__init__()

        self.b1 = BaseConvBlock(in_chanels, out_1x1, kernel_size=1)

        self.b2 = nn.Sequential(
            BaseConvBlock(in_chanels, red_3x3, kernel_size=1),
            BaseConvBlock(red_3x3, out_3x3, kernel_size=3, padding=1),
        )

        self.b3 = nn.Sequential(
            BaseConvBlock(in_chanels, red_5x5, kernel_size=1),
            BaseConvBlock(red_5x5, out_5x5, kernel_size=5, padding=2),
        )

        self.b4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            BaseConvBlock(in_chanels, pool_proj, kernel_size=1),
        )

    def forward(self, x):
        y1 = self.b1(x)
        y2 = self.b2(x)
        y3 = self.b3(x)
        y4 = self.b4(x)

        return torch.cat([y1, y2, y3, y4], dim=1)
    
class GoogleNet(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        #base
        self.conv1 = BaseConvBlock(3, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        self.conv2 = BaseConvBlock(64, 64, kernel_size=1)
        self.conv3 = BaseConvBlock(64, 192, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        #Inception blocks
        self.inception3a = InceptionBlocks(192, 64, 96, 128, 16, 32, 32)
        self.inception3b= InceptionBlocks(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        self.inception4a = InceptionBlocks(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = InceptionBlocks(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = InceptionBlocks(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = InceptionBlocks(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = InceptionBlocks(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        self.inception5a = InceptionBlocks(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = InceptionBlocks(832, 384, 192, 384, 48, 128, 128)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(1024, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool2(x)

        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)

        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.maxpool4(x)

        x = self.inception5a(x)
        x = self.inception5b(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x