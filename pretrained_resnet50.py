import torch 
import torch.nn as nn
from transformers import ResNetModel

class PretrainedResnet(nn.Module):
    def __init__(self, num_classes=21, dropout=0.3):
        super().__init__()

        self.backbone = ResNetModel.from_pretrained("microsoft/resnet-50")
        hidden_size = self.backbone.config.hidden_sizes[-1]

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, x):
        outputs = self.backbone(x)
        pooled = outputs.pooler_output
        pooled = pooled.squeeze(-1).squeeze(-1)  # (B, 2048)
        logits = self.classifier(pooled)
        return logits