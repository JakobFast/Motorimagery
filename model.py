import torch
import torch.nn as nn

class EEGNet(nn.Module):
    def __init__(self, n_channels=3, n_samples=400, n_classes=2, F1=8, D=2, dropout_rate=0.25):
        super(EEGNet, self).__init__()
        self.F2 = F1 * D
        
        # Block 1: Zeitliche & Räumliche Faltung
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 50), padding=(0, 25), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, self.F2, kernel_size=(n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout_rate)
        )
        
        # Block 2: Separable Convolution
        self.block2 = nn.Sequential(
            nn.Conv2d(self.F2, self.F2, kernel_size=(1, 16), padding=(0, 8), groups=self.F2, bias=False),
            nn.Conv2d(self.F2, self.F2, kernel_size=(1, 1)),
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout_rate)
        )
        
        # Berechnet die Feature-Größe für den Classifier dynamisch
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, n_channels, n_samples)
            dummy_out = self.block2(self.block1(dummy_input))
            self.flat_features = dummy_out.view(1, -1).size(1)
            
        self.classifier = nn.Linear(self.flat_features, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1) # [Batch, 1, Kanäle, Zeit]
        x = self.block1(x)
        x = self.block2(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
