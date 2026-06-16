import torch
import torch.nn as nn

class EEGNet(nn.Module):
    def __init__(self, num_channels=59, window_len=400, num_classes=2, dropout_rate=0.5):
        super().__init__()
        
        # F1: Anzahl der zeitlichen Filter
        # D: Depth-Multiplier für die räumliche Faltung (Anzahl der räumlichen Filter pro zeitlichem Filter)
        F1 = 8
        D = 2
        F2 = F1 * D  # 16
        
        # --- Block 1: Zeitliche und Räumliche Filterung ---
        # 1a. Zeitliche Faltung (Länge des Kernels ist die halbe Abtastrate -> 100Hz / 2 = 50)
        self.temporal_conv = nn.Conv2d(1, F1, kernel_size=(1, 50), padding=(0, 25), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        
        # 1b. Räumliche Tiefenfaltung (Depthwise Conv) Verrechnet alle Kanäle exakt für jeden Zeit-Filter
        self.depthwise_conv = nn.Conv2d(
            F1, F2, kernel_size=(num_channels, 1), 
            groups=F1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(F2)
        self.elu1 = nn.ELU()
        
        # 1c. Temporal Pooling, um die Zeitschritte zu reduzieren
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # --- Block 2: Separable Convolution (Kombination aus Zeit & Tiefe) ---
        self.separable_conv = nn.Sequential(
            nn.Conv2d(F2, F2, kernel_size=(1, 16), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout_rate)
        )
        
        # --- Classifier Block ---
        self.flatten = nn.Flatten()
        
        # Automatisierte Feature-Berechnung: Schickt ein Dummy-Signal durch das Netz,
        # um die exakte Output-Form für den linearen Layer dynamisch zu bestimmen.
        with torch.no_grad():
            dummy_x = torch.zeros(1, 1, num_channels, window_len)
            dummy_x = self.temporal_conv(dummy_x)
            dummy_x = self.bn1(dummy_x)
            dummy_x = self.depthwise_conv(dummy_x)
            dummy_x = self.bn2(dummy_x)
            dummy_x = self.elu1(dummy_x)
            dummy_x = self.pool1(dummy_x)
            dummy_x = self.separable_conv(dummy_x)
            flat_features = self.flatten(dummy_x).shape[1]
            
        self.classifier = nn.Linear(flat_features, num_classes)

    def forward(self, x):
        # Input kommt als: [Batch, Kanäle, Zeit] -> z.B. [16, 59, 400]
        # Für das CNN brauchen wir eine zusätzliche Channel-Dimension (1): [Batch, 1, Kanäle, Zeit]
        if x.dim() == 3:
            x = x.unsqueeze(1)
            
        # Block 1
        x = self.temporal_conv(x)
        x = self.bn1(x)
        x = self.depthwise_conv(x)
        x = self.bn2(x)
        x = self.elu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.separable_conv(x)
        
        # Classifier
        x = self.flatten(x)
        out = self.classifier(x)
        return out

if __name__ == "__main__":
    # Test-Lauf mit einem simulierten EEG-Batch (z.B. Batch-Größe 4, 59 Kanäle, 400 Samples)
    mock_input = torch.randn(4, 59, 400)
    model = EEGNet(num_channels=59, window_len=400, num_classes=2)
    output = model(mock_input)
    
    print(f"EEGNet erfolgreich initialisiert!")
    print(f"Input Shape:  {mock_input.shape}")
    print(f"Output Shape: {output.shape} (Sollte [4, 2] sein)")
    
    # Anzahl der Parameter berechnen
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Gesamtanzahl trainierbarer Parameter: {params} <-- Extrem schlank!")