import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialGraphConv(nn.Module):
    """Learns the physical poses using your Adjacency Matrix."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # A standard 2D convolution to transform the coordinate features
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x, A):
        # x shape: (Batch, Channels, Time, Nodes)
        x = self.conv(x)
        
        # Multiply by the Adjacency Matrix along the Node dimension
        # We use Einstein Summation (einsum) for incredibly fast matrix math
        # 'bctv' = Batch, Channel, Time, Node (v for vertex)
        # 'vw' = Adjacency Matrix (Node to Node)
        x = torch.einsum('bctv,vw->bctw', x, A) 
        return x

class TemporalConv(nn.Module):
    """Learns the motion across the 150 frames over time."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # A 9-frame window sliding across time (Time x 1 Node)
        kernel_size = (9, 1) 
        padding = (4, 0) # Keeps the time dimension stable
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
                              stride=(stride, 1), padding=padding)

    def forward(self, x):
        return self.conv(x)

class STGCN_Block(nn.Module):
    """Combines Spatial and Temporal layers into one block."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.spatial = SpatialGraphConv(in_channels, out_channels)
        self.temporal = TemporalConv(out_channels, out_channels, stride=stride)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, A):
        x = self.spatial(x, A)
        x = self.relu(x)
        
        x = self.temporal(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class ActionClassifier_STGCN(nn.Module):
    """The final Neural Network Model."""
    def __init__(self, num_classes=5, in_channels=3):
        super().__init__()
        
        # Stack of ST-GCN layers
        # Gradually increasing channels to learn more complex patterns
        self.layer1 = STGCN_Block(in_channels, 64, stride=1)
        self.layer2 = STGCN_Block(64, 64, stride=1)
        
        # Stride=2 cuts the 150 frames down to 75 to compress temporal data
        self.layer3 = STGCN_Block(64, 128, stride=2) 
        
        # Final classification head
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x, A):
        # x input shape: (Batch, 3, 150, 33)
        N, C, T, V = x.size()

        # Pass through the network
        x = self.layer1(x, A)
        x = self.layer2(x, A)
        x = self.layer3(x, A)

        # Global Average Pooling (Compresses Time and Nodes into a single summary vector)
        x = F.avg_pool2d(x, x.size()[2:]) # Shape becomes (Batch, 128, 1, 1)
        x = x.view(N, -1) # Flatten to (Batch, 128)

        # Final prediction
        x = self.fc(x)
        return x

if __name__ == "__main__":
    # === TESTING THE ARCHITECTURE ===
    
    # 1. Create fake data perfectly mimicking your DataLoader output
    fake_batch = torch.randn(8, 3, 150, 33) 
    
    # 2. Create a fake Adjacency Matrix mimicking your Graph class
    fake_A = torch.randn(33, 33)
    
    # 3. Initialize the model
    model = ActionClassifier_STGCN(num_classes=5)
    
    # 4. Pass the data through the model
    predictions = model(fake_batch, fake_A)
    
    print("✅ Model Architecture successfully built!")
    print(f"Input Shape: {fake_batch.shape}")
    print(f"Output Shape: {predictions.shape} # (Batch_Size, Num_Classes)")