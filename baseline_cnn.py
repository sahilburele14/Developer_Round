"""
Baseline CNN Model for Image Classification
Standard Convolutional Neural Network architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineCNN(nn.Module):
    """
    Baseline Convolutional Neural Network
    
    Architecture:
    - Conv Block 1: Conv2d -> BatchNorm -> ReLU -> MaxPool
    - Conv Block 2: Conv2d -> BatchNorm -> ReLU -> MaxPool
    - Conv Block 3: Conv2d -> BatchNorm -> ReLU -> MaxPool
    - Fully Connected Layers: FC -> Dropout -> FC -> Output
    """
    
    def __init__(self, num_classes=10):
        super(BaselineCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # Convolutional layers
        x = self.conv1(x)  # 32x32 -> 16x16
        x = self.conv2(x)   # 16x16 -> 8x8
        x = self.conv3(x)   # 8x8 -> 4x4
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

    def get_model_size(self):
        """Calculate model size in parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

