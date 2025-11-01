"""
HAFF-CNN: Hybrid Attention Feature Fusion CNN
Proposed Enhanced CNN with Hybrid Attention Mechanism and Feature Fusion

Novel Components:
1. Hybrid Attention Module (Channel + Spatial Attention)
2. Multi-level Feature Fusion
3. Advanced Regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    """
    Channel Attention Module
    Focuses on 'what' features are important
    """
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        b, c, _, _ = x.size()
        
        # Average and Max pooling
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        
        # Combine and apply sigmoid
        out = avg_out + max_out
        out = self.sigmoid(out).view(b, c, 1, 1)
        
        return x * out

class SpatialAttention(nn.Module):
    """
    Spatial Attention Module
    Focuses on 'where' important features are located
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Concatenate average and max pooling along channel dimension
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        
        out = self.conv(concat)
        out = self.sigmoid(out)
        
        return x * out

class HybridAttention(nn.Module):
    """
    Hybrid Attention Module combining Channel and Spatial Attention
    """
    def __init__(self, in_channels, reduction=16):
        super(HybridAttention, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention()
        
    def forward(self, x):
        # Apply channel attention first, then spatial attention
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class FeatureFusion(nn.Module):
    """
    Multi-level Feature Fusion Module
    Combines features from different convolutional layers
    """
    def __init__(self, in_channels_list):
        super(FeatureFusion, self).__init__()
        # Use 1x1 convolution to align channel dimensions
        self.convs = nn.ModuleList([
            nn.Conv2d(channels, 256, kernel_size=1) for channels in in_channels_list
        ])
        self.fusion_conv = nn.Conv2d(256 * len(in_channels_list), 256, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(256)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, features):
        # Align and concatenate features
        aligned_features = []
        for i, feature in enumerate(features):
            aligned = self.convs[i](feature)
            # Resize to same spatial dimension (if needed)
            if aligned.size()[2:] != features[0].size()[2:]:
                aligned = F.interpolate(aligned, size=features[0].size()[2:], mode='bilinear', align_corners=False)
            aligned_features.append(aligned)
        
        # Concatenate and fuse
        fused = torch.cat(aligned_features, dim=1)
        fused = self.fusion_conv(fused)
        fused = self.bn(fused)
        fused = self.relu(fused)
        
        return fused

class HAFF_CNN(nn.Module):
    """
    HAFF-CNN: Hybrid Attention Feature Fusion CNN
    
    Proposed Architecture:
    - Three convolutional blocks with Hybrid Attention
    - Multi-level Feature Fusion
    - Enhanced regularization
    """
    
    def __init__(self, num_classes=10):
        super(HAFF_CNN, self).__init__()
        
        # Block 1: Conv + Hybrid Attention
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            HybridAttention(64),
            nn.MaxPool2d(2, 2)
        )
        
        # Block 2: Conv + Hybrid Attention
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            HybridAttention(128),
            nn.MaxPool2d(2, 2)
        )
        
        # Block 3: Conv + Hybrid Attention
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            HybridAttention(256),
            nn.MaxPool2d(2, 2)
        )
        
        # Feature Alignment Convolutions for Fusion
        self.align_conv1 = nn.Conv2d(64, 256, kernel_size=1)
        self.align_conv2 = nn.Conv2d(128, 256, kernel_size=1)
        
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fully connected layers with enhanced regularization
        self.fc1 = nn.Linear(256, 512)
        self.bn_fc = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # Extract features from each block
        x1 = self.conv1(x)  # 32x32 -> 16x16, 64 channels
        x2 = self.conv2(x1)  # 16x16 -> 8x8, 128 channels
        x3 = self.conv3(x2)  # 8x8 -> 4x4, 256 channels
        
        # Feature Fusion - Resize and align x1 and x2 to match x3
        # Resize x1 and x2 to match x3 spatial size (4x4)
        x1_resized = F.interpolate(x1, size=x3.size()[2:], mode='bilinear', align_corners=False)
        x2_resized = F.interpolate(x2, size=x3.size()[2:], mode='bilinear', align_corners=False)
        
        # Align channels to 256 using 1x1 convolutions
        x1_aligned = self.align_conv1(x1_resized)
        x2_aligned = self.align_conv2(x2_resized)
        
        # Weighted fusion: combine multi-level features
        fused = 0.2 * x1_aligned + 0.3 * x2_aligned + 0.5 * x3
        
        # Global Average Pooling
        x = self.global_pool(fused)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.bn_fc(self.fc1(x)))
        x = self.dropout1(x)
        x = self.fc2(x)
        
        return x

    def get_model_size(self):
        """Calculate model size in parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

