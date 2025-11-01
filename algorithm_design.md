# Proposed Algorithm: HAFF-CNN

## Algorithm Name
**HAFF-CNN**: Hybrid Attention Feature Fusion Convolutional Neural Network

## 1. Algorithm Overview

HAFF-CNN is an enhanced CNN architecture that incorporates:
- Hybrid Attention Mechanism (Channel + Spatial Attention)
- Multi-level Feature Fusion
- Advanced Regularization Techniques

## 2. Algorithm Steps

### Step 1: Input Preprocessing
```
Input: Raw Image I (32×32×3)
1. Apply data augmentation:
   - Random horizontal flip
   - Random crop with padding
   - Color jitter
2. Normalize pixel values
Output: Preprocessed Image I'
```

### Step 2: Feature Extraction with Hybrid Attention
```
For each convolutional block i ∈ {1, 2, 3}:
  1. Apply 3×3 convolution: F_i = Conv2D(F_{i-1})
  2. Apply batch normalization: F_i = BN(F_i)
  3. Apply ReLU activation: F_i = ReLU(F_i)
  4. Apply Hybrid Attention:
     a. Channel Attention: F_i = CA(F_i)
     b. Spatial Attention: F_i = SA(F_i)
  5. Apply max pooling: F_i = MaxPool(F_i)
```

### Step 3: Multi-level Feature Fusion
```
1. Resize feature maps to same spatial dimension
2. Align channel dimensions using 1×1 convolutions
3. Apply weighted fusion:
   F_fused = α·F_1 + β·F_2 + γ·F_3
   where α=0.2, β=0.3, γ=0.5
```

### Step 4: Classification
```
1. Apply Global Average Pooling: G = GAP(F_fused)
2. Flatten features: G_flat = Flatten(G)
3. Fully Connected Layer 1: FC1 = ReLU(BN(FC1(G_flat)))
4. Apply Dropout: FC1 = Dropout(FC1)
5. Fully Connected Layer 2: Output = FC2(FC1)
```

### Step 5: Loss Computation and Optimization
```
1. Compute Cross-Entropy Loss: L = CE(Output, Labels)
2. Backpropagation
3. Update weights using Adam optimizer
4. Learning rate scheduling
```

## 3. Architecture Diagram

```
Input (32×32×3)
    ↓
[Conv Block 1: 64 filters]
    ↓ [Hybrid Attention]
    ↓
[Conv Block 2: 128 filters]
    ↓ [Hybrid Attention]
    ↓
[Conv Block 3: 256 filters]
    ↓ [Hybrid Attention]
    ↓
[Feature Fusion Module]
    ↓
[Global Average Pooling]
    ↓
[FC: 512] → [Dropout] → [FC: num_classes]
    ↓
Output (num_classes)
```

## 4. Hybrid Attention Mechanism

### Channel Attention (CA):
```
CA(F) = σ(MLP(AvgPool(F)) + MLP(MaxPool(F))) ⊙ F
```

### Spatial Attention (SA):
```
SA(F) = σ(Conv([AvgPool(F); MaxPool(F)])) ⊙ F
```

### Hybrid Attention (HA):
```
HA(F) = SA(CA(F))
```

## 5. Mathematical Formulation

### Forward Pass:
```
y = f_θ(x)
where:
  θ = {W_conv, W_attn, W_fc} - model parameters
  x - input image
  y - class probabilities
```

### Loss Function:
```
L(θ) = -Σ log P(y_i | x_i; θ) + λ·||θ||²
where:
  λ - regularization parameter
  ||θ||² - L2 regularization
```

## 6. Complexity Analysis

### Time Complexity:
- Forward Pass: O(n·k²·c²) where n=input size, k=kernel size, c=channels
- Training: O(E·B·T_f) where E=epochs, B=batches, T_f=forward time

### Space Complexity:
- Model Parameters: O(Σ c_i²·k² + Σ f_i·f_{i+1})
- Memory: O(B·n·c) for batch processing

## 7. Key Innovations

1. **Hybrid Attention**: Combines channel and spatial attention for better feature focus
2. **Multi-level Fusion**: Preserves information from different abstraction levels
3. **Weighted Fusion**: Learned weighting scheme for optimal feature combination
4. **Enhanced Regularization**: Multiple dropout layers and batch normalization

## 8. Advantages

- Better feature representation through attention
- Improved accuracy on benchmark datasets
- Efficient parameter usage
- Interpretable attention maps

