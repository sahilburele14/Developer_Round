"""
Evaluation Module for CNN Models
Computes various metrics and performance indicators
"""

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import numpy as np
import time

class Evaluator:
    """Evaluator class for model evaluation"""
    
    def __init__(self, model, test_loader, device, logger):
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.logger = logger
        
    def evaluate(self):
        """Evaluate model performance"""
        self.model.eval()
        
        all_preds = []
        all_targets = []
        total_inference_time = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, targets in self.test_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Measure inference time
                start_time = time.time()
                outputs = self.model(data)
                inference_time = time.time() - start_time
                
                total_inference_time += inference_time
                total_samples += data.size(0)
                
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_preds, average='weighted', zero_division=0
        )
        
        cm = confusion_matrix(all_targets, all_preds)
        
        # Calculate inference time per sample
        avg_inference_time = total_inference_time / total_samples
        
        # Model size
        model_size = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        results = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': cm.tolist(),
            'avg_inference_time': avg_inference_time,
            'model_size': model_size,
            'total_params': model_size
        }
        
        self.logger.info(f"Evaluation Results:")
        self.logger.info(f"  Accuracy: {accuracy:.4f}")
        self.logger.info(f"  Precision: {precision:.4f}")
        self.logger.info(f"  Recall: {recall:.4f}")
        self.logger.info(f"  F1-Score: {f1:.4f}")
        self.logger.info(f"  Avg Inference Time: {avg_inference_time*1000:.2f} ms")
        self.logger.info(f"  Model Size: {model_size:,} parameters")
        
        return results

