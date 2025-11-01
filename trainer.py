"""
Training Module for CNN Models
Handles model training with logging and checkpointing
"""

import torch
import torch.nn as nn
from tqdm import tqdm
import time

class Trainer:
    """Trainer class for model training"""
    
    def __init__(self, model, train_loader, optimizer, criterion, device, logger):
        self.model = model
        self.train_loader = train_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.logger = logger
        
    def train(self, epochs, scheduler=None):
        """Train the model for specified epochs"""
        history = {
            'train_loss': [],
            'train_acc': [],
            'lr': []
        }
        
        self.model.train()
        
        for epoch in range(epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            
            for batch_idx, (data, targets) in enumerate(progress_bar):
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                # Statistics
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
            
            # Calculate epoch metrics
            epoch_loss = running_loss / len(self.train_loader)
            epoch_acc = 100. * correct / total
            
            # Update learning rate
            if scheduler:
                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            
            # Log and store history
            history['train_loss'].append(epoch_loss)
            history['train_acc'].append(epoch_acc)
            history['lr'].append(current_lr)
            
            self.logger.info(
                f'Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, '
                f'Acc: {epoch_acc:.2f}%, LR: {current_lr:.6f}'
            )
        
        return history

