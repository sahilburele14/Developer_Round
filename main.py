"""
Main script for Enhanced CNN Research Project
HAFF-CNN: Hybrid Attention Feature Fusion CNN

Author: [Your Name]
Date: [Current Date]
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision import datasets
import time
import json
from pathlib import Path

from src.models.baseline_cnn import BaselineCNN
from src.models.haff_cnn import HAFF_CNN
from src.training.trainer import Trainer
from src.evaluation.evaluator import Evaluator
from src.utils.logger import setup_logger

def get_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Enhanced CNN for Image Classification')
    parser.add_argument('--model', type=str, default='haff-cnn', 
                       choices=['baseline', 'haff-cnn'],
                       help='Model architecture to train')
    parser.add_argument('--dataset', type=str, default='cifar10',
                       choices=['cifar10', 'cifar100', 'fashion-mnist'],
                       help='Dataset to use')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--save_dir', type=str, default='results/models',
                       help='Directory to save models')
    return parser.parse_args()

def get_data_loaders(dataset_name, batch_size):
    """Load and prepare datasets"""
    # Data augmentation transforms
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    # Load dataset
    if dataset_name == 'cifar10':
        train_dataset = datasets.CIFAR10(
            root='data/raw', train=True, download=True, transform=train_transform
        )
        test_dataset = datasets.CIFAR10(
            root='data/raw', train=False, download=True, transform=test_transform
        )
        num_classes = 10
    elif dataset_name == 'cifar100':
        train_dataset = datasets.CIFAR100(
            root='data/raw', train=True, download=True, transform=train_transform
        )
        test_dataset = datasets.CIFAR100(
            root='data/raw', train=False, download=True, transform=test_transform
        )
        num_classes = 100
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    return train_loader, test_loader, num_classes

def main():
    """Main training and evaluation pipeline"""
    args = get_args()
    
    # Setup logging
    logger = setup_logger('research_project')
    logger.info(f"Starting experiment: Model={args.model}, Dataset={args.dataset}")
    
    # Create save directory
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data
    logger.info("Loading datasets...")
    train_loader, test_loader, num_classes = get_data_loaders(args.dataset, args.batch_size)
    logger.info(f"Dataset loaded: {len(train_loader.dataset)} training samples, {len(test_loader.dataset)} test samples")
    
    # Initialize model
    logger.info(f"Initializing {args.model} model...")
    if args.model == 'baseline':
        model = BaselineCNN(num_classes=num_classes)
    elif args.model == 'haff-cnn':
        model = HAFF_CNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    model = model.to(args.device)
    logger.info(f"Model initialized on {args.device}")
    
    # Setup optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    criterion = nn.CrossEntropyLoss()
    
    # Train model
    logger.info("Starting training...")
    trainer = Trainer(model, train_loader, optimizer, criterion, args.device, logger)
    start_time = time.time()
    
    history = trainer.train(args.epochs, scheduler)
    
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.2f} seconds")
    
    # Evaluate model
    logger.info("Evaluating model...")
    evaluator = Evaluator(model, test_loader, args.device, logger)
    results = evaluator.evaluate()
    
    # Save results
    results['training_time'] = training_time
    results['model'] = args.model
    results['dataset'] = args.dataset
    results['epochs'] = args.epochs
    
    save_path = Path(args.save_dir) / f"{args.model}_{args.dataset}_results.json"
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to {save_path}")
    logger.info(f"Final Test Accuracy: {results['accuracy']:.4f}")
    
    # Save model
    model_path = Path(args.save_dir) / f"{args.model}_{args.dataset}.pth"
    torch.save(model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")

if __name__ == '__main__':
    main()

