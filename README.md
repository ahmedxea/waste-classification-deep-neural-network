# Waste Classification Deep Neural Network

A PyTorch implementation of a Multi-Layer Perceptron (MLP) for automated waste classification into four categories: glass, metal, paper, and plastic.

## Overview

This project implements a comprehensive deep learning pipeline for waste classification, including baseline model development, hyperparameter optimization through random search, and performance analysis. The model achieves robust classification performance using a feed-forward neural network architecture with strategic regularization techniques.

## Architecture

**Model Type:** Multi-Layer Perceptron (Fully Connected Deep Neural Network)

**Network Structure:**
- Input Layer: 150,528 features (224×224×3 flattened RGB images)
- Hidden Layer 1: 1024 neurons + Batch Normalization + ReLU + Dropout
- Hidden Layer 2: 512 neurons + Batch Normalization + ReLU + Dropout
- Hidden Layer 3: 256 neurons + Batch Normalization + ReLU + Dropout
- Output Layer: 4 classes (glass, metal, paper, plastic)

**Key Features:**
- Batch normalization for training stability
- Progressive dropout regularization (0.3 → 0.2 → 0.1)
- Label smoothing (α=0.1) to prevent overconfidence
- Gradient clipping (max norm=1.0) for training stability
- Learning rate scheduling with ReduceLROnPlateau
- Early stopping mechanism (patience=5 epochs)

## Dataset

**Structure:**
```
data/
├── train/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   └── plastic/
└── test/
    ├── glass/
    ├── metal/
    ├── paper/
    └── plastic/
```

**Data Augmentation:**
- Random horizontal flip (p=0.3)
- Random rotation (±10 degrees)
- Color jitter (brightness and contrast ±0.1)
- ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

## Training Pipeline

### 1. Baseline Model
Initial training with default hyperparameters (batch_size=32, lr=0.001, dropout=[0.3, 0.2, 0.1]) for 15 epochs to establish performance benchmarks.

### 2. Hyperparameter Optimization
Random search over the following hyperparameter space:
- Learning Rate: [0.01, 0.005, 0.001, 0.0005, 0.0001]
- Batch Size: [16, 32, 64, 128]
- Dropout Rates: 6 configurations ranging from high to low regularization:
  - [0.5, 0.4, 0.3] - High regularization
  - [0.4, 0.3, 0.2] - Medium-high regularization
  - [0.3, 0.2, 0.1] - Medium regularization
  - [0.25, 0.15, 0.1] - Medium-low regularization
  - [0.2, 0.1, 0.05] - Low regularization
  - [0.1, 0.05, 0.05] - Very low regularization

**Random Search Configuration:**
- Number of trials: 6
- Epochs per trial: 8
- Total search space: 120 possible combinations (5 learning rates × 4 batch sizes × 6 dropout configs)
- Selection criterion: Validation F1-score with generalization gap penalty

### 3. Final Training
Extended training (up to 50 epochs) with the best hyperparameters from random search.

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
numpy>=1.24.0
Pillow>=10.0.0
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/waste-classification-dnn.git
cd waste-classification-dnn

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training from Scratch

```python
# Open the notebook
jupyter notebook WasteClassificationDNN.ipynb

# Run all cells sequentially to:
# 1. Load and preprocess data
# 2. Train baseline model
# 3. Perform random search hyperparameter optimization
# 4. Train final optimized model
# 5. Generate performance visualizations
```

### Using Pre-trained Model

```python
import torch
from model import BaselineDNN

# Load trained model
model = BaselineDNN(img_size=224, num_classes=4, 
                   hidden_layers=[1024, 512, 256],
                   dropout_rates=[0.3, 0.2, 0.1],
                   use_batchnorm=True)
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

# Make predictions
# (Preprocessing required as shown in notebook)
```

## Results

The model performance is evaluated using macro F1-score, which provides balanced assessment across all classes regardless of dataset imbalances.

**Metrics Tracked:**
- Training and validation loss curves (with tqdm progress bars)
- Training and validation F1-scores
- Generalization gap (train F1 - validation F1)
- Per-class confusion matrix
- Hyperparameter search progression
- Misclassified images visualization
- Per-class F1 scores and performance analysis

**Key Outputs:**
- `best_model.pth`: Best performing model weights
- `random_search_results.png`: Comprehensive visualization of training curves, random search trials, and confusion matrix
- `misclassified_images.png`: Visual analysis of model errors
- `per_class_performance.png`: Per-class F1 score comparison

## Project Structure

```
waste-classification-dnn/
├── WasteClassificationDNN.ipynb    # Main notebook with complete pipeline
├── best_model.pth                  # Saved model weights
├── data/                           # Dataset directory
│   ├── train/                      # Training images
│   └── test/                       # Test images
└── README.md                       # Project documentation
```

## Technical Details

**Optimizer:** AdamW with weight decay (1e-4) for improved generalization

**Loss Function:** 
- Baseline: Cross-Entropy Loss
- Final training: Label Smoothing Cross-Entropy (smoothing=0.1)

**Training Strategy:**
- Early stopping to prevent overfitting
- Dynamic learning rate reduction on validation plateau
- Gradient clipping to stabilize training
- Stratified random search for efficient hyperparameter tuning

**Evaluation Metrics:**
- Macro F1-Score (primary metric)
- Confusion Matrix for per-class analysis
- Generalization gap monitoring

## Methodology

The project follows a systematic machine learning pipeline:

1. **Baseline Establishment:** Train a simple model with reasonable default hyperparameters to establish performance benchmarks and identify optimization opportunities.

2. **Hyperparameter Optimization:** Use random search to efficiently explore the hyperparameter space, testing diverse configurations to find optimal settings.

3. **Final Model Training:** Train the production model with optimized hyperparameters, using advanced techniques (label smoothing, learning rate scheduling) for maximum performance.

4. **Performance Analysis:** Compare baseline vs optimized model to quantify improvements and validate the optimization process.

## License

This project is available under the MIT License.

## Acknowledgments

Dataset structure follows the standard ImageFolder format compatible with PyTorch's torchvision.datasets module.
