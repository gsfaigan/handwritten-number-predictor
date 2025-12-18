# MNIST Digit Recognition

A PyTorch-based neural network for recognizing handwritten digits with an interactive drawing interface.

## Features

- 4-layer fully connected neural network trained on MNIST dataset
- Achieves high accuracy on digit classification
- Interactive Pygame interface for drawing and testing predictions
- Automatic model saving and loading

## Requirements

- Python 3.x
- PyTorch
- torchvision
- pygame
- numpy
- opencv-python (cv2)

## Installation

```bash
pip install torch torchvision pygame numpy opencv-python
```

## Usage

Run the application:

```bash
python digits.py
```

The first run will train the model (may take a few minutes). Subsequent runs will load the saved model.

## How to Use the Drawing Interface

1. Draw a digit with your mouse in the pygame window
2. Release the mouse button to get a prediction
3. Press 'c' to clear the canvas and draw again

## Model Architecture

- Input Layer: 784 neurons (28x28 flattened image)
- Hidden Layer 1: 128 neurons (ReLU activation)
- Hidden Layer 2: 128 neurons (ReLU activation)
- Hidden Layer 3: 128 neurons (ReLU activation)
- Output Layer: 10 neurons (one per digit)

Training uses:
- Adam optimizer
- Cross-entropy loss
- 20 epochs
- Batch size of 64
