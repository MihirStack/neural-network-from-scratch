
# MNIST Neural Network - Model Evaluation

## 1. Project Overview

This project implements a handwritten digit recognition neural
network from scratch using Python and NumPy.

The model classifies handwritten digits from 0 to 9.

## 2. Model Architecture

- Input layer: 784 neurons
- Hidden layer: 128 neurons
- Hidden activation: ReLU
- Output layer: 10 neurons
- Output activation: Softmax
- Loss function: Cross Entropy
- Optimization: Gradient Descent

## 3. Dataset

Dataset: MNIST

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 x 28
- Number of classes: 10

## 4. Training Configuration

- Epochs: 5
- Batch size: 64
- Learning rate: 0.01
- Weight initialization: He initialization for hidden layer

## 5. Evaluation Results

- Total test images: 10,000
- Correct predictions: 9,172
- Incorrect predictions: 828
- Test accuracy: 91.72%
- Macro precision: 91.64%
- Macro recall: 91.61%
- Macro F1-score: 91.61%

## 6. Classification Analysis

Best performing class:
- Digit 1
- F1-score: 97.15%

Weakest performing class:
- Digit 8
- F1-score: 87.94%

Lowest recall:
- Digit 5
- Recall: 85.99%

## 7. Common Misclassifications

- Actual 5 predicted as 3: 47 times
- Actual 9 predicted as 4: 40 times
- Actual 7 predicted as 9: 35 times
- Actual 2 predicted as 8: 33 times
- Actual 8 predicted as 3: 32 times

## 8. Conclusion

The neural network achieved 91.72% accuracy on the MNIST
test dataset.

The training loss decreased consistently over five epochs.

The confusion matrix identified several commonly confused
digit classes, especially 5 and 3.

Future improvements may include:
- Training for more epochs.
- Hyperparameter tuning.
- Improved image preprocessing.
- Data augmentation.
- Comparing different hidden layer sizes.


## Model Performance

### Original Model vs Improved Model

| Metric | Original | Improved |
|---|---:|---:|
| Epochs | 5 | 8 |
| Learning Rate | 0.01 | 0.01 |
| Test Accuracy | 91.72% | 92.39% |
| Macro F1-score | 91.61% | 92.28% |
| Correct Predictions | 9,172 | 9,239 |
| Incorrect Predictions | 828 | 761 |

### Improvement

- Accuracy improved by 0.67 percentage points.
- 67 additional correct predictions.
- Macro F1-score improved from 91.61% to 92.28%.

The improved model was selected using validation performance
and evaluated separately on the MNIST test dataset.

![Model Comparison](outputs/model_comparison.png)