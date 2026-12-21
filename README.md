# Handwritten Digit Recognition — Neural Network from Scratch

A handwritten digit recognition project built from scratch using **Python and NumPy**, without TensorFlow, PyTorch, Keras or Scikit-learn for the neural network implementation.

The model learns to recognize handwritten digits from 0 to 9 using the MNIST dataset.

## Project Highlights

- Neural network implemented from scratch using NumPy.
- Forward propagation and backpropagation.
- ReLU and Softmax activation functions.
- Cross-entropy loss and gradient descent.
- Mini-batch training on MNIST.
- Model evaluation using accuracy, precision, recall and F1-score.
- Confusion matrix and prediction visualizations.
- Hyperparameter experiments and model comparison.
- Prediction of external handwritten digit images.
- Automated tests using pytest.

## Model Performance

The improved model achieved **92.39% test accuracy** on 10,000 MNIST test images.

| Metric | Original model | Improved model |
|---|---:|---:|
| Training epochs | 5 | 8 |
| Learning rate | 0.01 | 0.01 |
| Test accuracy | 91.72% | **92.39%** |
| Macro F1-score | 91.61% | **92.28%** |
| Correct predictions | 9,172 | **9,239** |
| Incorrect predictions | 828 | **761** |

The improved model achieved 0.67 percentage points higher test accuracy.

## Neural Network Architecture

The network contains three layers:

```text
Input Layer          Hidden Layer          Output Layer

784 neurons    →     128 neurons     →     10 neurons
                     ReLU activation       Softmax activation
```

- Input: 28 × 28 grayscale image (784 pixels).
- Hidden layer: 128 neurons.
- Output: 10 classes representing digits 0–9.
- Loss: Cross-entropy.
- Optimization: Mini-batch gradient descent.
- Hidden-layer initialization: He initialization.

## Technologies Used

- Python
- NumPy
- Matplotlib
- Pillow
- Pytest

## Project Structure

```text
NEURAL_NETWORK/
│
├── data/
│   └── MNIST dataset files (downloaded automatically)
│
├── models/
│   ├── mnist_model.npz
│   ├── mnist_model_baseline.npz
│   └── mnist_model_best.npz
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── experiment_comparison.png
│   ├── handwritten_prediction.png
│   ├── mnist_samples.png
│   ├── model_comparison.png
│   ├── prediction_examples.png
│   ├── relu_activation.png
│   ├── training_accuracy.png
│   └── training_loss.png
│
├── sample_images/
│   ├── digit_3.png
│   ├── digit_7.png
│   └── digit_9.png
│
├── src/
│   ├── activations.py
│   ├── activation_visualization.py
│   ├── backpropagation.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── evaluate_best_model.py
│   ├── evaluation_visualization.py
│   ├── forward_propagation.py
│   ├── image_preprocessing.py
│   ├── losses.py
│   ├── metrics.py
│   ├── neural_network.py
│   ├── predict.py
│   ├── prediction_visualization.py
│   ├── train.py
│   ├── train_experiments.py
│   └── training_visualization.py
│
├── tests/
│   ├── test_activations.py
│   ├── test_backpropagation.py
│   ├── test_data_loader.py
│   ├── test_experiments.py
│   ├── test_forward_propagation.py
│   ├── test_image_preprocessing.py
│   ├── test_metrics.py
│   └── test_mnist_dataset.py
│
├── .gitignore
├── config.py
├── pytest.ini
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd NEURAL_NETWORK
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the HTTPS URL of your GitHub repository.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run automated tests

```bash
python -m pytest -v
```

The project currently contains 54 automated tests.

## How to Run the Project

Run all commands from the project root directory with the virtual environment activated.

### 1. Train the original neural network

```bash
python -m src.train
```

This trains the neural network using the configuration in `config.py` and saves the trained model.

### 2. Evaluate the original model

```bash
python -m src.evaluate
```

This calculates test accuracy, precision, recall, F1-score and the confusion matrix.

### 3. Generate evaluation visualizations

```bash
python -m src.evaluation_visualization
```

Generates the confusion matrix and correct/incorrect prediction examples.

### 4. Generate training visualizations

```bash
python -m src.training_visualization
```

Generates training loss and accuracy graphs from the saved training history.

### 5. Run hyperparameter experiments

```bash
python -m src.train_experiments
```

Compares different learning rates and epoch configurations using a training and validation split.

### 6. Compare the original and improved models

```bash
python -m src.evaluate_best_model
```

Evaluates both saved models on the same MNIST test dataset and generates a comparison chart.

### 7. Predict an external handwritten digit

Run:

```bash
python -m src.predict
```

Enter an image path when prompted, for example:

```text
sample_images/digit_7.png
```

Alternatively, run the visual prediction interface directly:

```bash
python -m src.prediction_visualization sample_images/digit_7.png
```

The image should be a handwritten digit saved in PNG or another image format supported by Pillow.

The preprocessing pipeline converts the image to grayscale, detects the digit, adjusts its alignment, resizes it to 28 × 28 and normalizes its pixel values.

## Dataset

This project uses the MNIST handwritten digit dataset.

- 60,000 training images.
- 10,000 test images.
- Image dimensions: 28 × 28 pixels.
- 10 digit classes: 0–9.

The dataset is downloaded automatically by the data loader when required. An internet connection is needed for the initial download.

The dataset files are stored locally in the `data/` directory and should not be committed to GitHub.

## Visual Results

### Training Loss

![Training Loss](outputs/training_loss.png)

### Training Accuracy

![Training Accuracy](outputs/training_accuracy.png)

### Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

### Prediction Examples

![Prediction Examples](outputs/prediction_examples.png)

### Hyperparameter Experiment Comparison

![Experiment Comparison](outputs/experiment_comparison.png)

### Original vs Improved Model

![Model Comparison](outputs/model_comparison.png)

## Testing

Run the complete test suite:

```bash
python -m pytest -v
```

Run an individual test module:

```bash
python -m pytest tests/test_activations.py -v
```

The tests cover activation functions, forward propagation, backpropagation, gradient updates, data loading, image preprocessing, evaluation metrics and experiment utilities.

## Important Notes

- The core neural network is implemented using NumPy.
- TensorFlow, PyTorch, Keras and Scikit-learn are not used to implement or train the neural network.
- Pillow is used for external image preprocessing.
- Matplotlib is used for charts and visualizations.
- Softmax probability is the model's predicted probability, not a guarantee that the prediction is correct.
- Performance on externally handwritten images can differ from MNIST test performance because handwriting styles and image distributions vary.

## Future Improvements

- Experiment with additional network architectures.
- Implement learning-rate scheduling.
- Add data augmentation.
- Improve external handwritten image generalization.
- Build an API for digit predictions.
- Create a web-based interface.

## Learning Outcomes

Through this project, I implemented and explored:

- Neural network fundamentals.
- Matrix multiplication in forward propagation.
- Activation functions.
- Backpropagation and derivatives.
- Gradient descent and mini-batch training.
- Classification metrics.
- Hyperparameter tuning.
- Model evaluation and error analysis.
- Image preprocessing.
- Automated testing and Git version control.

---

**Built as part of an Artificial Intelligence internship project.**