# NumPy MLP for CelebA Identity Classification

A multilayer perceptron implemented from scratch using NumPy for a 10-class face identity classification task.

## Overview

This project implements forward propagation and backpropagation for a multilayer perceptron and evaluates its performance on a small CelebA dataset using 40 facial attributes.

The project focuses on understanding neural network implementation and studying how model architecture and training parameters affect classification performance.

## Dataset

- 300 samples
- 10 identity classes
- 40 facial attributes per sample
- 250 training samples
- 50 official test samples

The dataset is not included in this repository.

## Implementation

- NumPy-based forward and backward propagation
- Sigmoid, Tanh and ReLU activation functions
- Softmax and cross-entropy loss
- Xavier and He weight initialization
- Mini-batch gradient descent
- Numerical gradient checking
- Reproducible training with random seeds

## Experiments

The following factors were investigated:

- Weight initialization
- Activation functions
- Number of hidden layers
- Feature dimensions and PCA
- Learning rate
- Batch size
- Number of training epochs

## Results

The selected configuration used:

| Parameter | Value |
|---|---|
| Activation | Tanh |
| Hidden layers | 1 |
| Hidden units | 64 |
| Input features | 40 |
| Learning rate | 0.01 |
| Batch size | 32 |
| Epochs | 600 |
| Initialization | Xavier |

Mean validation accuracy: 89.3%

Mean official test accuracy across three random seeds: 87.3%.

## Project Structure

```text
code/          MLP implementation and dataset loader
experiments/   Training and experiment scripts
tests/         Implementation tests
results/       Experimental metrics and figures
```

## Environment

- Python 3.12
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- Pandas
- Pillow

## Running the Project

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Run a smoke test:

```bash
python experiments/smoke_test.py
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

Run the experiments:

```bash
python experiments/run_all.py
```

The original dataset must be placed in the expected `celeba/` directory before running the data-dependent experiments.

## Notes

This project uses a small dataset, so the reported test accuracy should be interpreted with caution. Results may vary with random initialization and data shuffling.
