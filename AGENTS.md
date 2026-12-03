# Project 3 - MLP / 编程小作业3：感知机

## 1. Project objective

Complete a university Pattern Recognition programming assignment
using a manually implemented NumPy multilayer perceptron (MLP)
for CelebA face identity classification.

The student will write and polish the final Chinese academic
report separately with ChatGPT.

Codex is responsible for implementation, mathematical verification,
reproducible experiments, visualizations, documentation, and
preparing evidence for the report.

## 2. Environment and safety

Project root: D:\ML-Project3-MLP
Platform: Windows, PowerShell, VS Code
Python: existing project-local .venv
Interpreter: .venv\Scripts\python.exe

Available packages:
- numpy
- scipy
- scikit-learn
- matplotlib
- pandas
- Pillow

Hardware constraints:
- CPU-only laptop
- 16 GB RAM
- Limited C drive storage

Rules:
- Keep generated files inside the project directory on D.
- Do not install global dependencies.
- Do not require administrator privileges.
- Do not download additional datasets.
- Do not use cloud services or external APIs.
- Do not modify unrelated files.
- Do not delete original assignment materials.
- Do not fabricate experimental results.
- Use existing dependencies whenever possible.
- Do not use PyTorch, TensorFlow, sklearn MLPClassifier,
  or automatic differentiation for the main model.
- Do not perform git push or external uploads.

## 3. Source of truth

Read the actual assignment PDF in assignment/ before implementing.

Original starter code:
- references/starter/mlp.py
- references/starter/dataset.py

Working code:
- code/mlp.py
- code/dataset.py

Dataset:
- celeba/README.txt
- celeba/celeba_filtered.txt
- celeba/partition.txt
- celeba/celeba_filtered/

Preserve references/starter/ unchanged.
Preserve code/dataset.py unchanged unless an unavoidable issue
is found and documented.

The assignment requires:

1. Complete Layer.forward and Layer.backward in mlp.py.
2. Investigate activation functions, model depth,
   feature dimensions and their effects on classification.
3. Investigate learning rate, batch size, epoch count
   and their effects on classification.
4. Submit completed code and a PDF report without the dataset.

The assignment PDF takes priority over these instructions.

## 4. Dataset

Expected dataset properties:
- 300 images
- 10 identities
- 30 images per identity
- 40 facial attributes
- 250 official training samples
- 50 official testing samples
- 10 output classes

Verify these properties programmatically.

The provided Dataset class returns facial attributes,
not raw image pixels, through get_train_data and get_test_data.

Use the provided identity mapping and official partition.

Do not invent missing landmarks.
Do not use identity IDs or filenames as input features.
Check for duplicate samples, constant attributes,
missing values, class balance and partition overlap.

Export a dataset audit and class distribution.

## 5. Mathematical implementation

Complete the original Layer and Model classes while retaining
their recognizable structure and compatible public interfaces.

Implement forward propagation:

X_aug = concatenate(X, ones) when bias is enabled
Z = X_aug @ W
A = activation(Z)

Supported activation functions:
- sigmoid
- tanh
- none (linear)
- ReLU as an optional additional comparison

Implement backward propagation:

dZ = dA * activation_derivative(Z)
dW = X_aug.T @ dZ
dX_aug = dZ @ W.T

Remove the bias component from the returned input gradient.

For sigmoid:
derivative = A * (1 - A)

For tanh:
derivative = 1 - A**2

For ReLU:
derivative = 1 when Z > 0, otherwise 0

Use stable numerical implementations.

For softmax:
subtract the row-wise maximum logit before exponentiation.

For cross-entropy:
compute a stable mean loss.

For combined softmax and cross-entropy:
dLogits = (P - Y) / batch_size

Normalize gradients exactly once.
Ensure backward gradients match the defined mean loss.

Use reproducible Xavier initialization for sigmoid/tanh.
Use appropriate initialization for ReLU if implemented.
Initialize biases separately to zero.

Keep a zero-initialization option for controlled comparison
with the starter code.

Document every substantive change from the original.

## 6. Training pipeline

Implement a configurable training pipeline with:

- Explicit random seed
- Configurable activation
- Configurable hidden width
- Configurable hidden-layer count
- Configurable learning rate
- Configurable batch size
- Configurable epoch count
- Optional learning rate schedule
- Optional PCA
- Training-set standardization
- Epoch-wise sample shuffling
- Support for incomplete final batches
- One-hot encoding
- Loss and accuracy tracking
- Training time measurement
- Model prediction and evaluation

Preserve the original starter configuration as a reference:

input_dim = 40
hidden_dim = 256
hidden_layers = 1
output_dim = 10
epochs = 4000
batch_size = 50
learning_rate = 0.01

Important:
The starter Model has an input hidden layer plus the
hidden_layers list. Therefore hidden_layers=1 means
two hidden transformations in total.

Use unambiguous terminology in all experiments:
report total hidden-layer count explicitly.

Keep the output layer linear before softmax.

## 7. Experimental methodology

The official test set must remain untouched during
hyperparameter selection.

Create a reproducible stratified validation split
from the official training set.

Fit StandardScaler and PCA only on the relevant training data.
Never fit preprocessing on validation or test data.

Use the same validation split across controlled comparisons.

Suggested random seeds: 42, 123, 2026.

Perform a quick smoke test before larger experiments.

Use a computationally efficient reference configuration,
initially:
- 64 hidden units
- 2 total hidden layers
- tanh
- 40 original attributes
- learning rate 0.01
- batch size 32
- 600 epochs

This is a proposed reference, not a known optimal configuration.

Change one experimental variable at a time.
Keep other settings fixed.

Use validation performance to select the final configuration.
Retrain selected configurations on all 250 training samples.
Evaluate the official 50-sample test set after selection.

Report mean and standard deviation across random seeds
where computationally practical.

Do not repeatedly tune against test accuracy.

## 8. Required experiments

E0: Starter-code reference
- Original architecture and training settings
- Complete missing mathematical operations
- Compare zero initialization and improved initialization
- Document gradient normalization and schedule differences
- Avoid conflating several changes in causal conclusions

E1: Activation functions
- sigmoid
- tanh
- ReLU, optional extension

E2: Network depth
- 1, 2, 3, 4 total hidden layers
- Fixed hidden width
- Record parameter counts

E3: Feature dimensions
- PCA with 5, 10, 20, 30 components
- All 40 original standardized attributes as reference
- Optionally include full 40-component PCA separately
- Record explained variance ratios
- Fit PCA on training data only

E4: Learning rate
- 0.001
- 0.005
- 0.01
- 0.05
- 0.1

E5: Batch size
- 8
- 16
- 32
- 50
- Full-batch training

E6: Epoch count
- 100
- 300
- 600
- 1000
- Extended training if needed

Where settings are nested, reuse training checkpoints
instead of unnecessarily repeating training.

E7: Final model
- Select using validation results
- Retrain on full official training set
- Evaluate official test set
- Export confusion matrix and per-class metrics
- Compare with the reference model

Optional E8:
- Hidden width comparison: 32, 64, 128, 256
- Only after all required experiments are completed

Adjust experiment ranges if numerical instability or
excessive runtime occurs. Document the reason.

Do not invent favorable outcomes.
Negative results are valid experimental findings.

## 9. Verification and tests

Create tests/ using Python unittest or existing tools.

Required checks:

- Forward propagation output shapes
- Bias enabled and disabled
- Sigmoid, tanh and linear activation
- ReLU if implemented
- Softmax probabilities sum to one
- Stable softmax for large logits
- Finite cross-entropy
- Finite-difference gradient checking
- Gradient checks for weights and inputs
- Correct mean-loss gradient normalization
- Arbitrary batch sizes
- Incomplete final batch handling
- Reproducibility with identical seeds
- Correct train/test partition
- Preprocessing leakage prevention
- Successful learning on a simple synthetic dataset

Run all tests and record the actual output.

Do not declare completion if required tests fail.

## 10. Results and visualizations

Create organized output directories:

results/
    metrics/
    figures/
    logs/
    predictions/
    models/

Export:
- dataset_summary.json
- experiment_configs.json
- experiment_results.csv
- training_history.csv
- final_metrics.json
- test_predictions.csv
- classification_report.csv
- confusion_matrix.csv
- environment.txt
- test_results.txt

Each experiment result should contain:
- experiment ID
- random seed
- activation
- input dimension
- hidden width
- total hidden layers
- parameter count
- learning rate
- batch size
- epochs
- training accuracy
- validation accuracy
- final loss
- training time
- status

Official test metrics should be recorded separately
for selected final and reference models.

Generate publication-quality figures:

01_class_distribution.png
02_activation_comparison.png
03_depth_comparison.png
04_feature_dimension_comparison.png
05_learning_rate_comparison.png
06_batch_size_comparison.png
07_epoch_comparison.png
08_training_loss_curves.png
09_training_accuracy_curves.png
10_confusion_matrix.png
11_pca_explained_variance.png
12_initialization_comparison.png

Use clean academic styling:
- white background
- readable labels
- restrained colors
- consistent font sizes
- no decorative elements
- 300 DPI PNG
- PDF or SVG vector versions where practical

Use English plot labels to avoid Windows font problems.
Provide suggested Chinese captions separately.

Show uncertainty/error bars where multiple seeds are available.
Label training, validation and testing results accurately.
Never fabricate missing measurements.

## 11. Report evidence

The final Chinese report will be polished separately.

Create:

report/REPORT_MATERIALS.md
report/EXPERIMENT_ANALYSIS.md
report/FIGURE_INDEX.md
report/RESULT_TABLES.md
report/IMPLEMENTATION_NOTES.md
report/REPRODUCIBILITY.md

REPORT_MATERIALS.md must be self-contained and include:

- Assignment objectives
- Dataset description and verified statistics
- MLP mathematical principles
- Forward and backward propagation
- Implementation changes
- Experimental methodology
- Exact experiment configurations
- Actual numerical results
- Main findings
- Potential explanations
- Limitations
- Final conclusion
- Figure references
- AI assistance disclosure

Write report materials primarily in Chinese.
Use natural university-level academic language.

Clearly distinguish measured observations from
hypotheses and possible explanations.

Do not claim causality without controlled evidence.
Do not overstate generalization from only 50 test samples.

The assignment does not require code listings in the report.
Focus on experimental results and analysis.

Do not generate the final report PDF yet.

## 12. Project deliverables

Expected project files:

AGENTS.md
README.md
requirements.txt
code/mlp.py
code/dataset.py
experiments/
tests/
results/
report/
submission/
PROJECT_STATUS.md

Provide one convenient command for smoke tests,
one for running tests, and one for running all experiments.

Ensure execution works from the project root
using the project-local Python interpreter.

Prepare a source-only submission staging directory
containing the completed code and required supporting scripts.

Exclude:
- dataset images and metadata
- .venv
- caches
- original starter backups
- unnecessary intermediate files

Do not create the final submission ZIP until
the final PDF report is available.

Final required naming:
学号+姓名.zip

Do not invent the student's name or student ID.

## 13. Report handoff bundle

Create submission/MLP_Report_Materials.zip containing:

- report Markdown files
- actual metrics and configuration files
- all final figures
- test output
- implementation notes
- completed source code
- PROJECT_STATUS.md

Do not include the dataset or virtual environment.

This bundle is for ChatGPT report preparation,
not the final homework submission.

## 14. Execution workflow

Phase 1: Audit assignment, starter code and dataset.
Phase 2: Implement and verify MLP mathematics.
Phase 3: Build configurable training and experiment pipeline.
Phase 4: Run smoke tests and benchmark runtime.
Phase 5: Execute required experiments.
Phase 6: Select and evaluate final model.
Phase 7: Generate tables, figures and analysis.
Phase 8: Run final verification and package report materials.

Proceed autonomously through these phases.

If a genuine blocker requires user action, stop and explain it.
Otherwise continue until all deliverables are complete.

Maintain PROJECT_STATUS.md with:
- completed work
- current phase
- actual test results
- experiment completion status
- unresolved issues
- decisions and deviations
- exact reproduction commands

Do not mark unexecuted work as completed.

At completion, provide a concise summary of:
- implemented features
- test results
- completed experiments
- best validation configuration
- final official test accuracy
- runtime
- limitations
- paths to deliverables
