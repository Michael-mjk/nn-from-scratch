# Neural Network from Scratch

A NumPy implementation of a multilayer perceptron, presented through a Streamlit app. The app has four tabs for exploring forward propagation, loss and backpropagation, regularization, and classification.

## Tabs

1. **Forward propagation**: configure a network and activation functions, inspect each layer's pre-activation and output values, and compare the NumPy calculation with manual loops.
2. **Loss, backpropagation, and update**: inspect example and dataset losses, run a numerical gradient check, and compare training curves for different learning rates.
3. **Regularization**: compare training and validation curves with L1 and L2 penalties, dropout, and weight decay. A strength sweep marks the value with the lowest validation loss.
4. **Classification**: train on one of four datasets included with scikit-learn (breast cancer, wine, iris, or digits). The app uses a stratified 60/20/20 train/validation/test split, fits feature scaling on the training split, and shows early stopping, a confusion matrix, and per-class precision, recall, and F1.

## Run the app

Use Python 3.9 or later. From the repository root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens locally at `http://localhost:8501`. The repository also includes `run_app.sh` for macOS/Linux and `run_app.bat` for Windows. Each launcher creates a virtual environment and installs the requirements on its first run.

## Requirements

- Streamlit 1.30 or later
- NumPy 1.24 or later
- pandas 2.0 or later
- Matplotlib 3.7 or later
- scikit-learn 1.3 or later

The synthetic examples are generated in the code. The classification datasets are loaded through scikit-learn; no separate dataset files are included.

## Tests

Run the included core checks with:

```bash
python tests/test_core.py
```

## Files

- `app.py`: Streamlit interface and four tabs
- `nn_core.py`: network, activations, losses, backpropagation, gradient check, training, and regularization
- `data.py`: generated examples and classification dataset loading/splitting
- `tests/test_core.py`: forward-pass, gradient-check, training, regularization, and early-stopping checks
- `DISCUSSION_GUIDE.md`: formulas and discussion notes
- `requirements.txt`: Python package requirements
