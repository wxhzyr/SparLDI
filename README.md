# SparLDI: code of paper "Distribution Leakage via Multi-Queries in Spatial Data Federation"

SparLDI is a generative framework designed for reconstructing location data (point clouds and density maps) from sparse information, such as leaked KNN query results.

## Project Structure

```text
SparLDI/
├── main.py                 # Entry point: configuration, training loop, and evaluation
├── src/                    # Core source code
│   ├── Evaluator/          # Evaluation metrics and distribution analysis
│   ├── Init_utils/         # Initialization logic (H3-based MLP, IDW grid, etc.)
│   ├── InterMethods/       # Interpolation methods (MF, MLP, SVDPP, SpaFormer)
│   ├── InverseMethods/     # Reconstruction refiners (GenerativeRefiner, WDistanceKNN)
│   ├── Transformer/        # Custom Transformer implementations
│   ├── Toolbox.py          # Data management and utility functions
│   └── visualization.py    # Point cloud and density map visualization
├── taxi_data/              # Directory for input data (.dt files)
└── results_generative_.../ # Output directory for experiments and metrics
```

## Environment Setup

### Prerequisites

- Python 3.10+
- NVIDIA GPU + CUDA (Recommended)

### Dependencies

Install the required Python packages using pip:

```bash
pip install torch pandas numpy scikit-image scikit-learn scipy matplotlib POT cvxpy pytz h3
```

*Note: For the `advanced` initialization mode, `cvxpy` is used with the `MOSEK` solver. You may need a MOSEK license or change the solver to `SCS` or `ECOS` in `main.py` if MOSEK is not installed.*

## Quick Start

### 1. Data Preparation

Place your location data files into the `taxi_data/` directory.

### 2. Configuration

Open `main.py` and modify the `config` dictionary to match your dataset paths and desired hyperparameters:

```python
config = {
    "data": {
        "inf_path": "./taxi_data/your_target_data.dt",
        "aux_path": "./taxi_data/your_aux_data.dt",
    },
    "model": {
        "type": "KNNExtenedRefiner", # Choose your refiner
        "lambda_reg": 0.1,
        "residual_mode": True,
    },
    "training": {
        "learning_rate": 0.001,
        "epochs": 2000,
    },
    # ... other settings
}
```

### 3. Run the Experiment

Execute the main script to start the initialization, refinement, and evaluation process:

```bash
python main.py
```

## Evaluation Results

After execution, the results (plots and metrics) will be saved in the `results_generative_Source[DATA_SOURCE]/` directory.

- `point_cloud_comparison.png`: Visual comparison between Ground Truth, Baseline, and Reconstructed points.
- `config_[timestamp].json`: A copy of the configuration used for the run.
