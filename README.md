# project_at2_25510658
<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>
---

# Author

**Ezgi Kemer Alp**  
Student ID: **25510658**

Advanced Machine Learning – Assignment 2  
University of Technology Sydney (UTS)

---

This repository contains the experimental machine learning work developed for Advanced Machine Learning Assignment 2.

The project uses historical weather data to develop and evaluate two weather-based machine learning applications:

1. **Comfort Climate Index (CCI) Forecasting** – a regression task that predicts future CCI values for Day 1, Day 2, and Day 3.
2. **Weather Hazard Classification (WHC)** – a multiclass classification task that predicts the weather hazard risk category exactly 7 days ahead.

The repository contains the complete experimental workflow, including data acquisition, exploratory data analysis, data preparation, feature engineering, model development, hyperparameter experimentation, model evaluation, baseline comparison, model interpretation, and saved model artefacts.

---

# Installation and Setup

## 1. Clone or Download the Repository

Clone the experiments repository from GitHub:

```bash
git clone <repository-url>
```

Then move into the project directory:

```bash
cd 36120-26SP-AT2-25510658-experiments/project_at2_25510658
```

Alternatively, download the repository as a ZIP file from GitHub, extract it, and open the `project_at2_25510658` directory.

---

## 2. Python Version

The project is configured for:

```text
Python 3.12.13
```

The required Python version is defined in `pyproject.toml`.

---

## 3. Install uv

This project uses **uv** for Python environment and dependency management.

If `uv` is not already installed:

```bash
pip install uv
```

---

## 4. Create the Environment and Install Dependencies

From inside the `project_at2_25510658` directory, run:

```bash
uv sync
```

The project dependencies are defined in `pyproject.toml`.

Running `uv sync` creates/synchronises the project virtual environment and installs the dependencies required by the project.

The main dependencies include:

- `group32-25510658-package==0.0.3`
- `jupyterlab==4.2.3`
- `matplotlib>=3.11.1`
- `pandas==2.2.2`
- `scikit-learn==1.6.1`
- `seaborn>=0.13.2`
- `loguru`
- `python-dotenv`
- `tqdm`
- `typer`
- `ruff`
- `mkdocs`

No separate `requirements.txt` installation is required because the project dependencies are managed through `pyproject.toml`.

---

## 5. Custom Package

The experiments use the custom Python package:

```text
group32-25510658-package==0.0.3
```

This package contains reusable functionality used during the machine learning workflow, including functionality for dataset splitting and model performance assessment.

The package is already included in the project dependencies in `pyproject.toml`.

Therefore, when the environment is created using:

```bash
uv sync
```

the required package is installed as part of the project environment together with the other dependencies.

---

# Running the Experiments

The main experimental notebooks are located in:

```text
notebooks/
├── comfort_climate/
└── weather_hazard/
```

The `comfort_climate` directory contains the CCI regression experiment notebook.

The `weather_hazard` directory contains the WHC multiclass classification experiment notebook.

To reproduce the experiments:

1. Open the `project_at2_25510658` directory in Visual Studio Code.
2. Open a terminal in the project directory.
3. Run `uv sync` to create/synchronise the project environment and install dependencies.
4. Select the `.venv` environment as the Python interpreter.
5. Open the required `.ipynb` notebook from the `notebooks/` directory.
6. Select the same `.venv` environment as the Jupyter kernel.
7. Run the notebook cells from top to bottom.

For a final reproducibility check, restart the notebook kernel and run all cells from the beginning. This ensures that the results do not depend on variables remaining from a previous notebook session.

---

## Project Overview

Historical weather observations were collected using the **Open-Meteo Historical Weather API** for Sydney, Australia.

The original weather observations were collected at an hourly frequency and aggregated into daily observations before feature engineering and modelling.

Historical observations prior to 2026 are used for model development. Data from 2026 onwards is treated as production data and is kept separate from the training, validation, and test datasets.

A chronological machine learning workflow is used throughout the project to preserve the temporal structure of the weather data and reduce the risk of future information leaking into earlier modelling periods.

---

## 1. Comfort Climate Index (CCI) Forecasting

The first machine learning task predicts future values of the **Comfort Climate Index (CCI)**.

Three separate regression targets are created:

- `cci_day_1` → CCI one day ahead
- `cci_day_2` → CCI two days ahead
- `cci_day_3` → CCI three days ahead

Separate models are developed for each forecasting horizon.

### CCI Features

The final CCI models use the following predictors:

- `temperature_2m`
- `relative_humidity_2m`
- `wind_speed_10m`
- `cloud_cover`
- `precipitation`
- `month_sin`
- `month_cos`

The `month_sin` and `month_cos` variables are engineered to represent annual seasonality while preserving the cyclical relationship between months.

Derived CCI score components are excluded from the final predictor set because they are directly involved in constructing CCI and could introduce target leakage.

### CCI Model

A **Random Forest Regressor** is used for each forecasting horizon.

Different Random Forest hyperparameter configurations are evaluated using the validation set, allowing the Day 1, Day 2, and Day 3 models to use configurations appropriate for their individual forecasting tasks.

A **Dummy Regressor** using the mean target value is also evaluated as a baseline.

### CCI Evaluation Metrics

Model performance is evaluated using:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)

### CCI Final Test Performance

| Forecast Horizon | Test RMSE | Test MAE |
|---|---:|---:|
| Day 1 | 8.75 | 6.59 |
| Day 2 | 9.93 | 7.47 |
| Day 3 | 10.11 | 7.55 |

The Dummy baseline achieved a test RMSE of approximately **11.36** across all three forecasting horizons.

The Random Forest models therefore outperform the Dummy baseline across all three prediction horizons.

The strongest performance is observed for Day 1, while prediction error gradually increases for Day 2 and Day 3. This indicates that CCI becomes more difficult to predict as the forecasting horizon becomes longer.

Validation and test performance are also relatively consistent, suggesting that the selected models generalise reasonably well to unseen historical periods.

---

## 2. Weather Hazard Classification (WHC)

The second machine learning task predicts the **Weather Hazard Classification (WHC)** exactly 7 days ahead.

The target contains four weather-risk categories:

- `0` → Low Risk
- `1` → Moderate Risk
- `2` → High Risk
- `3` → Extreme Risk

The Weather Hazard Index is constructed from weather conditions including precipitation, wind gusts, cloud cover, snowfall, and temperature. The resulting index is converted into the four WHC risk categories before creating the 7-day-ahead target.

### WHC Features

The final classification model uses:

- `precipitation`
- `wind_gusts_10m`
- `cloud_cover`
- `snowfall`
- `temperature_2m`
- `month_sin`
- `month_cos`

### WHC Model

A **Random Forest Classifier** is used for the multiclass classification task.

The WHC target is strongly imbalanced. Therefore, the Random Forest configurations use:

```python
class_weight="balanced"
```

This gives greater importance to observations belonging to less frequent classes during model training.

A **Dummy Classifier** using the most frequent class is also evaluated to provide baseline performance.

### WHC Evaluation Metrics

Model selection primarily uses **Macro F1-score** because each class contributes equally to the metric regardless of its frequency.

This is particularly important for the WHC problem because High Risk and Extreme Risk observations are substantially less frequent than Low Risk and Moderate Risk observations.

Additional evaluation includes:

- Macro F1-score
- Balanced Accuracy
- Accuracy
- Confusion Matrix
- Feature Importance

### WHC Final Test Performance

| Metric | Random Forest | Dummy Baseline |
|---|---:|---:|
| Macro F1 | 0.2793 | 0.1486 |
| Balanced Accuracy | 0.2796 | 0.2500 |
| Accuracy | 0.5125 | 0.4227 |

The Random Forest improves on the Dummy baseline across all three overall test metrics, indicating that the model learns useful predictive patterns beyond simply predicting the majority class.

However, class imbalance remains an important limitation.

The complete historical modelling dataset contains approximately:

- Low Risk → 49.81%
- Moderate Risk → 46.02%
- High Risk → 3.94%
- Extreme Risk → 0.22%

Only **9 Extreme Risk observations** are available in the complete historical modelling dataset.

Consequently, the model performs substantially better for Low Risk and Moderate Risk than for High Risk and Extreme Risk.

The model should therefore not be used independently for critical weather-risk decisions. However, it may still be used as a **decision-support tool alongside additional weather information and monitoring**.

---

## Model Artefacts

Final trained models are stored in the `models/` directory.

```text
models/
├── comfort_climate/
└── weather_hazard/
```

The `comfort_climate` directory contains the three trained CCI regression models:

- Day 1 CCI model
- Day 2 CCI model
- Day 3 CCI model

The `weather_hazard` directory contains the trained WHC 7-day classification model.

These serialized models can subsequently be loaded for inference and used by the deployment/API component of the assignment.

---

# Project Organization

```text
├── data
│   ├── external          <- Data from third-party sources
│   ├── interim           <- Intermediate transformed data
│   ├── processed         <- Final datasets used for modelling
│   └── raw               <- Original data
│
├── docs                  <- Project documentation
│
├── models
│   ├── comfort_climate   <- Saved CCI regression models
│   └── weather_hazard    <- Saved WHC classification model
│
├── notebooks
│   ├── comfort_climate   <- CCI regression experiments and analysis
│   └── weather_hazard    <- WHC classification experiments and analysis
│
├── project_at2_25510658  <- Project source code
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── features.py
│   ├── modeling
│   │   ├── __init__.py
│   │   ├── predict.py
│   │   └── train.py
│   └── plots.py
│
├── references            <- Supporting reference material
│
├── reports
│   └── figures           <- Figures generated for reporting
│
├── .python-version       <- Project Python version
├── Makefile              <- CCDS convenience commands
├── pyproject.toml        <- Project dependencies and configuration
└── README.md             <- Project documentation
```

---

