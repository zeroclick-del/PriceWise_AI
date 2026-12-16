# PriceWise AI — Stage 2: Demand Forecasting Model

This stage trains a TensorFlow/Keras multilayer perceptron (MLP) to predict `Demand`.
It also compares the neural network against Dummy Mean, Linear Regression, and Random Forest baselines.

## Before you start

- Use the same Python 3.10 virtual environment where TensorFlow 2.15.1 and Streamlit 1.36.0 were installed.
- Make sure you are in the `PriceWise_AI` project folder (the folder containing `app.py`).
- Close the running Streamlit app before running training.

## Step 1 — Recreate the prepared data (recommended)

```powershell
python -m src.preprocessing
```

This refreshes the train/validation/test arrays using the current project code.

## Step 2 — Train the models

```powershell
python -m src.train_model
```

Training includes:

- MLP with Adam optimizer
- MLP with SGD optimizer
- Dropout and L2 regularization
- Early stopping and learning-rate reduction on validation loss
- Dummy Mean, Linear Regression, and Random Forest baselines
- MAE, RMSE, and R-squared evaluation

The neural network is trained on `log1p(Demand)`. Predictions are converted back to demand units using `expm1` before reporting metrics.
The validation set selects the Adam/SGD MLP. The held-out test set is used for final evaluation, not optimizer selection.

## Step 3 — Check generated results

After training, look for:

- `models/demand_model.keras` — selected trained neural network
- `models/demand_model_metadata.joblib` — model metadata
- `reports/model_comparison.csv` — baseline and MLP test metrics
- `reports/model_comparison.json` — same metrics in JSON format
- `reports/training_summary.json` — selected optimizer and evaluation summary
- `reports/training_curves.png` — training/validation loss and MAE curves
- `reports/actual_vs_predicted.png` — held-out test actual-vs-predicted plot
- `reports/test_predictions.csv` — actual and model predictions for test rows

## Important modeling cautions

1. This is a demand forecasting model, not yet a price optimizer. Price recommendations are added in the next stage by evaluating candidate prices with the demand model.
2. The dataset has a weak observed correlation between `Price` and `Demand`; the model must not be described as proving causal price elasticity.
3. `Stock_Availability` is included provisionally. Only use it if it is known at the moment the forecast is made. If it is measured after demand occurs, remove it from `NUMERIC_FEATURES` in `src/config.py` and rerun preprocessing and training.
4. Confirm `Base_Sales` is available at forecast time. If it includes sales information from the same period being predicted, it is target leakage and should be removed before retraining.
5. The current data has no unit cost. The upcoming simple price suggestion will optimize expected revenue, not profit, unless a unit cost is provided.

## If training fails

Copy the complete terminal error and send it. Do not delete model or data files before checking the error.
