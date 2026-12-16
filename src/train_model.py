"""Train and evaluate PriceWise AI demand forecasting models.

Run from the project root:
    python -m src.train_model

The neural network is trained on log1p(Demand), then predictions are
converted back to original demand units with expm1 for evaluation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE


EPOCHS = 80
BATCH_SIZE = 256
PATIENCE = 10


def load_arrays():
    """Load Stage 1 arrays and validate that all expected files exist."""
    names = [
        "X_train", "X_validation", "X_test",
        "y_train", "y_validation", "y_test",
        "y_train_raw", "y_validation_raw", "y_test_raw",
    ]
    arrays = {}
    missing = []
    for name in names:
        path = PROCESSED_DIR / f"{name}.npy"
        if not path.exists():
            missing.append(str(path))
        else:
            arrays[name] = np.load(path)
    if missing:
        raise FileNotFoundError(
            "Stage 1 processed files are missing. Run `python -m src.preprocessing` first:\n"
            + "\n".join(missing)
        )
    for name, arr in arrays.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in {name}.npy. Rerun preprocessing.")
    return arrays


def make_mlp(input_dim: int, optimizer_name: str) -> tf.keras.Model:
    """A compact regularized MLP suitable for the tabular dataset."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(
            128, activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        ),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.Dense(
            64, activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        ),
        tf.keras.layers.Dropout(0.10),
        tf.keras.layers.Dense(1, activation="linear"),
    ])

    if optimizer_name.lower() == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    elif optimizer_name.lower() == "sgd":
        optimizer = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)
    else:
        raise ValueError("optimizer_name must be 'adam' or 'sgd'.")

    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def inverse_target(values):
    """Convert log1p demand predictions to non-negative demand units."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    # Clip to avoid overflow if a model produces an extreme log prediction.
    return np.maximum(0.0, np.expm1(np.clip(values, -20, 20)))


def regression_metrics(y_true, y_pred):
    y_pred = np.maximum(0, np.asarray(y_pred).reshape(-1))
    y_true = np.asarray(y_true).reshape(-1)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def save_training_plot(histories: dict[str, dict], output_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, history in histories.items():
        axes[0].plot(history["loss"], label=f"{name} train")
        axes[0].plot(history["val_loss"], linestyle="--", label=f"{name} validation")
        axes[1].plot(history["mae"], label=f"{name} train")
        axes[1].plot(history["val_mae"], linestyle="--", label=f"{name} validation")
    axes[0].set_title("Training and validation loss (MSE)")
    axes[1].set_title("Training and validation MAE (log-demand scale)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_actual_vs_predicted(y_true, y_pred, output_path: Path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.25, s=12)
    upper = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([0, upper], [0, upper], linestyle="--")
    ax.set_xlabel("Actual demand (units)")
    ax.set_ylabel("Predicted demand (units)")
    ax.set_title("Test set: actual vs predicted demand")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    np.random.seed(RANDOM_STATE)
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_arrays()
    X_train = data["X_train"].astype("float32")
    X_val = data["X_validation"].astype("float32")
    X_test = data["X_test"].astype("float32")
    y_train = data["y_train"].astype("float32")
    y_val = data["y_validation"].astype("float32")
    y_test = data["y_test"].astype("float32")
    y_train_raw = data["y_train_raw"]
    y_val_raw = data["y_validation_raw"]
    y_test_raw = data["y_test_raw"]

    print("Loaded prepared data:")
    print(f"  Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")
    print(f"  Input features: {X_train.shape[1]}")

    # Train two optimizer variants. Validation MAE in original demand units
    # selects the neural network; the test set is not used for model selection.
    histories = {}
    validation_predictions = {}
    trained_models = {}
    for optimizer_name in ["adam", "sgd"]:
        print(f"\nTraining MLP with {optimizer_name.upper()}...")
        model = make_mlp(X_train.shape[1], optimizer_name)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=PATIENCE,
                restore_best_weights=True, verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5,
                min_lr=1e-5, verbose=1,
            ),
        ]
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )
        histories[optimizer_name.upper()] = history.history
        validation_predictions[optimizer_name] = inverse_target(model.predict(X_val, verbose=0))
        trained_models[optimizer_name] = model

    val_scores = {
        name: regression_metrics(y_val_raw, prediction)
        for name, prediction in validation_predictions.items()
    }
    selected_optimizer = min(val_scores, key=lambda name: val_scores[name]["RMSE"])
    best_model = trained_models[selected_optimizer]
    print(f"\nSelected MLP optimizer using validation RMSE: {selected_optimizer.upper()}")

    # Baselines are trained on log-transformed demand for a consistent target
    # transform, then returned to original demand units for metric comparison.
    baseline_models = {
        "Dummy Mean": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=160, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }
    results = []
    prediction_store = {}
    for name, estimator in baseline_models.items():
        print(f"\nFitting {name} baseline...")
        estimator.fit(X_train, y_train)
        val_pred = inverse_target(estimator.predict(X_val))
        test_pred = inverse_target(estimator.predict(X_test))
        val_metric = regression_metrics(y_val_raw, val_pred)
        test_metric = regression_metrics(y_test_raw, test_pred)
        results.append({"Model": name, "Validation_RMSE": val_metric["RMSE"], **test_metric})
        prediction_store[name] = test_pred
        joblib.dump(estimator, MODELS_DIR / (name.lower().replace(" ", "_") + ".joblib"))

    # Evaluate the selected neural network on the held-out test set once.
    mlp_test_pred = inverse_target(best_model.predict(X_test, verbose=0))
    mlp_val_metric = val_scores[selected_optimizer]
    mlp_test_metric = regression_metrics(y_test_raw, mlp_test_pred)
    results.append({
        "Model": f"MLP ({selected_optimizer.upper()})",
        "Validation_RMSE": mlp_val_metric["RMSE"],
        **mlp_test_metric,
    })
    prediction_store[f"MLP ({selected_optimizer.upper()})"] = mlp_test_pred

    # Save only the selected neural network for the dashboard to load.
    best_model.save(MODELS_DIR / "demand_model.keras")
    joblib.dump(
        {"selected_optimizer": selected_optimizer, "input_features": int(X_train.shape[1]),
         "target_transform": "log1p; apply expm1 to predictions"},
        MODELS_DIR / "demand_model_metadata.joblib",
    )

    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    results_df.to_json(REPORTS_DIR / "model_comparison.json", orient="records", indent=2)
    pd.DataFrame({"actual_demand": y_test_raw, **prediction_store}).to_csv(
        REPORTS_DIR / "test_predictions.csv", index=False
    )
    save_training_plot(histories, REPORTS_DIR / "training_curves.png")
    save_actual_vs_predicted(y_test_raw, mlp_test_pred, REPORTS_DIR / "actual_vs_predicted.png")

    summary = {
        "selected_mlp_optimizer": selected_optimizer,
        "selection_basis": "lowest validation RMSE on original demand scale",
        "validation_metrics_by_optimizer": val_scores,
        "test_metrics": {row["Model"]: {k: row[k] for k in ["MAE", "RMSE", "R2"]} for row in results},
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "feature_count": int(X_train.shape[1]),
        "target_transform": "log1p; inverse with expm1",
        "warning": "Observational test metrics do not establish causal price elasticity. Verify all predictors are available at prediction time.",
    }
    (REPORTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== TEST SET MODEL COMPARISON =====")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("\nSaved files:")
    print(f"  Model: {MODELS_DIR / 'demand_model.keras'}")
    print(f"  Comparison: {REPORTS_DIR / 'model_comparison.csv'}")
    print(f"  Training curves: {REPORTS_DIR / 'training_curves.png'}")
    print(f"  Summary: {REPORTS_DIR / 'training_summary.json'}")


if __name__ == "__main__":
    main()
