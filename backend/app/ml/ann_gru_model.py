from typing import Any, Dict, List

SUPPORTED_ALGORITHMS: List[Dict[str, str]] = [
    {"key": "ann", "label": "ANN", "full_name": "ANN – Artificial Neural Network"},
    {"key": "gru", "label": "GRU", "full_name": "GRU – Gated Recurrent Unit"},
    {"key": "lstm", "label": "LSTM", "full_name": "LSTM – Long Short-Term Memory"},
    {"key": "cnn_lstm", "label": "CNN-LSTM", "full_name": "CNN-LSTM – Convolutional LSTM"},
    {"key": "hybrid_ann_gru", "label": "Hybrid ANN-GRU", "full_name": "Hybrid ANN-GRU (Proposed)"},
]

ALGORITHM_DISPLAY_MAP: Dict[str, str] = {a["key"]: a["full_name"] for a in SUPPORTED_ALGORITHMS}
ALGORITHM_SHORT_MAP: Dict[str, str] = {a["key"]: a["label"] for a in SUPPORTED_ALGORITHMS}


def normalize_algorithm_key(raw: str) -> str:
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "ann": "ann",
        "gru": "gru",
        "lstm": "lstm",
        "cnn_lstm": "cnn_lstm",
        "cnnlstm": "cnn_lstm",
        "hybrid_ann_gru": "hybrid_ann_gru",
        "ann_gru": "hybrid_ann_gru",
        "hybrid": "hybrid_ann_gru",
    }
    if cleaned not in aliases:
        raise ValueError(
            f"Unsupported algorithm '{raw}'. Must be one of: ann, gru, lstm, cnn_lstm, hybrid_ann_gru."
        )
    return aliases[cleaned]


def build_model_for_algorithm(
    algorithm_key: str,
    lookback_steps: int,
    n_features: int,
    gru_units: int = 64,
    dropout_rate: float = 0.2,
    ann_units: int = 32,
    learning_rate: float = 0.001,
):
    from tensorflow import keras
    from tensorflow.keras import layers

    algo = normalize_algorithm_key(algorithm_key)
    inputs = keras.Input(shape=(lookback_steps, n_features), name="time_series_sequence")

    if algo == "ann":
        x = layers.Flatten(name="ann_flatten_sequence")(inputs)
        x = layers.Dense(128, activation="relu", name="ann_dense_128")(x)
        x = layers.Dropout(rate=dropout_rate, name="ann_dropout")(x)
        x = layers.Dense(64, activation="relu", name="ann_dense_64")(x)
        x = layers.Dense(ann_units, activation="relu", name="ann_dense_32")(x)
        outputs = layers.Dense(1, name="solar_power_output_kw")(x)
        model_name = "ANN_Solar_Forecaster"

    elif algo == "gru":
        half_units = max(16, gru_units // 2)
        x = layers.GRU(units=gru_units, return_sequences=True, name="gru_layer_1")(inputs)
        x = layers.Dropout(rate=dropout_rate, name="gru_dropout")(x)
        x = layers.GRU(units=half_units, name="gru_layer_2")(x)
        x = layers.Dense(units=ann_units, activation="relu", name="gru_dense_head")(x)
        outputs = layers.Dense(units=1, name="solar_power_output_kw")(x)
        model_name = "GRU_Solar_Forecaster"

    elif algo == "lstm":
        half_units = max(16, gru_units // 2)
        x = layers.LSTM(units=gru_units, return_sequences=True, name="lstm_layer_1")(inputs)
        x = layers.Dropout(rate=dropout_rate, name="lstm_dropout")(x)
        x = layers.LSTM(units=half_units, name="lstm_layer_2")(x)
        x = layers.Dense(units=ann_units, activation="relu", name="lstm_dense_head")(x)
        outputs = layers.Dense(units=1, name="solar_power_output_kw")(x)
        model_name = "LSTM_Solar_Forecaster"

    elif algo == "cnn_lstm":
        kernel = 3 if lookback_steps >= 3 else 1
        x = layers.Conv1D(filters=64, kernel_size=kernel, padding="same", activation="relu", name="cnn_conv1d")(inputs)
        if lookback_steps >= 4:
            x = layers.MaxPooling1D(pool_size=2, name="cnn_maxpool")(x)
        x = layers.LSTM(units=gru_units, name="cnn_lstm_layer")(x)
        x = layers.Dropout(rate=dropout_rate, name="cnn_lstm_dropout")(x)
        x = layers.Dense(units=ann_units, activation="relu", name="cnn_lstm_dense")(x)
        outputs = layers.Dense(units=1, name="solar_power_output_kw")(x)
        model_name = "CNN_LSTM_Solar_Forecaster"

    else:
        x = layers.GRU(units=gru_units, name="gru_temporal_encoder")(inputs)
        x = layers.Dropout(rate=dropout_rate, name="regularization_dropout")(x)
        x = layers.Dense(units=ann_units, activation="relu", name="ann_dense_fusion")(x)
        outputs = layers.Dense(units=1, name="solar_power_output_kw")(x)
        model_name = "Hybrid_ANN_GRU_Solar_Forecaster"

    model = keras.Model(inputs=inputs, outputs=outputs, name=model_name)
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def build_hybrid_ann_gru_model(
    lookback_steps: int,
    n_features: int,
    gru_units: int = 64,
    dropout_rate: float = 0.2,
    ann_units: int = 32,
    learning_rate: float = 0.001,
):
    return build_model_for_algorithm(
        "hybrid_ann_gru",
        lookback_steps=lookback_steps,
        n_features=n_features,
        gru_units=gru_units,
        dropout_rate=dropout_rate,
        ann_units=ann_units,
        learning_rate=learning_rate,
    )


def get_architecture_descriptor(
    lookback_steps: int = 24,
    n_features: int = 13,
    gru_units: int = 64,
    dropout_rate: float = 0.2,
    ann_units: int = 32,
    algorithm_key: str = "hybrid_ann_gru",
) -> Dict[str, Any]:
    algo = normalize_algorithm_key(algorithm_key)
    half_units = max(16, gru_units // 2)

    if algo == "ann":
        flat = lookback_steps * n_features
        est_params = (flat * 128 + 128) + (128 * 64 + 64) + (64 * ann_units + ann_units) + (ann_units + 1)
        layers_desc = [
            {"name": "Input Sequence", "type": "Input", "shape": f"(batch, {lookback_steps}, {n_features})", "details": "Multivariate lookback window"},
            {"name": "Flatten", "type": "Flatten()", "shape": f"(batch, {flat})", "details": "Flattens temporal window into feedforward feature vector"},
            {"name": "Hidden Dense 1", "type": "Dense(128, relu)", "shape": "(batch, 128)", "details": "Feedforward feature extractor"},
            {"name": "Dropout", "type": f"Dropout({dropout_rate})", "shape": "(batch, 128)", "details": "Regularization"},
            {"name": "Hidden Dense 2", "type": "Dense(64, relu)", "shape": "(batch, 64)", "details": "Deep representation"},
            {"name": "Hidden Dense 3", "type": f"Dense({ann_units}, relu)", "shape": f"(batch, {ann_units})", "details": "Regression bottleneck"},
            {"name": "Output", "type": "Dense(1)", "shape": "(batch, 1)", "details": "Predicted solar power (kW)"},
        ]
    elif algo == "gru":
        est_params = 3 * (gru_units * (n_features + gru_units + 2)) + 3 * (half_units * (gru_units + half_units + 2)) + (half_units * ann_units + ann_units) + (ann_units + 1)
        layers_desc = [
            {"name": "Input Sequence", "type": "Input", "shape": f"(batch, {lookback_steps}, {n_features})", "details": "Multivariate lookback window"},
            {"name": "GRU Layer 1", "type": f"GRU({gru_units}, return_sequences=True)", "shape": f"(batch, {lookback_steps}, {gru_units})", "details": "Sequence-to-sequence gated recurrence"},
            {"name": "Dropout", "type": f"Dropout({dropout_rate})", "shape": f"(batch, {lookback_steps}, {gru_units})", "details": "Regularization"},
            {"name": "GRU Layer 2", "type": f"GRU({half_units})", "shape": f"(batch, {half_units})", "details": "Compressed temporal context"},
            {"name": "Dense Head", "type": f"Dense({ann_units}, relu)", "shape": f"(batch, {ann_units})", "details": "Non-linear projection"},
            {"name": "Output", "type": "Dense(1)", "shape": "(batch, 1)", "details": "Predicted solar power (kW)"},
        ]
    elif algo == "lstm":
        est_params = 4 * (gru_units * (n_features + gru_units + 2)) + 4 * (half_units * (gru_units + half_units + 2)) + (half_units * ann_units + ann_units) + (ann_units + 1)
        layers_desc = [
            {"name": "Input Sequence", "type": "Input", "shape": f"(batch, {lookback_steps}, {n_features})", "details": "Multivariate lookback window"},
            {"name": "LSTM Layer 1", "type": f"LSTM({gru_units}, return_sequences=True)", "shape": f"(batch, {lookback_steps}, {gru_units})", "details": "Long-short memory sequence encoder"},
            {"name": "Dropout", "type": f"Dropout({dropout_rate})", "shape": f"(batch, {lookback_steps}, {gru_units})", "details": "Regularization"},
            {"name": "LSTM Layer 2", "type": f"LSTM({half_units})", "shape": f"(batch, {half_units})", "details": "Deep LSTM temporal aggregation"},
            {"name": "Dense Head", "type": f"Dense({ann_units}, relu)", "shape": f"(batch, {ann_units})", "details": "Non-linear projection"},
            {"name": "Output", "type": "Dense(1)", "shape": "(batch, 1)", "details": "Predicted solar power (kW)"},
        ]
    elif algo == "cnn_lstm":
        est_params = (3 * n_features * 64 + 64) + 4 * (gru_units * (64 + gru_units + 2)) + (gru_units * ann_units + ann_units) + (ann_units + 1)
        layers_desc = [
            {"name": "Input Sequence", "type": "Input", "shape": f"(batch, {lookback_steps}, {n_features})", "details": "Multivariate lookback window"},
            {"name": "1D Convolution", "type": "Conv1D(64, kernel=3, relu)", "shape": f"(batch, {lookback_steps}, 64)", "details": "Local temporal pattern extractor"},
            {"name": "Max Pooling", "type": "MaxPooling1D(2)", "shape": f"(batch, {max(1, lookback_steps // 2)}, 64)", "details": "Temporal downsampling"},
            {"name": "LSTM Layer", "type": f"LSTM({gru_units})", "shape": f"(batch, {gru_units})", "details": "Long-range dependencies over CNN features"},
            {"name": "Dropout", "type": f"Dropout({dropout_rate})", "shape": f"(batch, {gru_units})", "details": "Regularization"},
            {"name": "Dense Head", "type": f"Dense({ann_units}, relu)", "shape": f"(batch, {ann_units})", "details": "Non-linear projection"},
            {"name": "Output", "type": "Dense(1)", "shape": "(batch, 1)", "details": "Predicted solar power (kW)"},
        ]
    else:
        est_params = 3 * (gru_units * (n_features + gru_units + 2)) + (gru_units * ann_units + ann_units) + (ann_units + 1)
        layers_desc = [
            {
                "name": "Input Sequence",
                "type": "Input",
                "shape": f"(batch, {lookback_steps}, {n_features})",
                "details": f"Sliding-window multivariate sequence ({lookback_steps} steps = {round(lookback_steps * 0.25, 2)}h @ 15-min interval)",
            },
            {
                "name": "GRU Layer",
                "type": f"GRU({gru_units})",
                "shape": f"(batch, {gru_units})",
                "details": "Captures temporal irradiance, temperature, and generation dynamics across lookback window",
            },
            {
                "name": "Dropout Layer",
                "type": f"Dropout({dropout_rate})",
                "shape": f"(batch, {gru_units})",
                "details": "Prevents overfitting during training",
            },
            {
                "name": "Dense ANN Layer",
                "type": f"Dense({ann_units}, activation='relu')",
                "shape": f"(batch, {ann_units})",
                "details": "Non-linear feature representation & cross-feature interaction mapping",
            },
            {
                "name": "Output Layer",
                "type": "Dense(1)",
                "shape": "(batch, 1)",
                "details": "Instantaneous solar power forecast (kW)",
            },
        ]

    return {
        "algorithm_key": algo,
        "architecture_name": ALGORITHM_DISPLAY_MAP[algo],
        "input_shape": [lookback_steps, n_features],
        "output_shape": [1],
        "optimizer": "Adam",
        "loss": "Mean Squared Error (MSE)",
        "default_batch_size": 32,
        "max_epochs": 50,
        "early_stopping": True,
        "model_checkpointing": True,
        "estimated_parameters": int(est_params),
        "layers": layers_desc,
    }
