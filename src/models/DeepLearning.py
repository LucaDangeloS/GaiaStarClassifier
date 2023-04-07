from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, concatenate, InputLayer, Dropout, AveragePooling1D, Reshape, GlobalMaxPooling1D
import keras

def build_model(hp):
    model = keras.Sequential()
    model.add(InputLayer(input_shape=(2401, 1)))
    model.add(
        Dense(
            # 128, 256, 512, 1024
            hp.Int("filters_1", min_value=100, max_value=140, step=2),
            activation="relu"
        ),
    )
    model.add(
        MaxPooling1D(
            pool_size=hp.Int("pool_size_1", min_value=8, max_value=32, step=2),
        )
    )
    model.add(
        Conv1D(
            hp.Int("filters_1", min_value=4, max_value=32, step=2), 
            hp.Int("kernel_size_1", min_value=3, max_value=8, step=1), 
            padding="same", 
            activation="relu"
        )
    )
    model.add(
        MaxPooling1D(
            pool_size=15,
        )
    )
    model.add(
        Reshape(
            (500, 4)
        )
    )
    Dense(
        # Tune number of units.
        # units=hp.Int("units_1", min_value=1024, max_value=2048, step=64),
        units=hp.Int("units_2", min_value=2, max_value=16, step=1),
        # Tune the activation function to use.
        activation="relu",
    )

    model.add(
        MaxPooling1D(
            pool_size=500,
        )
    )
    # Tune whether to use dropout.

    # Define the optimizer learning rate as a hyperparameter.
    learning_rate = hp.Float("lr", min_value=1e-4, max_value=10, sampling="log")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae", "mse"],
    )
    return model