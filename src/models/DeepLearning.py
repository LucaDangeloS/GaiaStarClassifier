import keras
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, concatenate, InputLayer, Dropout, AveragePooling1D, Reshape, GlobalMaxPooling1D
from tensorflow.keras.models import Model
import tensorflow as tf
import keras_tuner
from tensorflow import keras
from keras_tuner_cv.outer_cv import OuterCV
from sklearn.model_selection import KFold

# Deep Learning
def build_model(hp):
    model = keras.Sequential()

    model.add(InputLayer(input_shape=(2401, 1)))
    model.add(
        Dense(
            hp.Int("filters_1", min_value=16, max_value=100, step=2),
            activation="relu"
        ),
    )
    model.add(
        MaxPooling1D(
            pool_size=hp.Int("pool_size_1", min_value=2, max_value=12, step=2),
        )
    )
    model.add(
        Conv1D(
            hp.Int("filters_2", min_value=4, max_value=64, step=2), 
            hp.Int("kernel_size_1", min_value=1, max_value=8, step=1), 
            padding="same", 
            activation="relu"
        )
    )
    model.add(
        MaxPooling1D(
            pool_size=15,
        )
    )
    dense_units = hp.Int("units_2", min_value=4, max_value=16, step=1)
    model.add(
            Dense(
            # Tune number of units.
            # units=hp.Int("units_1", min_value=1024, max_value=2048, step=64),
            units=dense_units,
            # Tune the activation function to use.
            activation="relu",
        )
    )

    model.add(
        MaxPooling1D(
            pool_size=80,
        )
    )

    # Define the optimizer learning rate as a hyperparameter.
    learning_rate = hp.Float("lr", min_value=1e-5, max_value=1, sampling="log")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae", "mse"],
    )

    print("Hyperparameters:")
    print(f"filters_1={hp.get('filters_1')}")
    print(f"pool_size_1={hp.get('pool_size_1')}")
    print(f"filters_2={hp.get('filters_2')}")
    print(f"kernel_size_1={hp.get('kernel_size_1')}")
    print(f"units_2={dense_units}")
    print(f"lr={learning_rate}")

    return model



def train(training_x, val_x, training_y, val_y):
    # Hyperband
    cv = KFold(n_splits=10, shuffle=True)
    early_stopping_cb = tf.keras.callbacks.EarlyStopping(monitor='mae', min_delta=0.001, patience=3, restore_best_weights=True, start_from_epoch=5, verbose=1)

    outer_cv = OuterCV(
        cv,
        keras_tuner.GridSearch,
        hypermodel=build_model,
        objective="val_loss",
        max_trials=5,
        executions_per_trial=3,
        overwrite=True,
        directory="deep_learning",
        project_name="config_3"
    )
    tuner = keras_tuner.GridSearch(
        hypermodel=build_model,
        objective="val_loss",
        max_trials=5,
        executions_per_trial=5,
        overwrite=True,
        directory="deep_learning",
        project_name="early_stopping_0.001"
    )
    tuner.search_space_summary()
    outer_cv.search(training_x, val_x, epochs=200, validation_data=(training_y, val_y), callbacks=[early_stopping_cb])