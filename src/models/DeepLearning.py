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



def train(training_x, val_x, training_y, val_y):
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
        project_name="early_stopping_0.001"
    )
    # tuner = keras_tuner.GridSearch(
    #     hypermodel=build_model,
    #     objective="val_loss",
    #     max_trials=5,
    #     executions_per_trial=5,
    #     overwrite=True,
    #     directory="deep_learning",
    #     project_name="early_stopping_0.001"
    # )
    outer_cv.search_space_summary()
    outer_cv.search(training_x, val_x, epochs=200, validation_data=(training_y, val_y), callbacks=[early_stopping_cb])