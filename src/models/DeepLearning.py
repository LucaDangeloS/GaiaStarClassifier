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
    fst_dense_filters = hp.Int("dense_filters_1", min_value=16, max_value=128, step=8)
    fst_max_pool_size = hp.Int("max_pool_size_1", min_value=2, max_value=16, step=1)
    model.add(
        Dense(
            fst_dense_filters,
            activation="relu"
        ),
    )
    model.add(
        MaxPooling1D(
            pool_size=fst_max_pool_size,
        )
    )

    conv_filter = hp.Int("conv_filters_2", min_value=4, max_value=32, step=2)
    conv_size = hp.Int("conv_kernel_size_1", min_value=1, max_value=15, step=1)
    model.add(
        Conv1D(
            conv_filter, 
            conv_size, 
            padding="same", 
            activation="relu"
        )
    )
    model.add(
        MaxPooling1D(
            pool_size=15,
        )
    )
    dense_units = hp.Int("dense_units_2", min_value=4, max_value=60, step=4)

    model.add(
            Dense(
            units=dense_units,
            activation="relu",
        )
    )
    res = dense_units // 4
    tmp = 80

    # Reshape to be (x, 4)
    model.add(Reshape((tmp * res, 4)))

    model.add(
        MaxPooling1D(
            pool_size=tmp * res,
        )
    )

    # Define the optimizer learning rate as a hyperparameter.
    learning_rate = hp.Float("lr", min_value=1e-5, max_value=1, sampling="log")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae", "mse"],
    )

    # print("Hyperparameters:")
    # print(f"filters_1={hp.get('filters_1')}")
    # print(f"pool_size_1={hp.get('pool_size_1')}")
    # print(f"filters_2={hp.get('filters_2')}")
    # print(f"kernel_size_1={hp.get('kernel_size_1')}")
    # print(f"units_2={dense_units}")
    # print(f"lr={learning_rate}")

    return model



def train(training_x, val_x, training_y, val_y, random_state=None):
    # Hyperband ?
    cv = KFold(n_splits=10, shuffle=True, random_state=random_state)
    early_stopping_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', min_delta=0.001, patience=3, restore_best_weights=True, start_from_epoch=5, verbose=1)

    outer_cv = OuterCV(
        cv,
        keras_tuner.GridSearch,
        hypermodel=build_model,
        objective="val_loss",
        max_trials=5,
        executions_per_trial=3,
        overwrite=True,
        directory="deep_learning",
        project_name="config_4",
        multiprocess=True,
    )
    tuner = keras_tuner.GridSearch(
        hypermodel=build_model,
        objective="val_loss"
    )
    tuner.search_space_summary()
    outer_cv.search(training_x, val_x, epochs=200, validation_data=(training_y, val_y), callbacks=[early_stopping_cb])