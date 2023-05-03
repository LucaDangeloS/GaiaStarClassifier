import keras
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, concatenate, InputLayer, Dropout, AveragePooling1D, Reshape, GlobalMaxPooling1D
from tensorflow.keras.models import Model
import tensorflow as tf
import keras_tuner
from tensorflow import keras
from keras_tuner_cv.outer_cv import OuterCV
from keras_tuner_cv.inner_cv import inner_cv
from sklearn.model_selection import KFold

# Deep Learning
def build_model(hp):
    model = keras.Sequential()

    model.add(InputLayer(input_shape=(2401, 1)))
    fst_dense_layer = hp.Int("dense_layer_1", min_value=12, max_value=24, step=3) # Multiplied by 4
    model.add(
        Dense(
            fst_dense_layer * 4,
            activation="relu"
        ),
    )
    model.add(
        MaxPooling1D(
            pool_size=fst_dense_layer,
        )
    )

    conv_layer = hp.Int("conv_layer_1", min_value=15, max_value=27, step=3) # Multiplied by 4
    model.add(
        Conv1D(
            conv_layer * 4, 
            conv_layer, 
            padding="same", 
            activation="relu"
        )
    )
    model.add(
        MaxPooling1D(
            pool_size=15,
        )
    )

    second_dense_units = hp.Int("dense_layer_2", min_value=9, max_value=13, step=1) # Multiplied by 4
    model.add(
            Dense(
            units=second_dense_units * 4,
            activation="relu",
        )
    )
    # Get the input output shape of the previous layer
    input_shape = model.layers[-1].output_shape
    tmp1 = input_shape[2] // 4
    tmp2 = input_shape[1]
    # Reshape to be (x, 4)
    model.add(Reshape((tmp1 * tmp2, 4)))

    model.add(
        MaxPooling1D(
            pool_size=tmp1 * tmp2,
        )
    )

    # Define the optimizer learning rate as a hyperparameter.
    learning_rate = hp.Float("lr", min_value=1e-3, max_value=1e-1, sampling="log")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae", "mse"],
    )

    return model


def build_model_focused(hp):
    model = keras.Sequential()

    model.add(InputLayer(input_shape=(2401, 1)))
    fst_dense_layer = hp.Int("dense_layer_1", min_value=19, max_value=23, step=1) # Multiplied by 4
    model.add(
        Dense(
            fst_dense_layer * 4,
            activation="relu"
        ),
    )
    model.add(
        MaxPooling1D(
            pool_size=fst_dense_layer,
        )
    )

    conv_layer = hp.Int("conv_layer_1", min_value=12, max_value=26, step=1) # Multiplied by 4
    model.add(
        Conv1D(
            conv_layer * 4, 
            conv_layer, 
            padding="same", 
            activation="relu"
        )
    )
    model.add(
        MaxPooling1D(
            pool_size=15,
        )
    )

    second_dense_units = hp.Int("dense_layer_2", min_value=6, max_value=13, step=1) # Multiplied by 4
    model.add(
            Dense(
            units=second_dense_units * 4,
            activation="relu",
        )
    )
    # Get the input output shape of the previous layer
    input_shape = model.layers[-1].output_shape
    tmp1 = input_shape[2] // 4
    tmp2 = input_shape[1]
    # Reshape to be (x, 4)
    model.add(Reshape((tmp1 * tmp2, 4)))

    model.add(
        MaxPooling1D(
            pool_size=tmp1 * tmp2,
        )
    )

    # Define the optimizer learning rate as a hyperparameter.
    learning_rate = hp.Float("lr", min_value=1e-2, max_value=1e-1, sampling="log", step=5)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae", "mse"],
    )

    return model


def train(training_x, val_x, training_y, val_y, build_model_fn, iteration, random_state=None):
    cv = KFold(n_splits=8, random_state=random_state, shuffle=True)
    early_stopping_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', 
        min_delta=0.0005, patience=3, 
        restore_best_weights=True, start_from_epoch=0, 
        verbose=1
    )

    outer_cv = inner_cv(keras_tuner.Hyperband)(
        build_model_fn,
        cv,
        save_history=True,
        save_output=False,
        restore_best=True,

        objective="val_loss",
        max_epochs=200,
        factor=3,
        seed=random_state,
        hyperband_iterations=2,
        max_retries_per_trial=1,
        # overwrite=True,
        directory="deep_learning",
        project_name=f"cv_search_space_{iteration}"
    )

    # outer_cv = OuterCV(
    #     cv,
    #     keras_tuner.Hyperband,
    #     hypermodel=build_model_fn,
    #     objective="val_loss",
    #     max_epochs=200,
    #     factor=3,
    #     seed=random_state,
    #     hyperband_iterations=1,
    #     max_retries_per_trial=0,
    # #     overwrite=True,
    #     directory="deep_learning",
    #     project_name="cv_search_space_1",
    # )

    # tuner = keras_tuner.Hyperband(
    #     hypermodel=build_model_fn,
    #     objective="val_loss",
    #     max_epochs=200,
    #     factor=3,
        # seed=random_state,
    #     hyperband_iterations=1,
    #     max_retries_per_trial=0,
    #     executions_per_trial=1,
    #     directory="deep_learning",
    #     project_name="config_5",
    # )

    # Bayesian
    # outer_cv = inner_cv(keras_tuner.BayesianOptimization)(
    #     build_model_fn,
    #     cv,
    #     save_history=True,
    #     save_output=False,
    #     restore_best=True,

    #     objective="val_loss",
    #     alpha=0.0001,
    #     beta=2.6,
    #     seed=random_state,
    #     directory="deep_learning",
    #     project_name="cv_search_space_4"
    # )

    outer_cv.search(training_x, val_x, epochs=200, validation_data=(training_y, val_y), callbacks=[early_stopping_cb])
    return outer_cv


def train_bayesian(training_x, val_x, training_y, val_y, build_model_fn, iteration, random_state=None):
    cv = KFold(n_splits=8, random_state=random_state, shuffle=True)
    early_stopping_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', 
        min_delta=0.0005, patience=3, 
        restore_best_weights=True, start_from_epoch=1, 
        verbose=1
    )

    outer_cv = inner_cv(keras_tuner.BayesianOptimization)(
        build_model_fn,
        cv,
        save_history=True,
        save_output=False,
        restore_best=True,

        objective="val_loss",
        alpha=0.0001,
        beta=2.6,
        seed=random_state,
        directory="deep_learning",
        project_name=f"cv_search_space_{iteration}"
    )

    outer_cv.search(training_x, val_x, epochs=200, validation_data=(training_y, val_y), callbacks=[early_stopping_cb])
    return outer_cv