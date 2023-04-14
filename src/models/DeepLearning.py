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
    fst_dense_layer = hp.Int("dense_layer_1", min_value=6, max_value=36, step=3) # Multiplied by 4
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

    conv_layer = hp.Int("conv_layer_1", min_value=12, max_value=30, step=3) # Multiplied by 4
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

    second_dense_units = hp.Int("dense_layer_2", min_value=8, max_value=12, step=1) # Multiplied by 4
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
    learning_rate = hp.Float("lr", min_value=1e-3, max_value=1, sampling="log")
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
    cv = KFold(n_splits=4, random_state=random_state, shuffle=True)
    early_stopping_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', min_delta=0.001, patience=3, restore_best_weights=True, start_from_epoch=5, verbose=1)

    outer_cv = inner_cv(keras_tuner.Hyperband)(
        build_model,
        cv,
        save_history=True,
        save_output=False,
        restore_best=True,
        objective="val_loss",
        max_epochs=200,
        factor=6,
        hyperband_iterations=1,
        max_retries_per_trial=0,
        overwrite=True,
        directory="deep_learning",
        project_name="cv_search_space_2",
    )
    # outer_cv = OuterCV(
    #     cv,
    #     keras_tuner.Hyperband,
    #     hypermodel=build_model,
    #     objective="val_loss",
    #     max_epochs=200,
    #     factor=6,
    #     hyperband_iterations=1,
    #     max_retries_per_trial=0,
    #     overwrite=True,
    #     directory="deep_learning",
    #     project_name="config_5",
    # )

    # tuner = keras_tuner.Hyperband(
    #     hypermodel=build_model,
    #     objective="val_loss",
    #     max_epochs=200,
    #     factor=6,
    #     hyperband_iterations=1,
    #     max_retries_per_trial=0,
    #     executions_per_trial=1,
    #     overwrite=True,
    #     directory="deep_learning",
    #     project_name="config_5",
    # )
    # tuner.search_space_summary()
    outer_cv.search(training_x, val_x, epochs=200, validation_data=(training_y, val_y), callbacks=[early_stopping_cb])
    return outer_cv