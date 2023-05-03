#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from sklearn.experimental import enable_iterative_imputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score
import os
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from models.DeepLearning import train_bayesian
from models.DeepLearning import build_model, train, build_model_focused
import keras_tuner

from preprocessing import *

load_dotenv()
client = WebClient(token=os.getenv("PUSH_TOKEN"))
RANDOM_STATE = 42
DATASET_FILE = os.getenv("DATASET_FILE")

def notify(client, message):
    try:
        client.chat_postMessage(
            **message
        )
    except SlackApiError as e:
        print(f"Error: {e}")

def main():
    # Load the data
    data = load_processed_data(DATASET_FILE)
    # Load and ready model
    model_data = DataLoader()
    model_data.load_data(data)
    model_data.train_test_split(random_state=RANDOM_STATE)


    hp = keras_tuner.HyperParameters()
    model = build_model(hp)
    model.build(input_shape=(None, 2401, 1))
    model.summary()


    hp2 = keras_tuner.HyperParameters()
    model2 = build_model_focused(hp2)
    model2.build(input_shape=(None, 2401, 1))
    model2.summary()

    #####################

    try:
        resulting_models = train_bayesian(
            model_data.x_train[:, :, 0],
            model_data.y_train,
            model_data.x_test[:, :, 0],
            model_data.y_test,
            build_model,
            3,
            random_state=RANDOM_STATE,
        )
        notification = {
            "channel": os.getenv("PUSH_CONVERSATION_ID"),
            "text": "Finished training bayesian broad model"
        }
    except Exception as e:
        notification = {
            "channel": os.getenv("PUSH_CONVERSATION_ID"),
            "text": f"Error training bayesian broad model: \n{e}"
        }
        print(f"Error: {e}")

    try:
        client.chat_postMessage(
            **notification
        )
    except SlackApiError as e:
        print(f"Error: {e}")


    #####################
    try:
        resulting_models = train(
            model_data.x_train[:, :, 0],
            model_data.y_train,
            model_data.x_test[:, :, 0],
            model_data.y_test,
            build_model_focused,
            4,
            random_state=RANDOM_STATE,
        )
        notification = {
            "channel": os.getenv("PUSH_CONVERSATION_ID"),
            "text": "Finished training focused model"
        }
    except Exception as e:
        notification = {
            "channel": os.getenv("PUSH_CONVERSATION_ID"),
            "text": f"Error training focused model: \n{e}"
        }
        print(f"Error: {e}")

    notify(client, notification)

    #####################
    try:
        resulting_models = train_bayesian(
            model_data.x_train[:, :, 0],
            model_data.y_train,
            model_data.x_test[:, :, 0],
            model_data.y_test,
            build_model_focused,
            5,
            random_state=RANDOM_STATE,
        )
        notification = {
            "channel": os.getenv("PUSH_CONVERSATION_ID"),
            "text": "Finished training bayesian focused model"
        }
    except Exception as e:
        notification = {
            "channel": os.getenv("PUSH_CONVERSATION_ID"),
            "text": f"Error training bayesian focused model: \n{e}"
        }
        print(f"Error: {e}")

    notify(client, notification)

if __name__ == "__main__":
    try:
        notify(client, {
            "channel": os.getenv("PUSH_CONVERSATION_ID"),
            "text": "Beginning training"
        })
        main()
    except Exception as e:
        print(f"Error: {e}")
        notify(client, {
            "channel": os.getenv("PUSH_CONVERSATION_ID"),
            "text": f"Error: {e}"
        })
