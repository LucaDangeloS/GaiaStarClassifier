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

from preprocessing import *

load_dotenv()
client = WebClient(token=os.getenv("PUSH_TOKEN"))

RANDOM_STATE = 42


# Load the data
DATASET_FILE = os.getenv("DATASET_FILE")

data = load_processed_data(DATASET_FILE)
# Load and ready model
model_data = DataLoader()
model_data.load_data(data)
model_data.train_test_split(random_state=RANDOM_STATE)


# Deep Learning approach
from models.DeepLearning import build_model, train
import keras_tuner

hp = keras_tuner.HyperParameters()
model = build_model(hp)
model.build(input_shape=(None, 2401, 1))
model.summary()



from models.DeepLearning import build_large_model

hp2 = keras_tuner.HyperParameters()
model2 = build_large_model(hp2)
model2.build(input_shape=(None, 2401, 1))
model2.summary()







#####################
try:
    resulting_models = train(
        model_data.x_train[:, :, 0],
        model_data.y_train,
        model_data.x_test[:, :, 0],
        model_data.y_test,
        build_large_model,
        2,
        random_state=RANDOM_STATE,
    )
    notification = {
        "channel": os.getenv("PUSH_CONVERSATION_ID"),
        "text": "Finished training large model"
    }
except Exception as e:
    notification = {
        "channel": os.getenv("PUSH_CONVERSATION_ID"),
        "text": "Error training large model"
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
    resulting_models = train_bayesian(
        model_data.x_train[:, :, 0],
        model_data.y_train,
        model_data.x_test[:, :, 0],
        model_data.y_test,
        build_large_model,
        3,
        random_state=RANDOM_STATE,
    )
    notification = {
        "channel": os.getenv("PUSH_CONVERSATION_ID"),
        "text": "Finished training large model 2"
    }
except Exception as e:
    notification = {
        "channel": os.getenv("PUSH_CONVERSATION_ID"),
        "text": "Error training large model 2"
    }
    print(f"Error: {e}")

try:
    client.chat_postMessage(
        **notification
    )
except SlackApiError as e:
    print(f"Error: {e}")