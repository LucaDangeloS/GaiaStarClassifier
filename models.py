from enum import Enum

DATASET_HD = "/mnt/2AB22067B2203A29/dataset"

MODELS = Enum('kNN', 'DecisionTree', 'SVM', 'CNN' )

class IntelligentModel:
    _model = None


    def __init__(self, model: MODELS):
        self._model = model

    def train(self, input, target):
        pass