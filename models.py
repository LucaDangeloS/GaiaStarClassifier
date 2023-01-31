from enum import Enum

MODELS = Enum('kNN', 'DecisionTree', 'SVM', 'CNN' )

class IntelligentModel:
    _model = None


    def __init__(self, model: MODELS):
        self._model = model

    def train(self, input, target):
        pass