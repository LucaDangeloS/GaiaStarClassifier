from enum import Enum
# SVM
from sklearn import svm
# kNN
from sklearn.neighbors import KNeighborsClassifier

# User distance as a parameter?
# Parameters to get are:
# Effective Temperature (teff)
# Logarithm of the stellar surface gravity (logg)
# Global metallicity (Fe)
# Abundance of alpha-elements (alpha/Fe)


MODELS = Enum('kNN', 'DecisionTree_CART', 'SVM_rbf', 'SVM_poly', 'SVM_sigmoid', 'CNN', 'RNN', 'MLP' )

class IntelligentModel:
    _model = None


    def __init__(self, model: MODELS):
        self._model = model

    def train(self, input, target):
        pass