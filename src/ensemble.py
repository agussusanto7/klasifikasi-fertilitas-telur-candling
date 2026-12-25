"""Ensemble soft voting dari beberapa EggClassifier."""
import numpy as np


class SoftVotingEnsemble:
    """Rata-rata peluang beberapa model; kelas dengan rata-rata tertinggi menang."""

    def __init__(self, classifiers):
        self.classifiers = list(classifiers)

    @staticmethod
    def combine(probs):
        return np.mean(probs, axis=0)

    def predict_proba(self, X):
        return self.combine([clf.predict_proba(X) for clf in self.classifiers])

    def count_params(self):
        return sum(clf.count_params() for clf in self.classifiers)
