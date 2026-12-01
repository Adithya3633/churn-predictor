"""Custom transformer kept inside the saved pipeline so inference matches training."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .schema import ADDONS


class AddFeatures(BaseEstimator, TransformerMixin):
    """Adds `num_addons`: how many optional services the customer pays for."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X["num_addons"] = (X[ADDONS] == "Yes").sum(axis=1)
        return X
