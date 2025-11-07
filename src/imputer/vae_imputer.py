import os

import numpy as np
import torch
from sklearn.base import TransformerMixin
from sklearn.impute import SimpleImputer

from src.utils.constants import *


class VAEImputer(TransformerMixin):
    def __init__(self, model_name: str, verbose: bool = True) -> None:
        self.model = None
        self.verbose = verbose

        self.load_model(model_name=model_name)

    def load_model(self, model_name: str) -> None:
        self.model_name = model_name
        self.model_path = os.path.join(MODEL_PATH, self.model_name)

        model = torch.load(self.model_path)
        model.eval()
        self.model = model

        if self.verbose:
            print(f"VAEImputer: Loaded model from path: {self.model_path}")

    def fit(self, X, y):
        return self

    def transform(self, X):
        sklearn_imputer = SimpleImputer(strategy="constant", fill_value=0)
        nan_mask = np.isnan(X)
        X = sklearn_imputer.fit_transform(X)
        X_ = torch.Tensor(X)
        recon_outputs, mu, logvar = self.model(X_)
        recon_x = recon_outputs.detach().cpu().numpy()
        X[nan_mask] = recon_x[nan_mask]

        return X

    def fit_transform(self, X):
        return self.transform(X)
