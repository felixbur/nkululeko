""" "
A predictor for PESQ - Perceptual Evaluation of Speech Quality.
"""

import ast

import numpy as np

from nkululeko.feature_extractor import FeatureExtractor
from nkululeko.utils.util import Util


class PESQPredictor:
    """
    PESQPredictor
    predicting PESQ

    """

    def __init__(self, df):
        self.df = df
        self.util = Util("pesqPredictor")

    def predict(self, split_selection):
        self.util.debug(f"estimating PESQ for {split_selection} samples")
        return_df = self.df.copy()
        feats_name = "_".join(ast.literal_eval(self.util.config["DATA"]["databases"]))
        self.feature_extractor = FeatureExtractor(
            self.df, ["squim"], feats_name, split_selection, context=self.util.context
        )
        result_df = self.feature_extractor.extract()
        # replace missing and infinite values by 0
        result_df = result_df.replace([np.inf, -np.inf], np.nan)
        result_df = self.util.handle_nan(
            result_df, context="PESQ estimation", strategy="zero"
        )
        pred_vals = result_df.pesq * 100
        return_df["pesq_pred"] = pred_vals.astype("int") / 100
        return return_df
