""" "
A predictor for STOI - Short-Time Objective Intelligibility (STOI)
"""

import ast

import numpy as np

from nkululeko.feature_extractor import FeatureExtractor
from nkululeko.utils.util import Util


class STOIPredictor:
    """
    STOIPredictor
    predicting STOI Short-Time Objective Intelligibility (STOI)

    """

    def __init__(self, df):
        self.df = df
        self.util = Util("stoiPredictor")

    def predict(self, split_selection):
        self.util.debug(f"estimating STOI for {split_selection} samples")
        return_df = self.df.copy()
        feats_name = "_".join(ast.literal_eval(self.util.config["DATA"]["databases"]))
        self.feature_extractor = FeatureExtractor(
            self.df, ["squim"], feats_name, split_selection, context=self.util.context
        )
        result_df = self.feature_extractor.extract()
        # replace missing and infinite values by 0
        result_df = result_df.replace([np.inf, -np.inf], np.nan)
        result_df = self.util.handle_nan(
            result_df, context="STOI estimation", strategy="zero"
        )
        pred_vals = result_df.stoi * 100
        return_df["stoi_pred"] = pred_vals.astype("int") / 100
        return return_df
