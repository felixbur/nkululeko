""" "
A predictor for SNR - signal-to-noise ratio.
"""

import ast

import numpy as np

from nkululeko.feature_extractor import FeatureExtractor
from nkululeko.utils.util import Util


class SNRPredictor:
    """
    SNRPredictor
    predicting snr

    """

    def __init__(self, df):
        self.df = df
        self.util = Util("snrPredictor")

    def predict(self, split_selection):
        self.util.debug(f"estimating SNR for {split_selection} samples")
        return_df = self.df.copy()
        feats_name = "_".join(ast.literal_eval(self.util.config["DATA"]["databases"]))
        self.feature_extractor = FeatureExtractor(
            self.df, ["snr"], feats_name, split_selection, context=self.util.context
        )
        result_df = self.feature_extractor.extract()
        # replace missing and infinite values by 0
        result_df = result_df.replace([np.inf, -np.inf], np.nan)
        result_df = self.util.handle_nan(
            result_df, context="SNR estimation", strategy="zero"
        )
        pred_snr = result_df.snr * 100
        return_df["snr_pred"] = pred_snr.astype("int") / 100
        return return_df
