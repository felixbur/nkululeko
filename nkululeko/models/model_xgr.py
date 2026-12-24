# xgrmodel.py

from xgboost.sklearn import XGBRegressor

from nkululeko.models.model import Model
from nkululeko.models.model_xgb import get_xgb_params


class XGR_model(Model):
    """An XGBoost regression model"""

    def __init__(self, df_train, df_test, feats_train, feats_test):
        super().__init__(df_train, df_test, feats_train, feats_test)
        self.name = "xgr"
        self.is_classifier = False
        # set up the regressor
        self.clf = XGBRegressor(**get_xgb_params(self.util, self._tuning_params()))
