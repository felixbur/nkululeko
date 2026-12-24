import configparser

import numpy as np
import pandas as pd
import pytest

from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.models.model_xgb import XGB_model


class DummyUtil:
    def config_val(self, section, key, default):
        return default

    def debug(self, msg):
        pass


class DummyModel(XGB_model):
    def __init__(self, df_train, df_test, feats_train, feats_test):
        # Patch util before calling super().__init__
        self.util = DummyUtil()
        self.target = "label"
        super().__init__(df_train, df_test, feats_train, feats_test)
        self.util = DummyUtil()
        self.target = "label"


@pytest.fixture
def dummy_data():
    df_train = pd.DataFrame({"label": [0, 1], "f1": [1.0, 2.0]})
    df_test = pd.DataFrame({"label": [0, 1], "f1": [1.5, 2.5]})
    feats_train = df_train[["f1"]]
    feats_test = df_test[["f1"]]
    return df_train, df_test, feats_train, feats_test


def test_get_type_returns_xgb(dummy_data):
    df_train, df_test, feats_train, feats_test = dummy_data
    model = DummyModel(df_train, df_test, feats_train, feats_test)
    assert model.get_type() == "xgb"


@pytest.mark.parametrize(
    "n_classes, options, expected",
    [
        (2, {}, "logloss"),
        (3, {}, "mlogloss"),
        (3, {"eval_metric": "merror"}, "merror"),
    ],
)
def test_early_stopping_metric_fits_number_of_classes(
    tmp_path, n_classes, options, expected
):
    """logloss, the former default, crashes with three classes (#515)."""
    config = configparser.ConfigParser()
    config["EXP"] = {"root": str(tmp_path), "name": "exp"}
    config["DATA"] = {"databases": "['db']", "target": "emotion"}
    config["FEATS"] = {"type": "['os']"}
    config["MODEL"] = {"type": "xgb", "early_stopping_rounds": "2", **options}
    df = pd.DataFrame({"emotion": np.arange(60) % n_classes})
    feats = pd.DataFrame(np.random.default_rng(0).random((60, 3)))

    with use_context(ExperimentContext(config=config)):
        model = XGB_model(df, df, feats, feats)
        model.train()

    assert model.clf.eval_metric == expected
    assert model.clf.predict_proba(feats).shape == (60, n_classes)
