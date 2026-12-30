import configparser

import numpy as np
import pandas as pd
import pytest

from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.models.model_tree import Tree_model
from nkululeko.models.model_xgb import XGB_model
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.util import Util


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


class TestTuning:
    """[MODEL] tuning_params searches for the best parameters (#527)."""

    def _model(self, tmp_path, options, model_class=XGB_model, traindevtest=False):
        config = configparser.ConfigParser()
        config.read_dict(
            {
                "EXP": {
                    "root": str(tmp_path),
                    "name": "exp",
                    "type": "classification",
                    "traindevtest": str(traindevtest),
                },
                "DATA": {"target": "emotion", "databases": "['db']"},
                "FEATS": {"type": "['os']"},
                "MODEL": {"type": "xgb", "n_jobs": "1", **options},
            }
        )
        context = ExperimentContext(config=config, module="test")
        context.labels = ["anger", "joy"]
        rng = np.random.default_rng(0)
        feats = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
        # the classes depend on two features, so that depth 1 is not enough
        labels = pd.DataFrame({"emotion": ((feats.a > 0) ^ (feats.b > 0)).astype(int)})
        with use_context(context):
            model = model_class(labels[:90], labels[90:], feats[:90], feats[90:])
        return model, context

    def _train(self, tmp_path, options, **kwargs):
        model, context = self._model(tmp_path, options, **kwargs)
        with use_context(context):
            model.train()
            predictions, probas = model.get_predictions()
        assert len(predictions) == len(probas) == 30
        return model.clf

    @pytest.mark.parametrize(
        "parameter, values, others",
        [
            # read by the constructor, which expects a single value
            ("max_depth", [1, 4], {}),
            ("n_estimators", [1, 30], {"max_depth": "2"}),
            ("learning_rate", [0.0001, 0.3], {}),
            ("subsample", [0.1, 1.0], {}),
            # not read by the constructor
            ("gamma", [0, 1000], {}),
        ],
    )
    def test_best_value_is_used(self, tmp_path, parameter, values, others):
        options = {
            "tuning_params": f"['{parameter}']",
            parameter: str(values),
            "scoring": "recall_macro",
            **others,
        }
        clf = self._train(tmp_path, options)
        assert [p[parameter] for p in clf.cv_results_["params"]] == values
        best = clf.best_params_[parameter]
        assert best == (0 if parameter == "gamma" else values[1])
        assert clf.best_estimator_.get_params()[parameter] == best
        for name, value in others.items():
            assert clf.best_estimator_.get_params()[name] == int(value)

    @pytest.mark.parametrize("traindevtest", [True, False])
    def test_with_early_stopping_and_class_weight(self, tmp_path, traindevtest):
        options = {
            "tuning_params": "['max_depth']",
            "max_depth": "[1, 4]",
            "scoring": "recall_macro",
            "early_stopping_rounds": "3",
            "class_weight": "True",
        }
        clf = self._train(tmp_path, options, traindevtest=traindevtest)
        assert clf.best_params_ == {"max_depth": 4}
        assert clf.best_estimator_.best_iteration < 99

    def test_without_scoring(self, tmp_path):
        options = {"tuning_params": "['max_depth']", "max_depth": "[1, 4]"}
        with pytest.raises(NkululukoError, match="no scoring"):
            self._train(tmp_path, options)

    def test_without_tuning(self, tmp_path):
        clf = self._train(tmp_path, {"max_depth": "3", "n_estimators": "7"})
        assert (clf.max_depth, clf.n_estimators) == (3, 7)
        assert not hasattr(clf, "best_params_")

    @pytest.mark.parametrize("model_class", [XGB_model, Tree_model])
    @pytest.mark.parametrize("option", ["logo", "k_fold_cross"])
    def test_warning_with_cross_validation(
        self, tmp_path, monkeypatch, model_class, option
    ):
        options = {
            "tuning_params": "['max_depth']",
            "max_depth": "[1, 4]",
            "scoring": "recall_macro",
            option: "3",
        }
        model, context = self._model(tmp_path, options, model_class=model_class)
        for df in (model.df_train, model.df_test):
            df["speaker"] = [f"speaker_{i % 6}" for i in range(len(df))]
        warnings = []
        monkeypatch.setattr(
            Util, "warn", lambda self, message: warnings.append(message)
        )
        with use_context(context):
            model.train()
        assert f"[MODEL] tuning_params has no effect with {option}" in warnings
