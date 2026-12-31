import configparser

import numpy as np
import pandas as pd
import pytest

from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.models.model_knn import KNN_model
from nkululeko.models.model_knn_reg import KNN_reg_model
from nkululeko.models.model_tree import Tree_model
from nkululeko.models.model_xgb import XGB_model
from nkululeko.models.model_xgr import XGR_model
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


class WithModel:
    """Creates models from real configurations."""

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
        files = pd.Index([f"{i}.wav" for i in range(120)], name="file")
        feats = pd.DataFrame(
            rng.normal(size=(120, 4)), index=files, columns=list("abcd")
        )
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


class TestTuning(WithModel):
    """[MODEL] tuning_params searches for the best parameters (#527)."""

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

    @pytest.mark.parametrize(
        "model_class", [XGB_model, XGR_model, KNN_model, KNN_reg_model]
    )
    def test_switched_off(self, tmp_path, model_class):
        options = {"tuning_params": "False"}
        model, context = self._model(tmp_path, options, model_class=model_class)
        with use_context(context):
            model.train()
        assert not hasattr(model.clf, "best_params_")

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


class TestOptions(WithModel):
    """The documented options reach the model (#522, #530)."""

    @pytest.mark.parametrize("model_class", [XGB_model, XGR_model])
    def test_xgboost(self, tmp_path, model_class):
        options = {
            "n_estimators": "7",
            "max_depth": "3",
            "learning_rate": "0.2",
            "subsample": "0.5",
            "colsample_bytree": "0.25",
        }
        model, _ = self._model(tmp_path, options, model_class=model_class)
        params = model.clf.get_params()
        assert {name: params[name] for name in options} == {
            name: float(value) for name, value in options.items()
        }

    @pytest.mark.parametrize("model_class", [XGB_model, XGR_model])
    def test_xgboost_defaults(self, tmp_path, model_class):
        """Without options, the results are those of XGBoost's own defaults."""
        from xgboost import XGBRegressor

        model, context = self._model(tmp_path, {}, model_class=model_class)
        reference = type(model.clf)(random_state=42)
        feats, labels = model.feats_train.to_numpy(), model.df_train["emotion"]
        with use_context(context):
            model.train()
        np.testing.assert_array_equal(
            model.clf.predict(feats), reference.fit(feats, labels).predict(feats)
        )
        assert isinstance(model.clf, XGBRegressor) == (model_class is XGR_model)

    @pytest.mark.parametrize("model_class", [KNN_model, KNN_reg_model])
    @pytest.mark.parametrize("name", ["weights", "KNN_weights"])
    def test_knn_weights(self, tmp_path, model_class, name):
        options = {name: "distance"}
        model, _ = self._model(tmp_path, options, model_class=model_class)
        assert model.clf.weights == "distance"
        model, _ = self._model(tmp_path, {}, model_class=model_class)
        assert model.clf.weights == "uniform"

    @pytest.mark.parametrize("model_class", [KNN_model, KNN_reg_model])
    def test_knn_weights_wins_over_older_name(self, tmp_path, model_class):
        options = {"weights": "distance", "KNN_weights": "uniform"}
        model, _ = self._model(tmp_path, options, model_class=model_class)
        assert model.clf.weights == "distance"

    def test_tuned_knn_weights(self, tmp_path):
        options = {
            "tuning_params": "['weights']",
            "weights": "['uniform', 'distance']",
            "scoring": "recall_macro",
        }
        clf = self._train(tmp_path, options, model_class=KNN_model)
        assert len(clf.cv_results_["params"]) == 2


@pytest.mark.parametrize("option", ["logo", "k_fold_cross"])
@pytest.mark.parametrize("class_weight", [True, False])
class TestCrossValidation(WithModel):
    def _run(self, tmp_path, monkeypatch, options, model_class):
        model, context = self._model(tmp_path, options, model_class=model_class)
        for df in (model.df_train, model.df_test):
            df["speaker"] = [f"speaker_{i % 6}" for i in range(len(df))]
        fits = []
        fit = type(model.clf).fit

        def spy(clf, feats, labels, **fit_params):
            fits.append((feats, labels, fit_params))
            return fit(clf, feats, labels, **fit_params)

        monkeypatch.setattr(type(model.clf), "fit", spy)
        with use_context(context):
            model.train()
        assert len(fits) == 3
        assert len(model.preds) == 120
        return model, fits

    def test_early_stopping(self, tmp_path, monkeypatch, option, class_weight):
        """Each fold needs its own validation data (#521)."""
        options = {option: "3", "early_stopping_rounds": "3"}
        if class_weight:
            options["class_weight"] = "True"
        model, fits = self._run(tmp_path, monkeypatch, options, XGB_model)
        assert model.clf.best_iteration < 99
        for feats, labels, fit_params in fits:
            (seen, _), (validation, _) = fit_params["eval_set"]
            assert seen is feats
            assert len(validation) == 16 and len(feats) == len(labels) == 64
            # the validation data is not used for training
            rows = {tuple(row) for row in feats}
            assert not rows & {tuple(row) for row in validation}
            assert ("sample_weight" in fit_params) == class_weight

    def test_without_early_stopping(self, tmp_path, monkeypatch, option, class_weight):
        options = {option: "3", "class_weight": str(class_weight)}
        _, fits = self._run(tmp_path, monkeypatch, options, Tree_model)
        for feats, labels, fit_params in fits:
            assert len(feats) == len(labels) == 80
            assert list(fit_params) == (["sample_weight"] if class_weight else [])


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
