"""Tests for the ONNX bundle: real conversion and real ONNX Runtime inference."""

import configparser
import json
import os
import pickle
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn import preprocessing

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")
pytest.importorskip("onnxmltools")

from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.infer import (
    _extract_features,
    _load_bundle,
    _predict_from_bundle,
    _setup_context,
)
from nkululeko.onnx_bundle import (
    BundleError,
    export_onnx_bundle,
    load_onnx_bundle,
    predict_onnx,
)
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.util import Util

COLUMNS = [f"feature_{i}" for i in range(12)]
# config order, on purpose not the alphabetical order of the label encoder
LABELS = ["neutral", "anger", "fear"]
SCALERS = {
    "standard": preprocessing.StandardScaler,
    "robust": preprocessing.RobustScaler,
    "minmax": preprocessing.MinMaxScaler,
    "maxabs": preprocessing.MaxAbsScaler,
}


def _model_class(name):
    from nkululeko.models import (
        model_bayes,
        model_knn,
        model_knn_reg,
        model_lin_reg,
        model_svm,
        model_svr,
        model_tree,
        model_tree_reg,
        model_xgb,
        model_xgr,
    )

    if name in ("mlp", "mlp_reg"):
        pytest.importorskip("torch")
        from nkululeko.models.model_mlp import MLPModel
        from nkululeko.models.model_mlp_regression import MLP_Reg_model

        return MLPModel if name == "mlp" else MLP_Reg_model
    return {
        "bayes": model_bayes.Bayes_model,
        "knn": model_knn.KNN_model,
        "knn_reg": model_knn_reg.KNN_reg_model,
        "lin_reg": model_lin_reg.Lin_reg_model,
        "svm": model_svm.SVM_model,
        "svr": model_svr.SVR_model,
        "tree": model_tree.Tree_model,
        "tree_reg": model_tree_reg.Tree_reg_model,
        "xgb": model_xgb.XGB_model,
        "xgr": model_xgr.XGR_model,
    }[name]


class Trained:
    """A trained nkululeko model plus what the bundle needs of an experiment."""

    def __init__(self, root, name, scale="standard", n_classes=3, model=None):
        self.classification = name in ("svm", "xgb", "knn", "tree", "bayes", "mlp")
        self.scale = scale
        self.feats_type = ["os"]
        labels = LABELS[:n_classes]
        config = configparser.ConfigParser()
        config.read_dict(
            {
                "EXP": {
                    "root": str(root),
                    "name": "exp",
                    "type": ("classification" if self.classification else "regression"),
                },
                "DATA": {"target": "emotion", "databases": "['db']"},
                "FEATS": {"type": "['os']", "set": "eGeMAPSv02"},
                "MODEL": {
                    "type": name,
                    "n_jobs": "1",
                    "device": "cpu",
                    "layers": "[16, 8]",
                    "drop": "0.3",
                    "random_seed": "1",
                    **(model or {}),
                },
            }
        )
        self.context = ExperimentContext(config=config, module="test")
        self.context.labels = labels
        self.util = Util("test", context=self.context)

        raw = self._raw(np.random.default_rng(0), 160)
        score = (raw / raw.std()).iloc[:, :4].sum(axis=1)
        if self.classification:
            target = pd.qcut(score, n_classes, labels=labels).astype(str)
            self.encoder = preprocessing.LabelEncoder().fit(target)
            target = self.encoder.transform(target)
        else:
            self.encoder = None
            target = score / 10
        labels_df = pd.DataFrame({"emotion": target})
        train, self.held_out = raw[:120], raw[120:].copy()
        self.held_out.iloc[3, 2] = np.nan
        self.df_test = labels_df[120:]
        self.scaler = SCALERS[scale]().fit(train.values) if scale else None

        with use_context(self.context):
            self.model = _model_class(name)(
                labels_df[:120],
                self.df_test,
                self._prepare(train),
                self._prepare(self.held_out),
            )
            self.model.set_id(0, 0)
            for _ in range(3 if self.model.is_ann() else 1):
                self.model.train()
        self.expr = SimpleNamespace(
            name="exp",
            feats_train=self._prepare(train),
            scaler_feats=(
                SimpleNamespace(scaler=self.scaler, scaler_type=scale)
                if scale
                else None
            ),
            label_encoder=self.encoder,
            runmgr=SimpleNamespace(get_best_model=lambda: self.model),
        )

    @staticmethod
    def _raw(rng, n):
        # features on very different scales, as with openSMILE
        raw = rng.normal(size=(n, 12)) * np.logspace(-2, 3, 12) + 5
        return pd.DataFrame(raw.astype(np.float32), columns=COLUMNS)

    def _prepare(self, feats):
        values = self.scaler.transform(feats.values) if self.scaler else feats.values
        return pd.DataFrame(values, index=feats.index, columns=COLUMNS).fillna(0)

    def export(self, path):
        with use_context(self.context):
            return export_onnx_bundle(
                self.expr,
                self.util,
                str(path),
                self.context.labels,
                self.feats_type,
                self.scale,
            )

    def native(self):
        """Predictions of nkululeko itself for the held-out samples."""
        if self.model.is_ann():
            with use_context(self.context):
                predictions, probas = self.model.get_predictions()
            if not self.classification:
                return pd.DataFrame(
                    {"predicted": predictions}, index=self.held_out.index
                )
            names = self.encoder.inverse_transform(list(probas.columns))
            probas = probas.set_axis(names, axis=1)
            predictions = self.encoder.inverse_transform(predictions.astype(int))
            return probas.assign(predicted=predictions)
        bundle = {
            "model_clf": self.model.clf,
            "scaler": self.scaler,
            "label_encoder": self.encoder,
            "feature_schema": {"columns": COLUMNS},
            "manifest": {
                "task": "classification" if self.classification else "regression"
            },
        }
        results = _predict_from_bundle(self.held_out.copy(), bundle, self.util)
        if self.classification:
            # the experiment reports predict(), not the most probable class
            ids = self.model.clf.predict(self._prepare(self.held_out).values)
            results["predicted"] = self.encoder.inverse_transform(ids)
        return results


def _assert_same(actual, expected):
    assert list(actual.columns) == list(expected.columns)
    pd.testing.assert_index_equal(actual.index, expected.index)
    for column in expected.columns:
        if column == "predicted" and expected[column].dtype.kind not in "fi":
            assert list(actual[column]) == list(expected[column])
        else:
            np.testing.assert_allclose(
                actual[column], expected[column], rtol=1e-4, atol=1e-5
            )


@pytest.fixture(scope="module")
def svm_bundle(tmp_path_factory):
    trained = Trained(tmp_path_factory.mktemp("root"), "svm")
    return trained, trained.export(tmp_path_factory.mktemp("bundle"))


@pytest.fixture
def damaged(svm_bundle, tmp_path):
    """Copy the SVM bundle, change its manifest and return how loading fails."""

    def load(change):
        import shutil

        shutil.copytree(svm_bundle[1], tmp_path, dirs_exist_ok=True)
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        change(manifest, tmp_path)
        with pytest.raises(BundleError) as error:
            load_onnx_bundle(str(tmp_path), manifest)
        return str(error.value)

    return load


@pytest.mark.parametrize(
    "name, scale, model",
    [
        ("svm", "standard", None),
        ("svm", "standard", {"kernel": "linear"}),
        ("xgb", "robust", {"n_estimators": "20"}),
        ("xgb", "standard", {"early_stopping_rounds": "2", "eval_metric": "mlogloss"}),
        ("knn", "minmax", None),
        ("knn", "standard", {"K_val": "3"}),
        ("tree", "maxabs", None),
        ("bayes", None, None),
        ("mlp", "standard", None),
        ("mlp", None, {"activation": "tanh", "drop": "False"}),
        ("svr", "standard", {"C_val": "1"}),
        ("xgr", "minmax", None),
        ("knn_reg", "robust", None),
        ("tree_reg", None, None),
        ("lin_reg", "standard", None),
        ("mlp_reg", "robust", None),
    ],
)
def test_same_predictions_as_native_model(tmp_path, name, scale, model):
    trained = Trained(tmp_path / "root", name, scale, model=model)
    bundle_dir = trained.export(tmp_path / "bundle")
    bundle = _load_bundle(bundle_dir)
    # the order of the columns must not matter, nor additional ones
    feats = trained.held_out[COLUMNS[::-1]].assign(unknown=1.0)
    actual = _predict_from_bundle(feats, bundle, trained.util)
    _assert_same(actual, trained.native())
    # a batch of one gives the same as a larger batch
    single = predict_onnx(feats.iloc[3:4], bundle)
    _assert_same(single, actual.iloc[3:4])


@pytest.mark.parametrize("name", ["svm", "xgb", "mlp"])
def test_two_classes(tmp_path, name):
    trained = Trained(tmp_path / "root", name, n_classes=2)
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    _assert_same(predict_onnx(trained.held_out, bundle), trained.native())


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("model", [{"C_val": "0.01"}, {"class_weight": "True"}])
def test_svm_labels_are_those_of_the_experiment(tmp_path, n_classes, model):
    """SVC.predict() can differ from the most probable class."""
    trained = Trained(tmp_path / "root", "svm", n_classes=n_classes, model=model)
    # many samples between the classes
    feats = trained._raw(np.random.default_rng(1), 600)
    scaled = trained._prepare(feats).values
    clf = trained.model.clf
    expected = clf.predict(scaled)
    assert (expected != clf.predict_proba(scaled).argmax(axis=1)).any()

    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    results = predict_onnx(feats, bundle)

    assert bundle["manifest"]["prediction"] == {"source": "label", "output": "label"}
    assert list(results.predicted) == list(trained.encoder.inverse_transform(expected))
    np.testing.assert_allclose(
        results.drop(columns="predicted"), clf.predict_proba(scaled), atol=1e-5
    )


@pytest.mark.parametrize(
    "name, parameter, values",
    [
        ("svm", "C", "[0.1, 1]"),
        ("knn", "n_neighbors", "[3, 5]"),
        ("xgr", "n_estimators", "[5, 10]"),
        ("knn_reg", "n_neighbors", "[3, 5]"),
    ],
)
def test_tuned_model(tmp_path, name, parameter, values):
    """[MODEL] tuning_params leaves a GridSearchCV object as the model."""
    scoring = "r2" if name in ("xgr", "knn_reg") else "recall_macro"
    options = {
        "tuning_params": f"['{parameter}']",
        parameter: values,
        "scoring": scoring,
    }
    trained = Trained(tmp_path / "root", name, model=options)
    assert hasattr(trained.model.clf, "best_estimator_")
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    _assert_same(predict_onnx(trained.held_out, bundle), trained.native())


def test_manifest(svm_bundle):
    _, bundle_dir = svm_bundle
    files = sorted(os.listdir(bundle_dir))
    assert files == [
        "README.md",
        "feature_schema.json",
        "inference.ini",
        "manifest.json",
        "model.onnx",
    ]
    with open(os.path.join(bundle_dir, "manifest.json")) as f:
        manifest = json.load(f)
    assert manifest["bundle_version"] == "2.0"
    assert manifest["format"] == "onnx"
    # column order of the probabilities, not the order in the configuration
    assert manifest["labels"] == LABELS
    assert manifest["classes"] == [
        {"id": 0, "label": "anger"},
        {"id": 1, "label": "fear"},
        {"id": 2, "label": "neutral"},
    ]
    assert manifest["onnx"]["input"] == {
        "name": "input",
        "dtype": "float32",
        "shape": [None, 12],
    }
    assert manifest["onnx"]["outputs"] == [
        {
            "name": "probabilities",
            "role": "probabilities",
            "kind": "tensor",
            "dtype": "float32",
            "shape": [None, 3],
        },
        {
            "name": "label",
            "role": "label",
            "kind": "tensor",
            "dtype": "int64",
            "shape": [None],
        },
    ]
    assert manifest["prediction"] == {"source": "label", "output": "label"}
    assert manifest["preprocessing"]["embedded"] == ["standard", "impute_zero"]
    assert manifest["features"]["set"] == "eGeMAPSv02"
    assert set(manifest["checksums"]) == set(manifest["artifacts"].values())
    with open(os.path.join(bundle_dir, "feature_schema.json")) as f:
        assert json.load(f) == {"columns": COLUMNS, "num_features": 12}


def test_consumer_without_training_frameworks(svm_bundle, tmp_path):
    """numpy, onnxruntime and the manifest are enough to use a bundle."""
    trained, bundle_dir = svm_bundle
    np.save(tmp_path / "feats.npy", trained.held_out.to_numpy(np.float32))
    script = """
import json, sys
for name in ("nkululeko", "sklearn", "torch", "xgboost", "pandas"):
    sys.modules[name] = None  # importing it fails
import numpy as np, onnxruntime
manifest = json.load(open(sys.argv[1] + "/manifest.json"))
session = onnxruntime.InferenceSession(
    sys.argv[1] + "/" + manifest["artifacts"]["model"],
    providers=["CPUExecutionProvider"],
)
output = session.run(
    [manifest["prediction"]["output"]],
    {manifest["onnx"]["input"]["name"]: np.load(sys.argv[2])},
)[0]
labels = {c["id"]: c["label"] for c in manifest["classes"]}
print(json.dumps([labels[i] for i in output.tolist()]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, bundle_dir, str(tmp_path / "feats.npy")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=True,
    )
    assert json.loads(result.stdout) == list(trained.native().predicted)


class TestExportRefused:
    def _error(self, trained, path):
        with pytest.raises(NkululukoError) as error:
            trained.export(path)
        assert not os.path.exists(path / "manifest.json")
        return str(error.value)

    def test_unsupported_model(self, tmp_path):
        trained = Trained(tmp_path / "root", "svm")
        trained.context.config["MODEL"]["type"] = "gmm"
        assert "type = gmm" in self._error(trained, tmp_path / "bundle")

    def test_model_of_other_task(self, tmp_path):
        trained = Trained(tmp_path / "root", "svm")
        trained.context.config["MODEL"]["type"] = "svr"
        assert "type = svr" in self._error(trained, tmp_path / "bundle")

    @pytest.mark.parametrize("scale", ["speaker", "bins", "powertransformer"])
    def test_unsupported_scaler(self, tmp_path, scale):
        trained = Trained(tmp_path / "root", "svm")
        trained.scale = scale
        assert f"scale = {scale}" in self._error(trained, tmp_path / "bundle")

    @pytest.mark.parametrize("scaler", [None, preprocessing.StandardScaler()])
    def test_missing_scaler(self, tmp_path, scaler):
        trained = Trained(tmp_path / "root", "svm")
        trained.expr.scaler_feats.scaler = scaler
        assert "no fitted scaler" in self._error(trained, tmp_path / "bundle")

    def test_other_scaler_than_in_training(self, tmp_path):
        trained = Trained(tmp_path / "root", "svm")
        for scale in ("minmax", False):
            trained.scale = scale
            error = self._error(trained, tmp_path / "bundle")
            assert "trained with [FEATS] scale = standard" in error

    def test_nan_strategy_without_fill_values(self, tmp_path):
        trained = Trained(tmp_path / "root", "svm", model={"nan_strategy": "mean"})
        assert "[MODEL] nan_strategy" in self._error(trained, tmp_path / "bundle")

    @pytest.mark.parametrize(
        "feats_type", ["praat", "voicesauce", "import", "sptk", "lfcc", "cqcc"]
    )
    def test_feature_nan_strategy_without_fill_values(self, tmp_path, feats_type):
        trained = Trained(tmp_path / "root", "svm")
        trained.context.config["FEATS"]["nan_strategy"] = "median"
        trained.feats_type = [feats_type]
        assert "[FEATS] nan_strategy" in self._error(trained, tmp_path / "bundle")

    def test_classifier_without_probabilities(self, tmp_path):
        from sklearn.svm import SVC

        trained = Trained(tmp_path / "root", "svm")
        trained.model.clf = SVC().fit([[0.0], [1.0]], [0, 1])
        assert "probabilities" in self._error(trained, tmp_path / "bundle")

    def test_class_without_training_samples(self, tmp_path):
        pytest.importorskip("torch")
        trained = Trained(tmp_path / "root", "mlp")
        trained.expr.label_encoder = preprocessing.LabelEncoder().fit(["a", "b"])
        assert "3 classes, but only 2" in self._error(trained, tmp_path / "bundle")

    def test_graph_with_other_predictions(self, tmp_path, monkeypatch):
        trained = Trained(tmp_path / "root", "svr")
        other = Trained(tmp_path / "root", "lin_reg").model.clf
        convert = __import__("nkululeko.onnx_export", fromlist=["x"]).sklearn_to_onnx
        monkeypatch.setattr(
            "nkululeko.onnx_export.sklearn_to_onnx",
            lambda clf, shape: convert(other, shape),
        )
        assert "does not reproduce" in self._error(trained, tmp_path / "bundle")

    def test_graph_with_other_labels(self, tmp_path, monkeypatch):
        """Equal probabilities are not enough for an SVM."""
        import onnx

        trained = Trained(tmp_path / "root", "svm", model={"C_val": "0.01"})
        build = __import__("nkululeko.onnx_export", fromlist=["x"]).build_graph

        def with_argmax(*args):
            graph = build(*args)
            node = next(n for n in graph.graph.node if n.output[0] == "label")
            node.CopyFrom(
                onnx.helper.make_node(
                    "ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0
                )
            )
            return graph

        monkeypatch.setattr("nkululeko.onnx_export.build_graph", with_argmax)
        assert "does not reproduce" in self._error(trained, tmp_path / "bundle")

    def test_directory_of_native_bundle(self, tmp_path):
        trained = Trained(tmp_path / "root", "svm")
        (tmp_path / "scaler.pkl").write_bytes(pickle.dumps(None))
        assert "native bundle" in self._error(trained, tmp_path)


def test_knn_with_duplicates_in_training_data(tmp_path):
    """Equally distant neighbours must not make the export check fail."""
    trained = Trained(tmp_path / "root", "knn_reg", scale=None, model={"K_val": "1"})
    feats = trained.expr.feats_train.values
    values = np.arange(len(feats), dtype=float)
    trained.model.clf.fit(np.vstack([feats, feats[:50]]), np.r_[values, values[:50]])
    trained.model.clf._y[-50:] += 1000
    assert os.path.isfile(
        os.path.join(trained.export(tmp_path / "bundle"), "model.onnx")
    )


class TestOnlyTiedNeighbours:
    """All probed samples have several equally distant neighbours."""

    def _trained(self, tmp_path, name):
        trained = Trained(tmp_path / "root", name, scale=None, model={"K_val": "1"})
        feats = trained.expr.feats_train.values
        labels = trained.model.clf._y.ravel()
        trained.model.clf.fit(np.vstack([feats, feats]), np.r_[labels, labels])
        return trained

    @pytest.mark.parametrize("name", ["knn", "knn_reg"])
    def test_export(self, tmp_path, monkeypatch, name):
        warnings = []
        monkeypatch.setattr(Util, "warn", lambda self, text: warnings.append(text))
        trained = self._trained(tmp_path, name)
        bundle = _load_bundle(trained.export(tmp_path / "bundle"))
        assert any("equally distant" in text for text in warnings)
        assert len(predict_onnx(trained.held_out.fillna(0), bundle)) == 40

    def test_graph_with_other_outputs(self, tmp_path, monkeypatch):
        """What does not depend on the neighbours is still checked."""
        trained = self._trained(tmp_path, "knn")
        other = Trained(tmp_path / "root", "knn", scale=None, n_classes=2).model.clf
        convert = __import__("nkululeko.onnx_export", fromlist=["x"]).sklearn_to_onnx
        monkeypatch.setattr(
            "nkululeko.onnx_export.sklearn_to_onnx",
            lambda clf, shape: convert(other, shape),
        )
        with pytest.raises(NkululukoError, match="does not reproduce"):
            trained.export(tmp_path / "bundle")


def test_config_without_feats_section(tmp_path):
    trained = Trained(tmp_path / "root", "svm")
    trained.context.config.remove_section("FEATS")
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    assert bundle["config"]["FEATS"]["set"] == "eGeMAPSv02"


def test_training_targets_are_not_exported(tmp_path):
    """The "labels" of a regression experiment are its training targets."""
    trained = Trained(tmp_path / "root", "svr")
    trained.context.labels = [0.123456789, 0.5]
    trained.context.config["DATA"]["target_divide_by"] = "10"
    bundle_dir = trained.export(tmp_path / "bundle")
    for name in ("manifest.json", "inference.ini", "README.md"):
        with open(os.path.join(bundle_dir, name)) as f:
            assert "0.123456789" not in f.read()
    manifest = _load_bundle(bundle_dir)["manifest"]
    assert "labels" not in manifest and "classes" not in manifest
    assert manifest["prediction"] == {"source": "value", "output": "value"}
    assert manifest["onnx"]["outputs"][0]["shape"] == [None, 1]
    assert manifest["target_divide_by"] == 10


def test_local_paths_are_not_exported(tmp_path):
    trained = Trained(tmp_path / "root", "svm")
    checkpoint = str(tmp_path / "private_model")
    trained.context.config["FEATS"]["os.model"] = checkpoint
    trained.context.config["FEATS"]["import_file"] = "['private.csv']"
    bundle_dir = trained.export(tmp_path / "bundle")
    for name in os.listdir(bundle_dir):
        with open(os.path.join(bundle_dir, name), "rb") as f:
            assert b"private" not in f.read()
    bundle = _load_bundle(bundle_dir)
    assert bundle["manifest"]["features"]["omitted_settings"] == ["os.model"]

    with pytest.raises(SystemExit):
        _extract_features(["a.wav"], bundle, trained.util)


@pytest.mark.parametrize(
    "feats_type, options, expected",
    [
        (["os"], {}, {"set": "eGeMAPSv02", "level": "functionals"}),
        (
            ["os"],
            {"level": "frame", "pooling": "['mean']"},
            {"set": "eGeMAPSv02", "level": "frame", "pooling": "['mean']"},
        ),
        (["praat"], {"nan_strategy": "drop"}, {"nan_strategy": "drop"}),
        (["audmodel"], {"wav2vec2.layer": "2"}, {"wav2vec2.layer": "2"}),
        (["wavlm-base"], {"wavlm.layer": "6"}, {"wavlm.layer": "6"}),
        # options of feature types that are not used, or of the training
        (["praat"], {"wavlm.layer": "6", "balancing": "smote"}, {}),
    ],
)
def test_feature_settings(tmp_path, feats_type, options, expected):
    """The bundle needs all options that change the extracted features."""
    trained = Trained(tmp_path / "root", "tree")
    trained.feats_type = feats_type
    config = trained.context.config
    config["FEATS"] = {"type": str(feats_type), **options}
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))

    settings = dict(bundle["config"]["FEATS"])
    assert settings.pop("type") == str(feats_type)
    assert settings == expected
    features = bundle["manifest"]["features"]
    assert {key: features.get(key) for key in expected} == expected
    assert not set(options) - set(expected) & set(features)


def test_folder_with_the_name_of_a_setting(tmp_path, monkeypatch):
    """Only values that can be a path are left out as local paths."""
    for name in ("functionals", "2", "my_model"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path)
    trained = Trained(tmp_path / "root", "tree")
    trained.feats_type = ["os", "wavlm-base"]
    settings = {"wavlm.layer": "2", "wavlm.model": "my_model"}
    trained.context.config["FEATS"].update(settings)
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    features = bundle["manifest"]["features"]
    assert features["omitted_settings"] == ["wavlm.model"]
    assert (features["level"], features["wavlm.layer"]) == ("functionals", "2")


class TestSamplingRate:
    def _rate(self, tmp_path, rates):
        import audiofile

        files = []
        for i, rate in enumerate(rates):
            files.append(str(tmp_path / f"{i}.wav"))
            if rate:
                audiofile.write(files[-1], np.zeros(100, np.float32), rate)
        trained = Trained(tmp_path / "root", "tree")
        index = pd.Index(files, name="file")
        trained.expr.df_train = pd.DataFrame(index=index)
        bundle_dir = trained.export(tmp_path / "bundle")
        return _load_bundle(bundle_dir)["manifest"]["features"]["sampling_rate"]

    @pytest.mark.parametrize(
        "rates, expected",
        [
            ([44100, 44100], 44100),
            ([8000, 16000], None),
            # the second file does not exist
            ([16000, None], None),
            ([], None),
        ],
    )
    def test_rate_of_training_files(self, tmp_path, rates, expected):
        assert self._rate(tmp_path, rates) == expected

    def test_part_of_many_files(self, tmp_path, monkeypatch):
        monkeypatch.setattr("nkululeko.onnx_bundle.RATE_FILES", 2)
        assert self._rate(tmp_path, [8000] * 5) == 8000


def test_two_embeddings_with_the_same_column_names(tmp_path):
    trained = Trained(tmp_path / "root", "tree")
    # two embeddings of six numbers each, and a feature named like a suffix
    names = [*range(6), *range(5), "0.1"]
    trained.expr.feats_train.columns = names
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    columns = bundle["feature_schema"]["columns"]
    assert columns[:6] == ["0", "1", "2", "3", "4", "5"]
    assert columns[6:] == ["0.2", "1.1", "2.1", "3.1", "4.1", "0.1"]

    feats = trained.held_out.set_axis(names, axis=1)
    expected = trained.native()
    _assert_same(predict_onnx(feats, bundle), expected)
    # with the names of the bundle, the order does not matter
    feats = trained.held_out.set_axis(columns, axis=1)[columns[::-1]]
    _assert_same(predict_onnx(feats, bundle), expected)


def test_model_trained_on_a_gpu(tmp_path):
    """The saved run manager has its own configuration with device = cuda."""
    trained = Trained(tmp_path / "root", "mlp")
    config = configparser.ConfigParser()
    config.read_dict(trained.context.config)
    config["MODEL"]["device"] = "cuda"
    context = SimpleNamespace(config=config)

    def get_best_model():
        assert config["MODEL"]["device"] == "cpu"
        return trained.model

    trained.expr.runmgr = SimpleNamespace(
        context=context, get_best_model=get_best_model
    )
    trained.export(tmp_path / "bundle")


def test_labels_with_umlauts(tmp_path, monkeypatch):
    """The files are UTF-8, whatever the default encoding of the system is."""
    import builtins

    trained = Trained(tmp_path / "root", "svm")
    trained.encoder.classes_ = np.array(["fröhlich", "traurig", "wütend"])
    trained.context.labels = ["wütend", "fröhlich", "traurig"]
    open_file = builtins.open

    def open_ascii(file, mode="r", *args, **kwargs):
        if "b" not in mode and len(args) < 2:
            kwargs["encoding"] = kwargs.get("encoding") or "ascii"
        return open_file(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_ascii)
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    assert "wütend" in bundle["config"]["DATA"]["labels"]
    assert "wütend" in set(predict_onnx(trained.held_out, bundle).predicted)


class TestLoadRefused:
    def test_version(self, damaged):
        def change(manifest, _):
            manifest["bundle_version"] = "3.0"

        assert "version: 3.0" in damaged(change)

    @pytest.mark.parametrize(
        "key", ["artifacts", "checksums", "onnx", "classes", "prediction"]
    )
    def test_missing_entry(self, damaged, key):
        assert key in damaged(lambda manifest, _: manifest.pop(key))

    def test_changed_model(self, damaged):
        def change(_, path):
            with open(path / "model.onnx", "ab") as f:
                f.write(b"x")

        assert "checksum of model.onnx" in damaged(change)

    def test_missing_model(self, damaged):
        assert "model file not found" in damaged(
            lambda _, path: (path / "model.onnx").unlink()
        )

    @pytest.mark.parametrize("name", ["../model.onnx", "/tmp/model.onnx"])
    def test_path_outside_of_bundle(self, damaged, name):
        def change(manifest, _):
            manifest["artifacts"]["model"] = name

        assert "leaves the bundle" in damaged(change)

    def test_other_dimensions(self, damaged):
        def change(manifest, _):
            manifest["onnx"]["input"]["shape"] = [None, 13]

        assert "input of the graph" in damaged(change)

    def test_other_number_of_classes(self, damaged):
        assert "describes 2" in damaged(lambda manifest, _: manifest["classes"].pop())

    def test_unknown_prediction_source(self, damaged):
        def change(manifest, _):
            manifest["prediction"]["source"] = "vote"

        assert "source: vote" in damaged(change)

    def test_label_output_not_declared(self, damaged):
        def change(manifest, _):
            manifest["onnx"]["outputs"].pop()

        assert "expected the outputs" in damaged(change)

    def test_argmax_with_label_output(self, damaged):
        def change(manifest, _):
            manifest["onnx"]["outputs"].pop()
            manifest["prediction"] = {"source": "argmax", "output": "probabilities"}

        assert "other outputs" in damaged(change)

    def test_prediction_from_other_output(self, damaged):
        def change(manifest, _):
            manifest["prediction"]["output"] = "probabilities"

        assert "does not use the output label" in damaged(change)

    def test_type_of_label(self, damaged):
        def change(manifest, _):
            manifest["onnx"]["outputs"][1]["dtype"] = "float32"

        assert "output of the graph" in damaged(change)

    @pytest.mark.parametrize("name", ["input", "probabilities", "label"])
    def test_number_of_dimensions(self, damaged, monkeypatch, name):
        """Manifest and graph agree on a shape that no prediction can have."""
        import nkululeko.onnx_bundle as onnx_bundle

        shape = [None, 1] if name == "label" else [None]
        open_session = onnx_bundle._session

        def session(model):
            real = open_session(model)
            tensors = [
                SimpleNamespace(
                    name=t.name,
                    type=t.type,
                    shape=shape if t.name == name else t.shape,
                )
                for t in [*real.get_inputs(), *real.get_outputs()]
            ]
            return SimpleNamespace(
                get_inputs=lambda: tensors[:1], get_outputs=lambda: tensors[1:]
            )

        def change(manifest, _):
            onnx = manifest["onnx"]
            for tensor in [onnx["input"], *onnx["outputs"]]:
                if tensor["name"] == name:
                    tensor["shape"] = shape

        monkeypatch.setattr(onnx_bundle, "_session", session)
        assert "dimension" in damaged(change)

    def test_repeated_class_id(self, damaged):
        def change(manifest, _):
            manifest["classes"][1]["id"] = 0

        assert "class ids are not unique" in damaged(change)

    def test_external_preprocessing(self, damaged):
        def change(manifest, _):
            manifest["preprocessing"]["external"] = ["whitening"]

        assert "preprocessing" in damaged(change)

    def test_infer_exits(self, svm_bundle, tmp_path, capsys):
        manifest = {"format": "onnx", "bundle_version": "2.0"}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(SystemExit):
            _load_bundle(str(tmp_path))
        assert "invalid ONNX bundle" in capsys.readouterr().err


def test_unknown_class_id(svm_bundle):
    trained, bundle_dir = svm_bundle
    bundle = _load_bundle(bundle_dir)
    bundle["manifest"]["classes"][0]["id"] = 7
    with pytest.raises(BundleError, match="unknown classes: {0}"):
        predict_onnx(trained.held_out, bundle)


class TestFeaturesRefused:
    def test_missing_column(self, svm_bundle):
        trained, bundle_dir = svm_bundle
        with pytest.raises(BundleError, match="1 features are missing.*feature_4"):
            predict_onnx(
                trained.held_out.drop(columns="feature_4"), _load_bundle(bundle_dir)
            )

    def test_infinite_value(self, svm_bundle):
        trained, bundle_dir = svm_bundle
        feats = trained.held_out.copy()
        feats.iloc[0, 0] = np.inf
        with pytest.raises(BundleError, match="infinite"):
            predict_onnx(feats, _load_bundle(bundle_dir))

    def test_duplicate_column(self, svm_bundle):
        trained, bundle_dir = svm_bundle
        feats = pd.concat([trained.held_out, trained.held_out[COLUMNS[:1]]], axis=1)
        with pytest.raises(BundleError, match="not unique"):
            predict_onnx(feats, _load_bundle(bundle_dir))


@pytest.mark.parametrize("name", ["svm", "xgb", "mlp", "mlp_reg"])
def test_export_of_bare_model(tmp_path, name):
    """[EXP] export_onnx: the model without scaling."""
    import onnxruntime

    trained = Trained(tmp_path / "root", name)
    path = tmp_path / "new_directory" / "model.onnx"
    trained.model.export_onnx(str(path))
    feats = trained._prepare(trained.held_out).to_numpy(np.float32)
    session = onnxruntime.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    output = session.run(None, {"input": feats})[-1]
    native = trained.native()
    if trained.classification:
        native = native.drop(columns="predicted")
    np.testing.assert_allclose(output, native.to_numpy(float), rtol=1e-4, atol=1e-5)


def test_export_of_bare_gmm(tmp_path):
    """The GMM of nkululeko is a cluster model, no scikit-learn classifier."""
    import onnxruntime
    from sklearn.mixture import GaussianMixture

    trained = Trained(tmp_path / "root", "svm")
    feats = trained._prepare(trained.held_out)
    trained.model.clf = GaussianMixture(2, random_state=0).fit(feats)
    path = tmp_path / "model.onnx"
    trained.model.export_onnx(str(path))
    session = onnxruntime.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    outputs = session.run(None, {"input": feats.to_numpy(np.float32)})
    clusters = trained.model.clf.predict(feats)
    np.testing.assert_array_equal(outputs[0].ravel(), clusters)


def test_torch_without_dynamo_exporter(tmp_path, monkeypatch):
    """The exporter has no argument dynamo in older versions of torch."""
    torch = pytest.importorskip("torch")
    export = torch.onnx.export

    def older_export(
        model, args, f, *, opset_version, input_names, output_names, dynamic_axes
    ):
        export(
            model,
            args,
            f,
            dynamo=False,
            opset_version=opset_version,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )

    monkeypatch.setattr(torch.onnx, "export", older_export)
    trained = Trained(tmp_path / "root", "mlp")
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    _assert_same(predict_onnx(trained.held_out, bundle), trained.native())


def _write_tones(path):
    """Write a small database of tones and return its CSV file."""
    import audiofile

    rng = np.random.default_rng(0)
    rows = []
    time = np.arange(8000) / 16000
    for i in range(24):
        label = LABELS[i % 3]
        pitch = {"neutral": 120, "anger": 240, "fear": 400}[label] + rng.normal(0, 10)
        signal = 0.3 * np.sin(2 * np.pi * pitch * time) + rng.normal(0, 0.02, 8000)
        file = str(path / f"tone_{i}.wav")
        audiofile.write(file, signal.astype(np.float32), 16000)
        rows.append((file, f"speaker_{i % 4}", label))
    df = pd.DataFrame(rows, columns=["file", "speaker", "emotion"])
    df.to_csv(path / "tones.csv", index=False)
    return df


def test_audio_to_prediction(tmp_path):
    """Train, export and infer from audio files, native and ONNX."""
    pytest.importorskip("opensmile")
    from nkululeko.bundle import export_bundle
    from nkululeko.infer import infer_from_bundle
    from nkululeko.nkululeko import doit

    df = _write_tones(tmp_path)
    config = tmp_path / "exp.ini"
    config.write_text(f"""[EXP]
root = {tmp_path}/
name = tones
save = True
export_onnx = True
[DATA]
databases = ['tones']
tones = {tmp_path}/tones.csv
tones.type = csv
tones.absolute_path = True
tones.split_strategy = random
tones.test_size = 25
target = emotion
labels = {LABELS}
[FEATS]
type = ['os']
set = GeMAPSv01a
scale = standard
[MODEL]
type = svm
save = True
""")
    doit(str(config))
    # the bare model of [EXP] export_onnx = True
    assert len(list(tmp_path.glob("tones/models/**/*.onnx"))) == 1
    onnx_dir = export_bundle(str(config), bundle_format="onnx")
    assert onnx_dir == str(tmp_path / "tones" / "export_onnx")
    native_dir = export_bundle(str(config))
    # native bundles don't store the feature set, see [FEATS] set
    native_ini = configparser.ConfigParser()
    native_ini.read(os.path.join(native_dir, "inference.ini"))
    native_ini["FEATS"]["set"] = "GeMAPSv01a"
    with open(os.path.join(native_dir, "inference.ini"), "w") as f:
        native_ini.write(f)

    files = list(df.file)
    actual = infer_from_bundle(onnx_dir, files=files)
    expected = infer_from_bundle(native_dir, files=files)
    assert len(actual) == len(files)
    _assert_same(actual.drop(columns="predicted"), expected.drop(columns="predicted"))

    # the labels are those of the trained model, not the most probable ones
    native = _load_bundle(native_dir)
    context = _setup_context(native)
    with use_context(context):
        feats = _extract_features(files, native, Util("infer", context=context))
    feats = native["scaler"].transform(feats[native["feature_schema"]["columns"]])
    ids = native["model_clf"].predict(feats)
    assert list(actual.predicted) == list(
        native["label_encoder"].inverse_transform(ids)
    )
    manifest = _load_bundle(onnx_dir)["manifest"]
    assert manifest["features"]["sampling_rate"] == 16000
