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
from nkululeko.infer import _load_bundle, _predict_from_bundle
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

        rng = np.random.default_rng(0)
        # features on very different scales, as with openSMILE
        raw = rng.normal(size=(160, 12)) * np.logspace(-2, 3, 12) + 5
        raw = pd.DataFrame(raw.astype(np.float32), columns=COLUMNS)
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
            scaler_feats=SimpleNamespace(scaler=self.scaler) if scale else None,
            label_encoder=self.encoder,
            runmgr=SimpleNamespace(get_best_model=lambda: self.model),
        )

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
                ["os"],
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
        return _predict_from_bundle(self.held_out.copy(), bundle, self.util)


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


def test_most_probable_class_wins(tmp_path):
    """SVC.predict() can differ from argmax(predict_proba()), infer uses the latter."""
    trained = Trained(tmp_path / "root", "svm", model={"C_val": "0.01"})
    feats = trained._prepare(trained.held_out).values
    clf = trained.model.clf
    probabilities = clf.predict_proba(feats)
    bundle = _load_bundle(trained.export(tmp_path / "bundle"))
    expected = trained.encoder.inverse_transform(probabilities.argmax(axis=1))
    assert (clf.predict(feats) != probabilities.argmax(axis=1)).any()
    assert list(predict_onnx(trained.held_out, bundle).predicted) == list(expected)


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
        }
    ]
    assert manifest["prediction"] == {"source": "argmax", "output": "probabilities"}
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
print(json.dumps([manifest["classes"][i]["label"] for i in output.argmax(1)]))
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

    def test_nan_strategy_without_fill_values(self, tmp_path):
        trained = Trained(tmp_path / "root", "svm", model={"nan_strategy": "mean"})
        assert "nan_strategy" in self._error(trained, tmp_path / "bundle")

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

    from nkululeko.infer import _extract_features

    with pytest.raises(SystemExit):
        _extract_features(["a.wav"], bundle, trained.util)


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
    _assert_same(actual, expected)
