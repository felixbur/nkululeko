"""Tests for nkululeko.bundle and nkululeko.infer modules.

Covers:
- bundle: manifest building, inference.ini generation, feature schema, README
- infer: bundle loading, CLI argument parsing, prediction pipeline
"""

import configparser
import json
import os
import pickle
from unittest.mock import MagicMock, patch

import audformat
import numpy as np
import pandas as pd
import pytest

from nkululeko.constants import VERSION
from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.utils.pickle_integrity import save_checksum, verify_checksum
from nkululeko.utils.util import Util


# ---------------------------------------------------------------------------
# bundle module tests
# ---------------------------------------------------------------------------


class TestBuildManifest:
    """Test _build_manifest helper."""

    def _make_util(self, config_vals=None):
        """Create a mock Util with config_val support."""
        defaults = {
            ("DATA", "target", "emotion"): "emotion",
            ("FEATS", "scale", False): "standard",
            ("MODEL", "type", "svm"): "svm",
            ("EXP", "language", False): "en",
        }
        if config_vals:
            defaults.update(config_vals)

        util = MagicMock()
        util.config_val.side_effect = lambda s, k, d: defaults.get((s, k, d), d)
        util.exp_is_classification.return_value = True
        return util

    def test_classification_manifest(self):
        from nkululeko.bundle import _build_manifest

        util = self._make_util()
        labels = ["anger", "joy", "neutral"]
        feats_type = ["os"]
        manifest = _build_manifest(
            None, util, labels, feats_type, "standard", "svm"
        )

        assert manifest["bundle_version"] == "1.0"
        assert manifest["nkululeko_version"] == VERSION
        assert manifest["task"] == "classification"
        assert manifest["target"] == "emotion"
        assert manifest["labels"] == ["anger", "joy", "neutral"]
        assert manifest["model_type"] == "svm"
        assert "model" in manifest["artifacts"]
        assert "scaler" in manifest["artifacts"]
        assert "label_encoder" in manifest["artifacts"]
        assert manifest["features"]["type"] == ["os"]
        assert manifest["features"]["scale"] == "standard"

    def test_regression_manifest(self):
        from nkululeko.bundle import _build_manifest

        util = self._make_util()
        util.exp_is_classification.return_value = False
        manifest = _build_manifest(None, util, None, ["wav2vec2"], None, "svr")

        assert manifest["task"] == "regression"
        assert "labels" not in manifest
        assert "scaler" not in manifest["artifacts"]
        assert "label_encoder" not in manifest["artifacts"]

    def test_no_scale(self):
        from nkululeko.bundle import _build_manifest

        util = self._make_util()
        manifest = _build_manifest(None, util, ["a", "b"], ["os"], None, "svm")

        assert "scaler" not in manifest["artifacts"]
        assert "scale" not in manifest["features"]


class TestBuildInferenceIni:
    """Test _build_inference_ini helper."""

    def _make_util(self):
        defaults = {
            ("EXP", "language", False): "en",
        }
        util = MagicMock()
        util.config_val.side_effect = lambda s, k, d: defaults.get((s, k, d), d)
        return util

    def test_basic_ini(self):
        from nkululeko.bundle import _build_inference_ini

        util = self._make_util()
        config = _build_inference_ini(
            util, ["os"], "standard", "svm", ["anger", "joy"], "emotion"
        )

        assert config["DATA"]["target"] == "emotion"
        assert config["FEATS"]["scale"] == "standard"
        assert config["MODEL"]["type"] == "svm"
        assert "os" in config["FEATS"]["type"]

    def test_no_scale_no_labels(self):
        from nkululeko.bundle import _build_inference_ini

        util = self._make_util()
        config = _build_inference_ini(util, ["wav2vec2"], None, "svr", None, "valence")

        assert config["DATA"]["target"] == "valence"
        assert "scale" not in config["FEATS"]
        assert config["MODEL"]["type"] == "svr"


def _real_util(tmp_path, feats, exp_type="classification"):
    """Create a real Util for an experiment with the given [FEATS] options."""
    config = configparser.ConfigParser()
    config["EXP"] = {"root": str(tmp_path), "name": "exp", "type": exp_type}
    config["DATA"] = {"databases": "['db']", "target": "emotion"}
    config["FEATS"] = {"scale": "standard", "store_format": "csv", **feats}
    config["MODEL"] = {"type": "svm"}
    return Util("bundle", context=ExperimentContext(config=config, module="bundle"))


class TestFeatureSettings:
    """The bundle needs all options that change the extracted features (#509)."""

    @pytest.mark.parametrize(
        "feats_type, options, expected",
        [
            (["os"], {}, {"set": "eGeMAPSv02", "level": "functionals"}),
            (
                ["os"],
                {"set": "ComParE_2016", "level": "frame", "pooling": "['max']"},
                {"set": "ComParE_2016", "level": "frame", "pooling": "['max']"},
            ),
            (["wavlm-base"], {"wavlm.layer": "6"}, {"wavlm.layer": "6"}),
            (
                ["wav2vec2-base"],
                {"wav2vec2.model": "org/other", "wav2vec2.layer": "2"},
                {"wav2vec2.model": "org/other", "wav2vec2.layer": "2"},
            ),
            (["audmodel"], {"wav2vec2.layer": "2"}, {"wav2vec2.layer": "2"}),
            (["praat"], {"nan_strategy": "mean"}, {"nan_strategy": "mean"}),
            # options of feature types that are not used
            (["praat"], {"wavlm.layer": "6", "bert.model": "/home/me/bert"}, {}),
        ],
    )
    def test_settings_in_ini_and_manifest(
        self, tmp_path, feats_type, options, expected
    ):
        from nkululeko.bundle import _build_inference_ini, _build_manifest

        util = _real_util(tmp_path, {"type": str(feats_type), **options})
        labels = ["anger", "joy"]
        config = _build_inference_ini(
            util, feats_type, "standard", "svm", labels, "emotion"
        )
        manifest = _build_manifest(None, util, labels, feats_type, "standard", "svm")

        assert dict(config["FEATS"]) == {
            "type": str(feats_type),
            "scale": "standard",
            **expected,
        }
        assert manifest["features"] == {
            "type": feats_type,
            "scale": "standard",
            **expected,
        }

    def test_config_without_feats_section(self, tmp_path):
        from nkululeko.bundle import _feature_settings

        util = _real_util(tmp_path, {})
        util.config.remove_section("FEATS")
        expected = {"set": "eGeMAPSv02", "level": "functionals"}
        assert _feature_settings(util, ["os"]) == expected

    @pytest.mark.parametrize(
        "options",
        [
            {"set": "eGeMAPSv01a"},  # same column names as the default set
            {"set": "GeMAPSv01a"},
            {"level": "frame", "pooling": "['mean', 'max']"},
        ],
    )
    def test_infer_extracts_the_training_features(self, tmp_path, options):
        from nkululeko.bundle import _build_inference_ini
        from nkululeko.feature_extractor import FeatureExtractor
        from nkululeko.infer import _extract_features, _setup_context

        audio = os.path.abspath("data/test/audio/03a01Fa.wav")
        index = audformat.utils.to_segmented_index(
            audformat.filewise_index([audio]), allow_nat=False
        )
        util = _real_util(tmp_path, {"type": "['os']", **options})
        with use_context(util.context):
            trained = FeatureExtractor(
                pd.DataFrame(index=index), ["os"], "db", "train", context=util.context
            ).extract()
        config = _build_inference_ini(util, ["os"], None, "svm", None, "emotion")

        bundle = {"config": config, "label_encoder": None, "manifest": {}}
        context = _setup_context(bundle)
        with use_context(context):
            feats = _extract_features([audio], bundle, Util("infer", context=context))

        assert list(feats.columns) == list(trained.columns)
        np.testing.assert_allclose(feats.to_numpy(), trained.to_numpy(), rtol=1e-6)


class TestLabels:
    """Labels are only written for classification (#510)."""

    @pytest.mark.parametrize(
        "exp_type, expected",
        [("classification", "['anger', 'joy']"), ("regression", None)],
    )
    def test_labels_in_ini(self, tmp_path, exp_type, expected):
        from nkululeko.bundle import _build_inference_ini

        util = _real_util(tmp_path, {"type": "['os']"}, exp_type)
        # regression experiments have the distinct target values as labels
        labels = ["anger", "joy"] if exp_type == "classification" else [0.65, 0.87]
        config = _build_inference_ini(util, ["os"], None, "svm", labels, "emotion")

        assert config["DATA"].get("labels") == expected


class TestBuildFeatureSchema:
    """Test _build_feature_schema helper."""

    def test_with_dataframe(self):
        from nkululeko.bundle import _build_feature_schema

        df = pd.DataFrame(np.zeros((5, 3)), columns=["f1", "f2", "f3"])
        schema = _build_feature_schema(df)
        assert schema["columns"] == ["f1", "f2", "f3"]
        assert schema["num_features"] == 3

    def test_none_input(self):
        from nkululeko.bundle import _build_feature_schema

        schema = _build_feature_schema(None)
        assert schema["columns"] == []
        assert schema["num_features"] == 0


class TestBuildReadme:
    """Test _build_readme helper."""

    def test_readme_content(self):
        from nkululeko.bundle import _build_readme

        manifest = {
            "task": "classification",
            "target": "emotion",
            "model_type": "svm",
            "nkululeko_version": "1.7.1",
            "python_version": "3.11.0",
            "labels": ["anger", "joy"],
            "features": {"type": ["os"], "scale": "standard"},
            "artifacts": {"model": "model.pkl", "scaler": "scaler.pkl"},
        }
        readme = _build_readme(manifest, "test_exp")
        assert "# Nkululeko Bundle: test_exp" in readme
        assert "classification" in readme
        assert "emotion" in readme
        assert "python -m nkululeko.infer" in readme


# ---------------------------------------------------------------------------
# infer module tests
# ---------------------------------------------------------------------------


class TestLoadBundle:
    """Test _load_bundle helper."""

    def test_missing_manifest(self, tmp_path):
        from nkululeko.infer import _load_bundle

        with pytest.raises(SystemExit):
            _load_bundle(str(tmp_path))

    def test_valid_bundle(self, tmp_path):
        from nkululeko.infer import _load_bundle

        # Create minimal bundle
        from sklearn.svm import SVC

        model = SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=0)
        model.fit([[1, 2], [3, 4]], [0, 1])

        manifest = {
            "bundle_version": "1.0",
            "nkululeko_version": VERSION,
            "task": "classification",
            "target": "emotion",
            "model_type": "svm",
            "labels": ["anger", "joy"],
            "features": {"type": ["os"], "scale": "standard"},
            "artifacts": {
                "model": "model.pkl",
                "label_encoder": "label_encoder.pkl",
                "feature_schema": "feature_schema.json",
                "inference_config": "inference.ini",
            },
        }
        with open(tmp_path / "manifest.json", "w") as f:
            json.dump(manifest, f)

        with open(tmp_path / "model.pkl", "wb") as f:
            pickle.dump(model, f)

        from sklearn.preprocessing import LabelEncoder

        le = LabelEncoder()
        le.fit(["anger", "joy"])
        with open(tmp_path / "label_encoder.pkl", "wb") as f:
            pickle.dump(le, f)

        schema = {"columns": ["f1", "f2"], "num_features": 2}
        with open(tmp_path / "feature_schema.json", "w") as f:
            json.dump(schema, f)

        config = configparser.ConfigParser()
        config["DATA"] = {"target": "emotion"}
        config["FEATS"] = {"type": "['os']", "scale": "standard"}
        config["MODEL"] = {"type": "svm"}
        with open(tmp_path / "inference.ini", "w") as f:
            config.write(f)

        bundle = _load_bundle(str(tmp_path))
        assert bundle["manifest"]["task"] == "classification"
        assert bundle["model_clf"] is not None
        assert bundle["label_encoder"] is not None
        assert bundle["feature_schema"]["num_features"] == 2

        # the checksums are optional, but if there are any they have to match
        save_checksum(str(tmp_path / "model.pkl"))
        assert _load_bundle(str(tmp_path))["model_clf"] is not None
        with open(tmp_path / "model.pkl", "wb") as f:
            pickle.dump("not the exported model", f)
        with pytest.raises(SystemExit):
            _load_bundle(str(tmp_path))


class TestExportBundle:
    def test_writes_checksums(self, tmp_path):
        """export_bundle() writes a checksum for every pickle file."""
        from sklearn.preprocessing import LabelEncoder, StandardScaler

        import nkululeko.bundle as bundle_module

        model_path = tmp_path / "trained.model"
        model_path.write_bytes(pickle.dumps({"weights": [1, 2]}))
        save_checksum(str(model_path))
        config = configparser.ConfigParser()
        config["EXP"] = {"root": str(tmp_path), "name": "exp"}
        config["DATA"] = {"databases": "['db']", "target": "emotion"}
        config["FEATS"] = {"type": "['os']", "scale": "standard"}
        config["MODEL"] = {"type": "svm"}
        config_file = tmp_path / "exp.ini"
        with open(config_file, "w") as f:
            config.write(f)

        class FakeExperiment:
            def __init__(self, config):
                self.context = ExperimentContext(config=config)
                self.root, self.name = str(tmp_path), "exp"
                self.labels = ["anger", "joy"]
                self.label_encoder = LabelEncoder().fit(self.labels)
                self.feats_train = pd.DataFrame({"f1": [1.0], "f2": [2.0]})
                self.scaler_feats = MagicMock(scaler=StandardScaler())
                self.runmgr = MagicMock()

            def set_module(self, name):
                """Nothing to do."""

            def load(self, name):
                """Nothing to do."""

        out = tmp_path / "bundle"
        with (
            patch.object(bundle_module, "Experiment", FakeExperiment),
            patch.object(bundle_module, "_get_scaler_obj", lambda e: StandardScaler()),
            patch.object(
                bundle_module, "_get_model_path", return_value=str(model_path)
            ),
            patch.object(Util, "get_save_name", return_value=str(model_path)),
        ):
            bundle_module.export_bundle(str(config_file), str(out))
            for name in ("model", "scaler", "label_encoder"):
                assert (out / f"{name}.pkl.sha256").is_file()
                verify_checksum(str(out / f"{name}.pkl"))

            # a model that was changed after the training is not exported
            model_path.write_bytes(pickle.dumps({"weights": [3, 4]}))
            with pytest.raises(ValueError, match="Checksum mismatch"):
                bundle_module.export_bundle(str(config_file), str(out))


class TestEncoding:
    """Text files are UTF-8, whatever the default of the system is (#526)."""

    LABELS = ["ärger", "怒り"]

    def _bundle(self, path, encoding, labels):
        for name in ("model", "label_encoder"):
            (path / f"{name}.pkl").write_bytes(pickle.dumps(None))
        ini = f"[DATA]\nlabels = {labels}\n"
        (path / "inference.ini").write_bytes(ini.encode(encoding))
        (path / "manifest.json").write_text('{"task": "classification"}')

    @pytest.mark.parametrize(
        "encoding, labels", [("utf-8", LABELS), ("cp1252", LABELS[:1])]
    )
    def test_read(self, tmp_path, encoding, labels):
        """Bundles from Windows, exported by older versions, still load."""
        from nkululeko.infer import _load_bundle

        self._bundle(tmp_path, encoding, labels)
        bundle = _load_bundle(str(tmp_path))
        assert bundle["config"]["DATA"]["labels"] == str(labels)

    def test_unknown_encoding(self, tmp_path, capsys):
        from nkululeko.infer import _load_bundle

        self._bundle(tmp_path, "cp932", ["ー"])
        with pytest.raises(SystemExit):
            _load_bundle(str(tmp_path))
        assert "UTF-8" in capsys.readouterr().err

    def test_export(self, tmp_path, monkeypatch):
        """Export with a default encoding that does not know the labels."""
        import builtins

        from nkululeko import bundle
        from nkululeko.experiment_context import ExperimentContext

        config_file = tmp_path / "exp.ini"
        config_file.write_text(
            f"[EXP]\nroot = {tmp_path}\nname = exp\ntype = classification\n"
            "[DATA]\ndatabases = ['x']\ntarget = emotion\n"
            "[FEATS]\ntype = ['os']\n[MODEL]\ntype = svm\n"
        )
        (tmp_path / "exp.save").touch()
        (tmp_path / "exp.model").write_bytes(pickle.dumps(None))
        config = configparser.ConfigParser()
        config.read(config_file)
        experiment = MagicMock(labels=self.LABELS, feats_train=None, label_encoder=None)
        experiment.name = "übung"
        experiment.context = ExperimentContext(config=config, module="test")
        open_file = builtins.open

        def open_ascii(file, mode="r", *args, encoding=None, **kwargs):
            if "b" not in mode:
                encoding = encoding or "ascii"
            return open_file(file, mode, *args, encoding=encoding, **kwargs)

        monkeypatch.setattr(bundle, "Experiment", lambda config: experiment)
        monkeypatch.setattr(
            bundle.Util, "get_save_name", lambda self: str(tmp_path / "exp.save")
        )
        monkeypatch.setattr(
            bundle, "_get_model_path", lambda *args: str(tmp_path / "exp.model")
        )
        monkeypatch.setattr(builtins, "open", open_ascii)
        bundle_dir = tmp_path / "bundle"
        bundle.export_bundle(str(config_file), str(bundle_dir))

        ini = (bundle_dir / "inference.ini").read_text(encoding="utf-8")
        assert str(self.LABELS) in ini
        readme = (bundle_dir / "README.md").read_text(encoding="utf-8")
        assert "übung" in readme and "怒り" in readme


class TestInferParser:
    """Test the CLI argument parser for infer module."""

    def test_file_arg(self):
        from nkululeko.infer import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["my_bundle", "--file", "test.wav"])
        assert args.bundle == "my_bundle"
        assert args.file == ["test.wav"]

    def test_folder_arg(self):
        from nkululeko.infer import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["my_bundle", "--folder", "/path/to/audio"])
        assert args.bundle == "my_bundle"
        assert args.folder == "/path/to/audio"

    def test_list_arg(self):
        from nkululeko.infer import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["my_bundle", "--list", "files.csv"])
        assert args.bundle == "my_bundle"
        assert args.list_path == "files.csv"

    def test_outfile_arg(self):
        from nkululeko.infer import _build_parser

        parser = _build_parser()
        args = parser.parse_args(
            ["my_bundle", "--file", "test.wav", "--outfile", "out.csv"]
        )
        assert args.outfile == "out.csv"

    def test_no_input_fails(self):
        from nkululeko.infer import _build_parser

        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["my_bundle"])


class TestPredictFromBundle:
    """Test _predict_from_bundle logic."""

    def test_classification_prediction(self, tmp_path):
        from nkululeko.infer import _predict_from_bundle
        from sklearn.svm import SVC
        from sklearn.preprocessing import LabelEncoder, StandardScaler

        # Train a tiny model
        X_train = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y_train = np.array([0, 1, 0, 1])
        clf = SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=0)
        clf.fit(X_train, y_train)

        scaler = StandardScaler()
        scaler.fit(X_train)

        le = LabelEncoder()
        le.fit(["anger", "joy"])

        bundle = {
            "model_clf": clf,
            "scaler": scaler,
            "label_encoder": le,
            "feature_schema": {"columns": ["f1", "f2"], "num_features": 2},
            "manifest": {"task": "classification"},
        }

        # Create test features
        idx = pd.MultiIndex.from_tuples(
            [(str(tmp_path / "test.wav"), pd.Timedelta(0), pd.Timedelta(seconds=1))],
            names=["file", "start", "end"],
        )
        feats = pd.DataFrame([[2.0, 3.0]], index=idx, columns=["f1", "f2"])

        util = Util("infer", has_config=False)
        results = _predict_from_bundle(feats, bundle, util)

        assert "predicted" in results.columns
        assert results.iloc[0]["predicted"] in ["anger", "joy"]

    @pytest.mark.parametrize("n_classes", [2, 3])
    @pytest.mark.parametrize("encoder", [True, False])
    def test_svm_labels_are_those_of_the_experiment(self, n_classes, encoder):
        """SVC.predict() can differ from the most probable class (#525)."""
        from sklearn.preprocessing import LabelEncoder
        from sklearn.svm import SVC

        from nkululeko.infer import _predict_from_bundle

        rng = np.random.default_rng(0)
        y_train = np.arange(60) % n_classes
        x_train = rng.normal(size=(60, 4)) + 0.3 * y_train[:, None]
        clf = SVC(C=0.1, probability=True, random_state=0).fit(x_train, y_train)
        feats = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
        ids, probas = clf.predict(feats.values), clf.predict_proba(feats.values)
        assert (ids != probas.argmax(axis=1)).any()

        labels = ["anger", "fear", "joy"][:n_classes]
        bundle = {
            "model_clf": clf,
            "scaler": None,
            "label_encoder": LabelEncoder().fit(labels) if encoder else None,
            "feature_schema": {"columns": list("abcd")},
            "manifest": {"task": "classification"},
        }
        util = Util("infer", has_config=False)
        results = _predict_from_bundle(feats, bundle, util)

        names = labels if encoder else [str(i) for i in range(n_classes)]
        assert list(results.columns) == [*names, "predicted"]
        assert list(results.predicted) == [names[i] for i in ids]
        np.testing.assert_array_equal(results[names], probas)

    def test_regression_prediction(self, tmp_path):
        from nkululeko.infer import _predict_from_bundle
        from sklearn.svm import SVR

        X_train = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y_train = np.array([0.1, 0.5, 0.7, 0.9])
        clf = SVR(C=1.0, kernel="rbf", gamma="scale")
        clf.fit(X_train, y_train)

        bundle = {
            "model_clf": clf,
            "scaler": None,
            "label_encoder": None,
            "feature_schema": {"columns": ["f1", "f2"], "num_features": 2},
            "manifest": {"task": "regression"},
        }

        idx = pd.MultiIndex.from_tuples(
            [(str(tmp_path / "test.wav"), pd.Timedelta(0), pd.Timedelta(seconds=1))],
            names=["file", "start", "end"],
        )
        feats = pd.DataFrame([[2.0, 3.0]], index=idx, columns=["f1", "f2"])

        util = Util("infer", has_config=False)
        results = _predict_from_bundle(feats, bundle, util)

        assert "predicted" in results.columns
        assert isinstance(results.iloc[0]["predicted"], (float, np.floating))

        # missing features are replaced by 0, with a warning
        with patch.object(util, "warn") as warn:
            with_nan = _predict_from_bundle(
                feats.assign(f2=np.nan), bundle, util
            )
        with_zero = _predict_from_bundle(feats.assign(f2=0.0), bundle, util)
        assert with_nan["predicted"].iloc[0] == with_zero["predicted"].iloc[0]
        assert "1 NaN values (50.0% of data)" in warn.call_args[0][0]


class TestSetupGlobConf:
    """Test _setup_context builds a correctly configured experiment context."""

    def test_basic_setup(self):
        from nkululeko.infer import _setup_context

        config = configparser.ConfigParser()
        config["DATA"] = {"target": "emotion"}
        config["FEATS"] = {"type": "['os']"}
        config["MODEL"] = {"type": "svm"}

        bundle = {
            "config": config,
            "label_encoder": None,
            "manifest": {"labels": ["anger", "joy"]},
        }

        # _setup_context only builds the context now — it no longer mutates
        # process-wide state, so there's nothing to save/restore.
        context = _setup_context(bundle)

        assert context.config is not None
        assert context.config["DATA"]["target"] == "emotion"
        assert context.labels == ["anger", "joy"]


class TestFindAudioFiles:
    """Test _find_audio_files helper."""

    def test_finds_wav_files(self, tmp_path):
        from nkululeko.infer import _find_audio_files

        (tmp_path / "a.wav").write_text("")
        (tmp_path / "b.mp3").write_text("")
        (tmp_path / "c.txt").write_text("")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "d.flac").write_text("")

        files = _find_audio_files(str(tmp_path))
        basenames = [os.path.basename(f) for f in files]
        assert "a.wav" in basenames
        assert "b.mp3" in basenames
        assert "d.flac" in basenames
        assert "c.txt" not in basenames


# ---------------------------------------------------------------------------
# bundle CLI parser test
# ---------------------------------------------------------------------------


class TestBundleParser:
    """Test the CLI argument parser for bundle module."""

    def test_config_required(self):
        from nkululeko.bundle import main

        with pytest.raises(SystemExit):
            with patch("sys.argv", ["bundle"]):
                main()

    def test_config_and_output(self):
        """Test parsing --config and --output args."""
        # Simulate the parser behavior
        from nkululeko.bundle import main

        # We just test that the argparse is set up correctly
        # by checking it doesn't crash with proper args but missing file
        with pytest.raises(SystemExit):
            with patch("sys.argv", ["bundle", "--config", "nonexistent.ini"]):
                main()
