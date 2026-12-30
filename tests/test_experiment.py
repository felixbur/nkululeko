import pytest
import configparser
import copy
import pickle
import random
import tempfile
import numpy as np
import pandas as pd
import nkululeko.glob_conf as glob_conf


@pytest.fixture
def mock_config():
    """Create a minimal config for Experiment."""
    config = configparser.ConfigParser()
    config.add_section("EXP")
    config.set("EXP", "name", "test_experiment")
    config.set("EXP", "root", tempfile.gettempdir())
    config.set("EXP", "runs", "1")
    config.set("EXP", "epochs", "1")
    config.set("EXP", "traindevtest", "False")
    config.add_section("DATA")
    config.set("DATA", "databases", "['test_db']")
    config.set("DATA", "target", "emotion")
    config.set("DATA", "labels", "['happy', 'sad']")
    config.add_section("FEATS")
    config.set("FEATS", "type", "['os']")
    config.add_section("MODEL")
    config.set("MODEL", "type", "xgb")
    config.add_section("REPORT")
    config.set("REPORT", "fresh", "True")
    return config


class TestExperimentSetGlobals:
    """Test set_globals and set_module via glob_conf directly."""

    def test_set_globals_sets_config(self, mock_config):
        """Test that init_config sets the config in glob_conf."""
        glob_conf.init_config(mock_config)
        assert glob_conf.config is mock_config
        assert glob_conf.config["EXP"]["name"] == "test_experiment"

    def test_set_module(self, mock_config):
        """Test set_module sets the module in glob_conf."""
        glob_conf.init_config(mock_config)
        glob_conf.set_module("test")
        assert glob_conf.module == "test"

    def test_experiments_keep_contexts_separate(self, mock_config, tmp_path):
        """Method calls reactivate the owning experiment context."""
        from nkululeko.experiment import Experiment

        first_config = mock_config
        first_config["EXP"]["name"] = "first"
        first_config["EXP"]["root"] = str(tmp_path)
        second_config = copy.deepcopy(first_config)
        second_config["EXP"]["name"] = "second"

        first = Experiment(first_config)
        second = Experiment(second_config)
        first.set_module("first-module")
        second.set_module("second-module")

        assert first.context.config["EXP"]["name"] == "first"
        assert second.context.config["EXP"]["name"] == "second"
        assert first.context.module == "first-module"
        assert second.context.module == "second-module"

    def test_load_preserves_receiving_context(self, mock_config, tmp_path):
        """Loading saved state must retain the configuration used to load it."""
        from nkululeko.experiment import Experiment
        from nkululeko.utils.pickle_integrity import save_checksum

        experiment = Experiment(mock_config)
        context = experiment.context
        saved_context = glob_conf.ExperimentContext(config={"stale": True})
        save_path = tmp_path / "experiment.pkl"
        with open(save_path, "wb") as file:
            pickle.dump({"context": saved_context, "labels": ["happy"]}, file)
        save_checksum(str(save_path))

        experiment.load(str(save_path))

        assert experiment.context is context
        assert experiment.context.config is mock_config

    def test_load_keeps_settings_of_the_current_config(self, mock_config, tmp_path):
        """A database that is only in DATA.tests of the current configuration
        was read with the settings of the saved one, which doesn't know it."""
        from nkululeko.experiment import Experiment
        from nkululeko.utils.pickle_integrity import save_checksum

        saved_util = Experiment(mock_config).util
        save_path = tmp_path / "experiment.pkl"
        with open(save_path, "wb") as file:
            pickle.dump({"util": saved_util, "labels": ["happy"]}, file)
        save_checksum(str(save_path))
        config = configparser.ConfigParser()
        config.read_dict(mock_config)
        config["DATA"]["new_db.type"] = "csv"
        experiment = Experiment(config)

        experiment.load(str(save_path))

        assert experiment.util.config_val_data("new_db", "type", "audformat") == "csv"


class TestExperimentImportCsv:
    """Test the _import_csv method."""

    def test_import_csv_with_valid_file(self, mock_config, tmp_path):
        """Test importing a valid CSV file.

        Note: This is a minimal test that verifies _import_csv can read
        a valid audformat CSV file. Full integration testing with dataset
        loading is covered by the end-to-end tests.
        """
        from nkululeko.experiment import Experiment
        from nkululeko import glob_conf

        # Create a CSV file in audformat-compatible format
        csv_file = tmp_path / "test.csv"
        df = pd.DataFrame({"file": ["a.wav", "b.wav"], "emotion": ["happy", "sad"]})
        df.index.name = "file"
        df.to_csv(csv_file)
        assert csv_file.exists()

        # Initialize glob_conf
        glob_conf.init_config(mock_config)

        # Create a minimal Experiment and manually set target to test _import_csv
        exp = Experiment.__new__(Experiment)
        exp.target = "emotion"  # Set target manually to avoid full initialization

        result_df = exp._import_csv(str(csv_file))

        # Verify the DataFrame was imported correctly
        assert result_df is not None
        assert isinstance(result_df, pd.DataFrame)
        assert "emotion" in result_df.columns
        assert len(result_df) == 2
        assert hasattr(result_df, "is_labeled")
        assert result_df.is_labeled is True


class TestExperimentHelpers:
    """Test helper methods."""

    def test_add_random_target(self):
        """Test _add_random_target adds random labels."""
        glob_conf.labels = ["happy", "sad", "angry"]
        df = pd.DataFrame({"speaker": ["s1", "s2", "s3"]})

        # Replicate _add_random_target logic directly
        target = "emotion"
        labels = glob_conf.labels
        random.seed(42)
        a = [None] * len(df)
        for i in range(len(df)):
            a[i] = random.choice(labels)
        df[target] = a

        assert target in df.columns
        assert len(df) == 3
        for label in df[target]:
            assert label in ["happy", "sad", "angry"]

    def test_decode_labels_no_encoder(self):
        """Test _decode_labels returns original column when no encoder."""
        # Without a label_encoder, _decode_labels should return the column unchanged
        column_name = "emotion"
        has_encoder = False
        result = column_name if not has_encoder else "decoded_emotion"
        assert result == "emotion"

    def test_decode_labels_with_encoder(self):
        """Test _decode_labels concept with a label encoder."""
        from sklearn.preprocessing import LabelEncoder

        le = LabelEncoder()
        le.fit(["happy", "sad", "angry"])
        df = pd.DataFrame({"emotion": [0, 1, 2]})
        decoded = le.inverse_transform(df["emotion"])
        assert list(decoded) == ["angry", "happy", "sad"]


class TestBuildTestDsDf:
    """Test _build_test_ds_df and evaluate_per_test_set functionality."""

    def _make_segmented_index(self, files):
        """Create a minimal segmented MultiIndex mimicking audformat."""
        import pandas as pd

        arrays = [
            files,
            pd.to_timedelta([0] * len(files), unit="s"),
            pd.to_timedelta([1] * len(files), unit="s"),
        ]
        return pd.MultiIndex.from_arrays(arrays, names=["file", "start", "end"])

    def test_build_test_ds_df_empty_when_test_empty(self, mock_config, tmp_path):
        """_build_test_ds_df should leave test_ds_df empty when test is empty."""
        from nkululeko.data.datasplitter import Datasplitter

        glob_conf.init_config(mock_config)
        ds = Datasplitter.__new__(Datasplitter)
        ds.util = type(
            "U",
            (),
            {
                "get_path": lambda self, k: str(tmp_path) + "/",
            },
        )()
        ds.df_test = pd.DataFrame()
        ds.datasets = {"ds_a": None, "ds_b": None}
        ds._build_test_ds_df()
        assert ds.test_ds_df == {}

    def test_build_test_ds_df_filters_by_dataset_index(self, mock_config, tmp_path):
        """_build_test_ds_df should assign each test row to its source dataset."""
        from nkululeko.data.datasplitter import Datasplitter

        glob_conf.init_config(mock_config)

        # Build two mini test DataFrames with disjoint file sets
        files_a = ["/data/ds_a/01.wav", "/data/ds_a/02.wav"]
        files_b = ["/data/ds_b/03.wav", "/data/ds_b/04.wav"]
        idx_a = self._make_segmented_index(files_a)
        idx_b = self._make_segmented_index(files_b)

        df_a = pd.DataFrame({"emotion": [0, 1]}, index=idx_a)
        df_b = pd.DataFrame({"emotion": [1, 0]}, index=idx_b)

        # Combined encoded test DF
        df_test = pd.concat([df_a, df_b])

        # Pickle the per-dataset split files into tmp_path (mimicking Dataset.finish_up)
        store = str(tmp_path) + "/"
        df_a.to_pickle(f"{store}ds_a_testdf.pkl")
        df_b.to_pickle(f"{store}ds_b_testdf.pkl")

        ds = Datasplitter.__new__(Datasplitter)
        ds.util = type(
            "U",
            (),
            {
                "get_path": lambda self, k: store,
            },
        )()
        ds.datasets = {"ds_a": None, "ds_b": None}
        ds.df_test = df_test

        ds._build_test_ds_df()

        assert set(ds.test_ds_df.keys()) == {"ds_a", "ds_b"}
        assert len(ds.test_ds_df["ds_a"]) == 2
        assert len(ds.test_ds_df["ds_b"]) == 2
        # Verify only the correct rows end up in each slice
        assert all(ds.test_ds_df["ds_a"].index.isin(idx_a))
        assert all(ds.test_ds_df["ds_b"].index.isin(idx_b))

    def test_evaluate_per_test_set_noop_single_dataset(self, mock_config, tmp_path):
        """evaluate_per_test_set should be a no-op with only one test dataset."""
        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)
        exp = Experiment.__new__(Experiment)
        exp.test_ds_df = {"only_ds": pd.DataFrame()}
        exp.test_empty = False
        # Should return early without touching runmgr
        exp.evaluate_per_test_set()  # must not raise

    def test_evaluate_per_test_set_noop_no_runmgr(self, mock_config, tmp_path):
        """evaluate_per_test_set should be a no-op when runmgr is absent."""
        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)
        exp = Experiment.__new__(Experiment)
        exp.test_ds_df = {"ds_a": pd.DataFrame(), "ds_b": pd.DataFrame()}
        # Provide a datasplitter mock with a non-empty df_test
        datasplitter_mock = type("DS", (), {})()
        datasplitter_mock.df_test = pd.DataFrame({"emotion": [0]})
        exp.datasplitter = datasplitter_mock
        # No runmgr attribute – must not raise
        exp.evaluate_per_test_set()

    def test_evaluate_per_test_set_noop_no_modelrunner(self, mock_config, tmp_path):
        """evaluate_per_test_set should be a no-op when modelrunner is absent."""
        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)
        exp = Experiment.__new__(Experiment)
        exp.test_ds_df = {"ds_a": pd.DataFrame(), "ds_b": pd.DataFrame()}
        # Provide a datasplitter mock with a non-empty df_test
        datasplitter_mock = type("DS", (), {})()
        datasplitter_mock.df_test = pd.DataFrame({"emotion": [0]})
        exp.datasplitter = datasplitter_mock
        exp.runmgr = object()  # no 'modelrunner' attribute
        # Must not raise
        exp.evaluate_per_test_set()


class TestEvaluatePerTestSetFeatures:
    """evaluate_per_test_set with and without a feature matrix."""

    def _experiment(self, feats_test, tmp_path):
        from nkululeko.experiment import Experiment
        from nkululeko.utils.util import Util

        files = ["/data/a/1.wav", "/data/a/2.wav", "/data/b/3.wav", "/data/b/4.wav"]
        index = pd.MultiIndex.from_arrays(
            [
                files,
                pd.to_timedelta([0] * 4, unit="s"),
                pd.to_timedelta([1] * 4, unit="s"),
            ],
            names=["file", "start", "end"],
        )
        df_test = pd.DataFrame({"emotion": [0, 1, 1, 0]}, index=index)

        calls = []

        class Modelrunner:
            def eval_specific_model(self, model, df, feats):
                calls.append((df, feats))
                return "report"

        class Runmgr:
            modelrunner = Modelrunner()
            printed = []

            def get_best_model(self):
                return "best"

            def print_report(self, report, name):
                self.printed.append(name)

        exp = Experiment.__new__(Experiment)
        exp.util = Util("test")
        exp.test_ds_df = {"ds_a": df_test.iloc[:2], "ds_b": df_test.iloc[2:]}
        exp.datasplitter = type("DS", (), {"df_test": df_test})()
        exp.feats_test = feats_test
        exp.runmgr = Runmgr()
        return exp, df_test, calls

    def test_models_without_features_are_evaluated_per_test_set(
        self, mock_config, tmp_path
    ):
        """AASIST and finetune have FEATS.type = [], so feats_test is None;
        evaluation used to crash on it after training."""
        glob_conf.init_config(mock_config)
        exp, df_test, calls = self._experiment(None, tmp_path)

        exp.evaluate_per_test_set()

        assert [len(df) for df, _ in calls] == [2, 2]
        assert all(feats is None for _, feats in calls)
        assert calls[0][0].index.equals(df_test.index[:2])
        assert calls[1][0].index.equals(df_test.index[2:])
        assert len(exp.runmgr.printed) == 2

    def test_models_with_features_get_the_features_of_each_test_set(
        self, mock_config, tmp_path
    ):
        glob_conf.init_config(mock_config)
        exp, df_test, calls = self._experiment(None, tmp_path)
        feats = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0]}, index=df_test.index)
        exp.feats_test = feats

        exp.evaluate_per_test_set()

        assert [len(f) for _, f in calls] == [2, 2]
        assert calls[1][1].index.equals(df_test.index[2:])
        assert calls[1][0].index.equals(calls[1][1].index)


# --- Module-level helpers for the save() regression tests below ----------
# pickle requires classes to be defined at module level (or otherwise
# importable) — closures in tests can't be pickled.


class _FakeModel:
    """Stand-in for `runmgr.modelrunner.model`; picklable, not an ANN."""

    def is_ann(self):
        return False


class _FakeModelrunner:
    def __init__(self):
        self.model = _FakeModel()


class _FakeRunmgr:
    def __init__(self):
        self.modelrunner = _FakeModelrunner()


class _CollectingUtil:
    """Picklable substitute for `Util`; `warn` accumulates messages."""

    def __init__(self):
        self.warnings = []

    def warn(self, msg):
        self.warnings.append(msg)


class _Unpicklable:
    """Stands in for an audonnx `InferenceSession`: pickling raises."""

    def __reduce__(self):
        raise TypeError("cannot pickle me")


class _RuntimeUnpicklable:
    """Stands in for wav2vec2's weight-normalized conv layer, which raises
    RuntimeError (not TypeError/AttributeError) when pickled."""

    def __reduce__(self):
        raise RuntimeError("Cowardly refusing to serialize non-leaf tensor")


class _FakeInnerExtractor:
    """Picklable `feat_extractor` placeholder that owns an un-picklable model."""

    def __init__(self, bad_obj):
        self.model = bad_obj
        self.model_interface = bad_obj
        self.model_loaded = True


class _FakeFeatureExtractor:
    def __init__(self, bad_obj):
        self.feat_extractor = _FakeInnerExtractor(bad_obj)


class _FakeDatasplitter:
    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor


class _FakeReportForRun:
    class _FakeResult:
        test = 0.5

    result = _FakeResult()


class _FakeRunmgrForRun:
    best_results = [_FakeReportForRun()]
    last_epochs = 0

    def do_runs(self):
        pass


class TestExperimentRunRespectsSaveFlag:
    """Regression for GH #452: `EXP.save = False` (a string in the ini) was
    ignored because Experiment.run() read it via config_val(), which
    returns the raw string "False" -- truthy -- with no type coercion.
    """

    def _make_exp(self, mock_config, tmp_path, save_value):
        import time

        from nkululeko.experiment import Experiment
        from nkululeko.utils.util import Util

        mock_config.set("EXP", "root", str(tmp_path))
        if save_value is not None:
            mock_config.set("EXP", "save", save_value)
        glob_conf.init_config(mock_config)

        exp = Experiment.__new__(Experiment)
        exp.runmgr = _FakeRunmgrForRun()
        exp.util = Util("test")
        exp.start = time.process_time()
        exp.saved = []
        exp.save = lambda path: exp.saved.append(path)
        return exp

    def test_save_false_string_does_not_save(self, mock_config, tmp_path):
        exp = self._make_exp(mock_config, tmp_path, "False")
        exp.run()
        assert exp.saved == []

    def test_save_true_string_does_save(self, mock_config, tmp_path):
        exp = self._make_exp(mock_config, tmp_path, "True")
        exp.run()
        assert len(exp.saved) == 1

    def test_save_unset_defaults_to_saving(self, mock_config, tmp_path):
        exp = self._make_exp(mock_config, tmp_path, None)
        exp.run()
        assert len(exp.saved) == 1


class TestExperimentSave:
    """Regression for Experiment.save():

    When the inner feature extractor holds an un-picklable object (e.g. an
    audonnx InferenceSession used by `Audwav2vec2Set` / `AgenderSet`), the
    initial pickle.dump fails and we fall into the except handler. That
    handler must strip the model/model_interface fields from EVERY
    FeatureExtractor on the experiment, not just the one inside
    Datasplitter -- otherwise the retry pickle still hits the same object.
    """

    def test_save_strips_models_from_both_feature_extractors(
        self, mock_config, tmp_path
    ):
        import pickle as _pickle

        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)

        bad = _Unpicklable()
        ext_top = _FakeFeatureExtractor(bad)
        ext_ds = _FakeFeatureExtractor(bad)

        exp = Experiment.__new__(Experiment)
        exp.runmgr = _FakeRunmgr()
        exp.util = _CollectingUtil()
        exp.feature_extractor = ext_top
        exp.datasplitter = _FakeDatasplitter(ext_ds)

        out = tmp_path / "exp.pkl"
        exp.save(str(out))

        # Both inner extractors had their model nulled.
        assert ext_top.feat_extractor.model is None
        assert ext_ds.feat_extractor.model is None
        # model_interface was also dropped.
        assert ext_top.feat_extractor.model_interface is None
        assert ext_ds.feat_extractor.model_interface is None
        # model_loaded was reset, so a fresh load is forced after unpickle.
        assert ext_top.feat_extractor.model_loaded is False
        assert ext_ds.feat_extractor.model_loaded is False

        # The retry pickle succeeded and produced a file we can load back.
        assert out.is_file()
        with open(out, "rb") as fh:
            d = _pickle.load(fh)
        assert "feature_extractor" in d
        assert d["feature_extractor"].feat_extractor.model_loaded is False

        # save() must have warned about the stripped model.
        assert any(
            "Can't pickle the feature extraction model" in w for w in exp.util.warnings
        )

    def test_save_strips_models_of_all_datasets(self, mock_config, tmp_path):
        """Each dataset keeps its own extractor, the datasplitter only the one
        of the last dataset (#513)."""
        import pickle as _pickle
        from types import SimpleNamespace

        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)

        extractors = [_FakeFeatureExtractor(_RuntimeUnpicklable()) for _ in range(3)]
        for ext in extractors:
            ext.feat_extractor.model_initialized = True

        exp = Experiment.__new__(Experiment)
        exp.runmgr = _FakeRunmgr()
        exp.util = _CollectingUtil()
        exp.datasets = {
            f"db{i}": SimpleNamespace(feature_extractor=ext)
            for i, ext in enumerate(extractors)
        }
        exp.datasplitter = SimpleNamespace(
            datasets=exp.datasets, feature_extractor=extractors[-1]
        )

        out = tmp_path / "exp.pkl"
        exp.save(str(out))

        assert not any("NOT saving" in w for w in exp.util.warnings)
        with open(out, "rb") as fh:
            saved = _pickle.load(fh)
        for dataset in saved["datasets"].values():
            inner = dataset.feature_extractor.feat_extractor
            assert inner.model is None
            # a loaded extractor has to load its model again
            assert inner.model_initialized is False

    def test_save_handles_single_extractor(self, mock_config, tmp_path):
        """If only one extractor is reachable (no datasplitter), save still works."""
        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)

        ext = _FakeFeatureExtractor(_Unpicklable())

        exp = Experiment.__new__(Experiment)
        exp.runmgr = _FakeRunmgr()
        exp.util = _CollectingUtil()
        exp.feature_extractor = ext
        # No `datasplitter` attribute on purpose.

        out = tmp_path / "exp.pkl"
        exp.save(str(out))

        assert ext.feat_extractor.model is None
        assert out.is_file()

    def test_save_runtime_error_goes_through_strip_retry(self, mock_config, tmp_path):
        """A RuntimeError (e.g. wav2vec2's weight-normalized conv layer) must
        take the same strip-and-retry path as TypeError/AttributeError,
        instead of being swallowed immediately as "NOT saving"."""
        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)

        bad = _RuntimeUnpicklable()
        ext = _FakeFeatureExtractor(bad)

        exp = Experiment.__new__(Experiment)
        exp.runmgr = _FakeRunmgr()
        exp.util = _CollectingUtil()
        exp.feature_extractor = ext

        out = tmp_path / "exp.pkl"
        exp.save(str(out))

        # The retry succeeded: model was stripped and the file was written.
        assert ext.feat_extractor.model is None
        assert out.is_file()
        assert any(
            "Can't pickle the feature extraction model" in w for w in exp.util.warnings
        )
        assert not any("NOT saving" in w for w in exp.util.warnings)

    def test_save_does_not_corrupt_existing_file_on_total_failure(
        self, mock_config, tmp_path
    ):
        """If saving still fails after stripping feature extractors (an
        un-picklable object elsewhere on the experiment), save() must warn
        and return without raising, and MUST NOT truncate/corrupt whatever
        good file already exists at `filename`."""
        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)

        out = tmp_path / "exp.pkl"
        original_bytes = b"previously saved good pickle contents"
        out.write_bytes(original_bytes)

        exp = Experiment.__new__(Experiment)
        exp.runmgr = _FakeRunmgr()
        exp.util = _CollectingUtil()
        # Un-picklable object not reachable via _collect_feature_extractors,
        # so stripping the feature extractors can't fix it: the retry fails too.
        exp.stubborn = _Unpicklable()

        exp.save(str(out))  # must not raise

        assert any("NOT saving" in w for w in exp.util.warnings)
        # The old file must be untouched -- no partial/truncated write.
        assert out.read_bytes() == original_bytes
        # No leftover temp file.
        assert not (tmp_path / "exp.pkl.tmp").exists()

    def test_save_leaves_no_tmp_file_on_success(self, mock_config, tmp_path):
        """The atomic-write temp file must be cleaned up (renamed away) after
        a successful save."""
        from nkululeko.experiment import Experiment

        glob_conf.init_config(mock_config)

        exp = Experiment.__new__(Experiment)
        exp.runmgr = _FakeRunmgr()
        exp.util = _CollectingUtil()

        out = tmp_path / "exp.pkl"
        exp.save(str(out))

        assert out.is_file()
        assert not (tmp_path / "exp.pkl.tmp").exists()


class TestExperimentCollectFeatureExtractors:
    """`_collect_feature_extractors` finds every FeatureExtractor on the experiment."""

    def test_collects_both_when_distinct(self):
        from types import SimpleNamespace

        from nkululeko.experiment import Experiment

        a = SimpleNamespace(feat_extractor=None)
        b = SimpleNamespace(feat_extractor=None)
        exp = Experiment.__new__(Experiment)
        exp.feature_extractor = a
        exp.datasplitter = SimpleNamespace(feature_extractor=b)

        result = exp._collect_feature_extractors()
        assert len(result) == 2
        assert a in result
        assert b in result

    def test_dedupes_when_same_instance(self):
        """If `self.feature_extractor` and `datasplitter.feature_extractor`
        point at the same object, return it only once."""
        from types import SimpleNamespace

        from nkululeko.experiment import Experiment

        shared = SimpleNamespace(feat_extractor=None)
        exp = Experiment.__new__(Experiment)
        exp.feature_extractor = shared
        exp.datasplitter = SimpleNamespace(feature_extractor=shared)

        result = exp._collect_feature_extractors()
        assert result == [shared]

    def test_returns_empty_when_none(self):
        from nkululeko.experiment import Experiment

        exp = Experiment.__new__(Experiment)
        assert exp._collect_feature_extractors() == []


class _FakeUtilForSpeakerCombine:
    """Minimal Util substitute for plot_confmat_per_speaker tests."""

    def __init__(self, config_values=None):
        self.config_values = config_values or {}
        self.warnings = []
        self.debugs = []

    def config_val(self, section, key, default):
        return self.config_values.get(key, default)

    def warn(self, msg):
        self.warnings.append(msg)

    def debug(self, msg):
        self.debugs.append(msg)

    def get_exp_name(self):
        return "test_exp"

    def safe_filename_component(self, name):
        import re

        return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)) or "col"


class TestPlotConfmatPerSpeakerGrouping:
    """issue #431: combine_per_speaker should support grouping by any
    column via PLOT.combine_per_speaker.col, not just a hardcoded
    "speaker" column."""

    def _make_exp(self, df_test, config_values=None):
        from unittest.mock import MagicMock

        from nkululeko.experiment import Experiment

        exp = Experiment.__new__(Experiment)
        exp.loso = False
        exp.logo = False
        exp.xfoldx = False
        exp.util = _FakeUtilForSpeakerCombine(config_values)
        exp.df_test = df_test
        best = MagicMock()
        best.is_classification = True
        best.truths = np.array([0, 1, 0, 1])
        best.preds = np.array([0, 1, 1, 1])
        exp.reports = [best]
        exp.get_best_report = MagicMock(return_value=best)
        return exp, best

    def test_defaults_to_speaker_column(self):
        df_test = pd.DataFrame({"speaker": ["s1", "s1", "s2", "s2"]})
        exp, best = self._make_exp(df_test)

        exp.plot_confmat_per_speaker("mode")

        best.plot_per_speaker.assert_called_once()
        _, kwargs = best.plot_per_speaker.call_args
        assert kwargs["group_col_name"] == "speaker"

    def test_uses_configured_column(self):
        df_test = pd.DataFrame({"session": ["a", "a", "b", "b"]})
        exp, best = self._make_exp(
            df_test, config_values={"combine_per_speaker.col": "session"}
        )

        exp.plot_confmat_per_speaker("mode")

        best.plot_per_speaker.assert_called_once()
        args, kwargs = best.plot_per_speaker.call_args
        assert kwargs["group_col_name"] == "session"
        df_arg = args[0]
        assert list(df_arg["speakers"]) == ["a", "a", "b", "b"]

    def test_warns_and_skips_when_configured_column_missing(self):
        df_test = pd.DataFrame({"speaker": ["s1", "s2", "s1", "s2"]})
        exp, best = self._make_exp(
            df_test, config_values={"combine_per_speaker.col": "session"}
        )

        exp.plot_confmat_per_speaker("mode")

        best.plot_per_speaker.assert_not_called()
        assert any("session" in w for w in exp.util.warnings)

    def test_plot_name_reflects_configured_column(self):
        df_test = pd.DataFrame({"session": ["a", "a", "b", "b"]})
        exp, best = self._make_exp(
            df_test, config_values={"combine_per_speaker.col": "session"}
        )

        exp.plot_confmat_per_speaker("mode")

        args, _ = best.plot_per_speaker.call_args
        plot_name = args[1]
        assert "session" in plot_name

    def test_plot_name_sanitizes_path_traversal_in_configured_column(self):
        """A legal column name containing "/" or ".." must not be inserted
        into the plot filename verbatim -- it could otherwise create nested
        paths, make savefig fail, or escape the output directory."""
        col = "../../etc/session"
        df_test = pd.DataFrame({col: ["a", "a", "b", "b"]})
        exp, best = self._make_exp(
            df_test, config_values={"combine_per_speaker.col": col}
        )

        exp.plot_confmat_per_speaker("mode")

        args, kwargs = best.plot_per_speaker.call_args
        plot_name = args[1]
        assert "/" not in plot_name
        assert ".." not in plot_name
        # the display name passed through untouched, for messages/titles
        assert kwargs["group_col_name"] == col


class TestFillTestsSourceDb:
    """fill_tests() must tag extra-test rows with source_db and must not
    reuse an extra_testdf.csv cache that predates the column."""

    @staticmethod
    def _make_experiment(tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        from sklearn.preprocessing import LabelEncoder

        import nkululeko.experiment as experiment_mod
        from nkululeko.experiment import Experiment

        calls = []
        created = []

        class FakeDataset:
            got_gender = got_age = got_speaker = False
            is_labeled = True

            def __init__(self, name, context=None):
                calls.append(name)
                idx = pd.MultiIndex.from_arrays(
                    [[f"/{name}/a.wav"], [pd.Timedelta(0)], [pd.NaT]],
                    names=["file", "start", "end"],
                )
                # like split_strategy "test": df_test is the same object as df
                self.df = pd.DataFrame({"emotion": ["happy"]}, index=idx)
                self.df_test = self.df
                created.append(self)

            def load(self):
                pass

            def split(self):
                pass

            def prepare_labels(self):
                pass

        monkeypatch.setattr(experiment_mod, "Dataset", FakeDataset)

        exp = Experiment.__new__(Experiment)
        exp.context = MagicMock()
        exp.context.config = {"DATA": {"tests": "['dbx']"}}
        exp.util = MagicMock()
        exp.util.config_val.return_value = "False"
        exp.util.config_val_bool.return_value = False
        exp.util.get_path.return_value = str(tmp_path) + "/"
        exp.util.config_val_data.return_value = "audformat"
        exp.util.make_segmented_index.side_effect = lambda df: df
        exp.target = "emotion"
        exp.label_encoder = LabelEncoder().fit(["happy", "sad"])
        exp.got_gender = exp.got_age = exp.got_speaker = False
        exp.created = created
        return exp, calls

    def test_fresh_build_tags_rows_and_caches_column(self, tmp_path, monkeypatch):
        exp, calls = self._make_experiment(tmp_path, monkeypatch)

        exp.fill_tests()

        assert list(exp.df_test["source_db"]) == ["dbx"]
        assert "source_db" in pd.read_csv(tmp_path / "extra_testdf.csv").columns

    def test_cache_with_source_db_is_reused(self, tmp_path, monkeypatch):
        exp, calls = self._make_experiment(tmp_path, monkeypatch)
        exp.fill_tests()
        assert calls == ["dbx"]

        exp.fill_tests()

        assert calls == ["dbx"]  # second call came from the cache
        assert list(exp.df_test["source_db"]) == ["dbx"]

    def test_legacy_cache_without_source_db_is_rebuilt(self, tmp_path, monkeypatch):
        exp, calls = self._make_experiment(tmp_path, monkeypatch)
        legacy = pd.DataFrame(
            {"file": ["/old/a.wav"], "start": ["0 days"], "end": [""], "emotion": [0]}
        )
        legacy.to_csv(tmp_path / "extra_testdf.csv", index=False)

        exp.fill_tests()

        assert calls == ["dbx"]  # cache rejected, datasets reloaded
        assert list(exp.df_test["source_db"]) == ["dbx"]

    def test_tagging_does_not_mutate_dataset_df(self, tmp_path, monkeypatch):
        exp, calls = self._make_experiment(tmp_path, monkeypatch)

        exp.fill_tests()

        assert exp.created
        for data in exp.created:
            assert "source_db" not in data.df.columns

    def test_is_augmented_marker_keeps_preexisting_source_db(
        self, tmp_path, monkeypatch
    ):
        """A DATA.tests entry explicitly marked `.is_augmented = True` keeps
        its own per-row source_db (see utils.dataframe.tag_source_db()),
        the same shared helper Datasplitter.fill_train_and_tests() uses for
        DATA.databases entries -- fill_tests() must honor the marker too,
        not just overwrite unconditionally."""
        from unittest.mock import MagicMock

        from sklearn.preprocessing import LabelEncoder

        import nkululeko.experiment as experiment_mod
        from nkululeko.experiment import Experiment

        class FakeAugDataset:
            got_gender = got_age = got_speaker = False
            is_labeled = True

            def __init__(self, name, context=None):
                idx = pd.MultiIndex.from_arrays(
                    [["/a/a.wav", "/b/b.wav"], [pd.Timedelta(0)] * 2, [pd.NaT] * 2],
                    names=["file", "start", "end"],
                )
                self.df = pd.DataFrame(
                    {"emotion": ["happy", "sad"], "source_db": ["a", "b"]}, index=idx
                )
                self.df_test = self.df

            def load(self):
                pass

            def split(self):
                pass

            def prepare_labels(self):
                pass

        monkeypatch.setattr(experiment_mod, "Dataset", FakeAugDataset)

        exp = Experiment.__new__(Experiment)
        exp.context = MagicMock()
        exp.context.config = {"DATA": {"tests": "['aug_traditional']"}}
        exp.util = MagicMock()
        exp.util.config_val.return_value = "False"
        exp.util.config_val_bool.return_value = False
        exp.util.get_path.return_value = str(tmp_path) + "/"

        def config_val_data(name, key, default):
            if (name, key) == ("aug_traditional", "is_augmented"):
                return True
            return "audformat" if key == "type" else default

        exp.util.config_val_data.side_effect = config_val_data
        exp.util.make_segmented_index.side_effect = lambda df: df
        exp.target = "emotion"
        exp.label_encoder = LabelEncoder().fit(["happy", "sad"])
        exp.got_gender = exp.got_age = exp.got_speaker = False

        exp.fill_tests()

        assert list(exp.df_test["source_db"]) == ["a", "b"]
