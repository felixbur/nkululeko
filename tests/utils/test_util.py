"""Unit tests for Util class (nkululeko/utils/util.py)."""

import configparser
import logging
import os
import threading
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import audeer
import nkululeko.glob_conf as glob_conf
import nkululeko.utils.util as util_mod
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.util import Util, parse_bool


@pytest.fixture(autouse=True)
def setup_glob_conf(tmp_path):
    """Provide a minimal valid config for every test."""
    config = configparser.ConfigParser()
    config["EXP"] = {
        "type": "classification",
        "name": "testexp",
        "root": str(tmp_path),
    }
    config["DATA"] = {
        "target": "emotion",
        "databases": "['emodb']",
    }
    config["MODEL"] = {"type": "xgb"}
    config["FEATS"] = {"type": "['os']"}
    glob_conf.config = config
    yield
    glob_conf.config = None


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------


class TestUtilInit:
    def test_caller_stored(self):
        u = Util("mycaller")
        assert u.caller == "mycaller"

    def test_config_loaded_from_glob_conf(self):
        u = Util("test")
        assert u.config is not None

    def test_no_config_mode(self):
        u = Util("test", has_config=False)
        assert u.config is None

    def test_logger_created(self):
        u = Util("test")
        assert u.logger is not None


# ---------------------------------------------------------------------------
# config_val / config_val_list
# ---------------------------------------------------------------------------


class TestConfigVal:
    def test_returns_existing_value(self):
        u = Util("test")
        assert u.config_val("EXP", "type", "regression") == "classification"

    def test_returns_default_for_missing_key(self):
        u = Util("test")
        assert u.config_val("EXP", "no_such_key", "fallback") == "fallback"

    def test_returns_default_when_no_config(self):
        u = Util("test", has_config=False)
        assert u.config_val("EXP", "type", "fallback") == "fallback"

    def test_config_val_list_parses_list(self):
        u = Util("test")
        result = u.config_val_list("DATA", "databases", [])
        assert result == ["emodb"]

    def test_config_val_list_returns_default_for_missing(self):
        u = Util("test")
        result = u.config_val_list("DATA", "missing_key", ["default_item"])
        assert result == ["default_item"]


# ---------------------------------------------------------------------------
# config_val_bool
# ---------------------------------------------------------------------------


class TestConfigValBool:
    @pytest.mark.parametrize("value", ["True", "TRUE", "1", "yes", "  yes  "])
    def test_truthy_string_values(self, value):
        glob_conf.config["FEATS"]["no_reuse"] = value
        u = Util("test")
        assert u.config_val_bool("FEATS", "no_reuse", False) is True

    @pytest.mark.parametrize("value", ["False", "  False  "])
    def test_falsy_string_values(self, value):
        glob_conf.config["FEATS"]["no_reuse"] = value
        u = Util("test")
        assert u.config_val_bool("FEATS", "no_reuse", True) is False

    def test_returns_default_for_missing_key(self):
        u = Util("test")
        assert u.config_val_bool("FEATS", "nonexistent", False) is False
        assert u.config_val_bool("FEATS", "nonexistent", True) is True

    def test_returns_existing_bool_value(self):
        # ConfigParser stores strings only; verify bool defaults convert correctly
        u = Util("test", has_config=False)
        assert u.config_val_bool("FEATS", "no_reuse", True) is True
        assert u.config_val_bool("FEATS", "no_reuse", False) is False

    def test_rejects_arbitrary_code(self):
        glob_conf.config["FEATS"]["no_reuse"] = "__import__('os').system('echo hacked')"
        u = Util("test")
        # Should safely return False, not execute code
        assert u.config_val_bool("FEATS", "no_reuse", False) is False

    @pytest.mark.parametrize(
        "value, expected",
        [("True # why", True), ("False # why", False), ("'True'", True)],
    )
    def test_ignores_comments_and_quotes(self, value, expected):
        """A value with a comment worked with eval() and must keep working."""
        glob_conf.config["FEATS"]["no_reuse"] = value
        u = Util("test")
        assert u.config_val_bool("FEATS", "no_reuse", not expected) is expected

    def test_warns_if_not_a_boolean(self):
        glob_conf.config["FEATS"]["no_reuse"] = "Ture"
        u = Util("test")
        with patch.object(u, "warn") as warn:
            assert u.config_val_bool("FEATS", "no_reuse", True) is False
        assert "no_reuse" in warn.call_args[0][0]
        assert "Ture" in warn.call_args[0][0]


class TestParseBool:
    @pytest.mark.parametrize("value", ["Ture", "all", "2", "__import__('os')"])
    def test_rejects_other_values(self, value):
        with pytest.raises(ValueError, match="expected True or False"):
            parse_bool(value)


class TestWantsFeatureDistributions:
    @pytest.mark.parametrize(
        "value, expected",
        [
            ("True", True),
            ("all", True),  # used by the examples and the documentation
            ("top", True),
            ("all # features", True),
            ("False", False),
            ("False # features", False),
        ],
    )
    def test_values(self, value, expected):
        glob_conf.config["EXPL"] = {"feature_distributions": value}
        assert Util("test").wants_feature_distributions() is expected

    def test_default_is_off(self):
        assert Util("test").wants_feature_distributions() is False


# ---------------------------------------------------------------------------
# set_config_val
# ---------------------------------------------------------------------------


class TestSetConfigVal:
    def test_set_existing_section_key(self):
        u = Util("test")
        u.set_config_val("EXP", "type", "regression")
        assert u.config["EXP"]["type"] == "regression"

    def test_set_new_section_creates_it(self):
        u = Util("test")
        u.set_config_val("NEWSEC", "mykey", "myval")
        assert u.config["NEWSEC"]["mykey"] == "myval"


# ---------------------------------------------------------------------------
# exp_is_classification
# ---------------------------------------------------------------------------


class TestExpIsClassification:
    def test_classification_returns_true(self):
        u = Util("test")
        assert u.exp_is_classification() is True

    def test_regression_returns_false(self):
        glob_conf.config["EXP"]["type"] = "regression"
        u = Util("test")
        assert u.exp_is_classification() is False


# ---------------------------------------------------------------------------
# error()
# ---------------------------------------------------------------------------


class TestError:
    def test_raises_nkululuko_error_with_logger(self, caplog):
        u = Util("mycaller")
        with pytest.raises(NkululukoError, match="something went wrong"):
            u.error("something went wrong")

    def test_error_message_includes_caller_with_logger(self, caplog):
        u = Util("mycaller")
        with pytest.raises(NkululukoError) as exc_info:
            u.error("bad input")
        assert "mycaller" in str(exc_info.value)
        assert "bad input" in str(exc_info.value)

    def test_raises_nkululuko_error_without_logger(self, capsys):
        u = Util("nocaller")
        u.logger = None
        with pytest.raises(NkululukoError, match="no logger path"):
            u.error("no logger path")
        captured = capsys.readouterr()
        assert "no logger path" in captured.out
        assert "nocaller" in captured.out

    def test_print_path_uses_full_msg(self, capsys):
        u = Util("caller")
        u.logger = None
        with pytest.raises(NkululukoError):
            u.error("test message")
        captured = capsys.readouterr()
        assert "ERROR: caller: test message" in captured.out


# ---------------------------------------------------------------------------
# high_is_good
# ---------------------------------------------------------------------------


class TestHighIsGood:
    def test_classification_uar_is_high_good(self):
        u = Util("test")
        assert u.high_is_good() is True

    def test_classification_eer_is_not_high_good(self):
        glob_conf.config["MODEL"]["measure"] = "eer"
        u = Util("test")
        assert u.high_is_good() is False

    def test_regression_mse_is_not_high_good(self):
        glob_conf.config["EXP"]["type"] = "regression"
        glob_conf.config["MODEL"]["measure"] = "mse"
        u = Util("test")
        assert u.high_is_good() is False

    def test_regression_mae_is_not_high_good(self):
        glob_conf.config["EXP"]["type"] = "regression"
        glob_conf.config["MODEL"]["measure"] = "mae"
        u = Util("test")
        assert u.high_is_good() is False

    def test_regression_ccc_is_high_good(self):
        glob_conf.config["EXP"]["type"] = "regression"
        glob_conf.config["MODEL"]["measure"] = "ccc"
        u = Util("test")
        assert u.high_is_good() is True

    def test_regression_pcc_is_high_good(self):
        glob_conf.config["EXP"]["type"] = "regression"
        glob_conf.config["MODEL"]["measure"] = "pcc"
        u = Util("test")
        assert u.high_is_good() is True


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


class TestNumericHelpers:
    def test_to_3_digits_truncates(self):
        u = Util("test")
        assert u.to_3_digits(0.12345) == pytest.approx(0.123)

    def test_to_3_digits_str_format(self):
        u = Util("test")
        assert u.to_3_digits_str(0.12345) == "0.123"

    def test_to_3_digits_str_zero(self):
        u = Util("test")
        assert u.to_3_digits_str(0.0) == "0.000"

    def test_to_4_digits_truncates(self):
        u = Util("test")
        assert u.to_4_digits(0.123456) == pytest.approx(0.1234)

    def test_to_4_digits_str_format(self):
        u = Util("test")
        assert u.to_4_digits_str(0.12345) == "0.1234"

    def test_to_4_digits_str_nan(self):

        u = Util("test")
        assert u.to_4_digits_str(float("nan")) == "nan"


# ---------------------------------------------------------------------------
# setup_logging / file handler
# ---------------------------------------------------------------------------


class TestSetupLogging:
    def _reset_logger(self):
        """Remove all handlers from the shared module logger between tests."""
        logger = logging.getLogger(util_mod.__name__)
        for h in logger.handlers[:]:
            h.close()
            logger.removeHandler(h)

    def setup_method(self):
        self._reset_logger()

    def teardown_method(self):
        self._reset_logger()

    def test_file_handler_created_when_exp_config_present(self, tmp_path):
        glob_conf.config["EXP"]["root"] = str(tmp_path)
        glob_conf.config["EXP"]["name"] = "logtest"
        Util("test")
        logger = logging.getLogger(util_mod.__name__)
        file_handlers = [
            h for h in logger.handlers if isinstance(h, logging.FileHandler)
        ]
        assert len(file_handlers) == 1
        assert file_handlers[0].baseFilename.endswith(".log")

    def test_no_duplicate_file_handler_on_second_util(self, tmp_path):
        glob_conf.config["EXP"]["root"] = str(tmp_path)
        glob_conf.config["EXP"]["name"] = "logtest"
        Util("test")
        Util("test2")
        logger = logging.getLogger(util_mod.__name__)
        file_handlers = [
            h for h in logger.handlers if isinstance(h, logging.FileHandler)
        ]
        assert len(file_handlers) == 1

    def test_file_handler_replaced_when_experiment_changes(self, tmp_path):
        # First experiment
        glob_conf.config["EXP"]["root"] = str(tmp_path)
        glob_conf.config["EXP"]["name"] = "exp_one"
        Util("test")
        logger = logging.getLogger(util_mod.__name__)
        first_handlers = [
            h for h in logger.handlers if isinstance(h, logging.FileHandler)
        ]
        assert len(first_handlers) == 1
        first_path = first_handlers[0].baseFilename

        # Second experiment with different name
        glob_conf.config["EXP"]["name"] = "exp_two"
        Util("test")
        second_handlers = [
            h for h in logger.handlers if isinstance(h, logging.FileHandler)
        ]
        assert len(second_handlers) == 1
        assert second_handlers[0].baseFilename != first_path
        assert "exp_two" in second_handlers[0].baseFilename

    def test_no_file_handler_without_config(self, tmp_path):
        glob_conf.config = None
        Util("test", has_config=False)
        logger = logging.getLogger(util_mod.__name__)
        file_handlers = [
            h for h in logger.handlers if isinstance(h, logging.FileHandler)
        ]
        assert len(file_handlers) == 0

    def test_oserror_falls_back_to_console_only(self, tmp_path, monkeypatch):
        glob_conf.config["EXP"]["root"] = str(tmp_path)
        glob_conf.config["EXP"]["name"] = "logtest"

        def raise_oserror(*a, **kw):
            raise OSError("disk full")

        monkeypatch.setattr(audeer, "mkdir", raise_oserror)
        Util("test")  # Should not raise
        logger = logging.getLogger(util_mod.__name__)
        file_handlers = [
            h for h in logger.handlers if isinstance(h, logging.FileHandler)
        ]
        assert len(file_handlers) == 0

    def test_no_duplicate_handlers_under_concurrent_access(self, tmp_path):
        """Concurrent Util creation should not produce duplicate handlers.

        setup_method/teardown_method reset the shared logger before and after
        this test, so it starts from a known-empty handler list regardless of
        what other tests in this run have done.
        """
        glob_conf.config["EXP"]["root"] = str(tmp_path)
        glob_conf.config["EXP"]["name"] = "concurrent_test"

        logger = logging.getLogger(util_mod.__name__)
        barrier = threading.Barrier(10)
        errors = []

        def create_util():
            try:
                # Synchronize threads to maximize the chance of exercising the race
                barrier.wait()
                Util("test")
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(exc)

        threads = [threading.Thread(target=create_util) for _ in range(10)]

        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        # Ensure no thread failed
        assert not errors

        console_handlers = [
            h
            for h in logger.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
        ]
        file_handlers = [
            h for h in logger.handlers if isinstance(h, logging.FileHandler)
        ]

        # The race being tested affects both console and file handlers.
        assert len(console_handlers) == 1
        assert len(file_handlers) == 1


# ---------------------------------------------------------------------------
# get_path()
# ---------------------------------------------------------------------------


class TestGetPath:
    def test_no_config_fig_dir_default(self, tmp_path, monkeypatch):
        glob_conf.config = None
        monkeypatch.chdir(tmp_path)
        u = Util("test", has_config=False)
        path = u.get_path("fig_dir")
        assert path == "./images/"
        assert (tmp_path / "images").is_dir()

    def test_no_config_res_dir_default(self, tmp_path, monkeypatch):
        glob_conf.config = None
        monkeypatch.chdir(tmp_path)
        u = Util("test", has_config=False)
        path = u.get_path("res_dir")
        assert path == "./results/"
        assert (tmp_path / "results").is_dir()

    def test_no_config_model_dir_default(self, tmp_path, monkeypatch):
        glob_conf.config = None
        monkeypatch.chdir(tmp_path)
        u = Util("test", has_config=False)
        path = u.get_path("model_dir")
        assert path == "./models/"
        assert (tmp_path / "models").is_dir()

    def test_no_config_cache_default(self, tmp_path, monkeypatch):
        glob_conf.config = None
        monkeypatch.chdir(tmp_path)
        u = Util("test", has_config=False)
        path = u.get_path("cache")
        assert path == "./cache/"
        assert (tmp_path / "cache").is_dir()

    def test_no_config_unknown_entry_returns_store(self, tmp_path, monkeypatch):
        glob_conf.config = None
        monkeypatch.chdir(tmp_path)
        u = Util("test", has_config=False)
        path = u.get_path("anything_else")
        assert path == "./store/"
        assert (tmp_path / "store").is_dir()

    def test_with_config_fig_dir_uses_root_and_name(self):
        u = Util("test")
        path = u.get_path("fig_dir")
        assert "testexp" in path
        assert "images" in path

    def test_with_config_res_dir_uses_root_and_name(self):
        u = Util("test")
        path = u.get_path("res_dir")
        assert "testexp" in path
        assert "results" in path

    def test_with_config_unknown_key_defaults_to_store(self):
        u = Util("test")
        path = u.get_path("unknown_key")
        assert "store" in path

    def test_get_path_creates_directory(self, tmp_path):
        glob_conf.config["EXP"]["root"] = str(tmp_path)
        glob_conf.config["EXP"]["name"] = "newexp"
        u = Util("test")
        path = u.get_path("res_dir")
        assert os.path.isdir(path)


# ---------------------------------------------------------------------------
# check_class_label()
# ---------------------------------------------------------------------------


class TestCheckClassLabel:
    def test_renames_class_label_to_target(self):
        u = Util("test")
        df = pd.DataFrame({"emotion": [1, 2], "class_label": ["A", "B"]})
        result = u.check_class_label(df)
        assert "class_label" not in result.columns
        assert "emotion" in result.columns
        # class_label becomes emotion (old emotion column dropped)
        assert list(result["emotion"]) == ["A", "B"]

    def test_no_class_label_column_unchanged(self):
        u = Util("test")
        df = pd.DataFrame({"emotion": [1, 2, 3], "other": [4, 5, 6]})
        result = u.check_class_label(df)
        assert list(result.columns) == ["emotion", "other"]

    def test_no_target_key_in_config_unchanged(self):
        # Remove the target key so config_val returns None (the default)
        del glob_conf.config["DATA"]["target"]
        u = Util("test")
        df = pd.DataFrame({"emotion": [1], "class_label": ["A"]})
        result = u.check_class_label(df)
        # target is None → condition is False, no rename
        assert "class_label" in result.columns


# ---------------------------------------------------------------------------
# config_val_data()
# ---------------------------------------------------------------------------


class TestConfigValData:
    def test_returns_value_from_main_config(self):
        glob_conf.config["DATA"]["emodb.db_path"] = "/some/path"
        u = Util("test")
        result = u.config_val_data("emodb", "db_path", "default")
        assert result == "/some/path"

    def test_returns_default_when_key_missing(self):
        u = Util("test")
        result = u.config_val_data("emodb", "nonexistent", "fallback")
        assert result == "fallback"

    def test_strips_quotes_from_value(self):
        glob_conf.config["DATA"]["emodb.db_path"] = "'quoted/path'"
        u = Util("test")
        result = u.config_val_data("emodb", "db_path", "default")
        assert result == "quoted/path"

    def test_empty_key_looks_up_dataset_directly(self):
        glob_conf.config["DATA"]["emodb"] = "/direct/path"
        u = Util("test")
        result = u.config_val_data("emodb", "", "fallback")
        assert result == "/direct/path"


# ---------------------------------------------------------------------------
# handle_nan()
# ---------------------------------------------------------------------------


class TestHandleNan:
    @pytest.fixture(autouse=True)
    def reset_nan_strategy(self):
        """Remove any nan_strategy override after each test."""
        yield
        glob_conf.config.remove_option("FEATS", "nan_strategy")

    def test_no_nan_returns_unchanged(self):
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        result = u.handle_nan(df, context="test")
        pd.testing.assert_frame_equal(result, df)

    def test_default_strategy_fills_with_zero(self):
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 4.0]})
        result = u.handle_nan(df, context="test")
        assert not result.isna().any().any()
        assert result.iloc[1, 0] == pytest.approx(0.0)
        assert result.iloc[0, 1] == pytest.approx(0.0)

    def test_mean_strategy(self):
        glob_conf.config["FEATS"]["nan_strategy"] = "mean"
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, 3.0, np.nan], "b": [2.0, np.nan, 6.0]})
        result = u.handle_nan(df, context="test")
        assert not result.isna().any().any()
        assert result.iloc[2, 0] == pytest.approx(2.0)  # mean of 1, 3
        assert result.iloc[1, 1] == pytest.approx(4.0)  # mean of 2, 6

    def test_median_strategy(self):
        glob_conf.config["FEATS"]["nan_strategy"] = "median"
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, 3.0, 5.0, np.nan]})
        result = u.handle_nan(df, context="test")
        assert not result.isna().any().any()
        assert result.iloc[3, 0] == pytest.approx(3.0)  # median of 1, 3, 5

    def test_mean_strategy_handles_non_numeric_columns(self):
        glob_conf.config["FEATS"]["nan_strategy"] = "mean"
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, 3.0, np.nan], "b": ["x", None, "z"]})
        result = u.handle_nan(df, context="test")
        assert not result.isna().any().any()
        assert result.iloc[2, 0] == pytest.approx(2.0)
        assert result.iloc[1, 1] == pytest.approx(0.0)

    def test_invalid_strategy_falls_back_to_zero_and_logs_actual_strategy(self, caplog):
        glob_conf.config["FEATS"]["nan_strategy"] = "invalid"
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, np.nan]})
        with caplog.at_level(logging.WARNING):
            result = u.handle_nan(df, context="test")
        assert not result.isna().any().any()
        assert result.iloc[1, 0] == pytest.approx(0.0)
        assert "unknown NaN strategy 'invalid'" in caplog.text
        assert "strategy 'zero'" in caplog.text

    def test_drop_strategy_can_be_disallowed_to_preserve_row_alignment(self, caplog):
        glob_conf.config["FEATS"]["nan_strategy"] = "drop"
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, np.nan], "b": [3.0, 4.0]})
        with caplog.at_level(logging.WARNING):
            result = u.handle_nan(df, context="Model, train", allow_drop=False)
        assert len(result) == 2
        assert not result.isna().any().any()
        assert result.iloc[1, 0] == pytest.approx(0.0)
        assert "drop" in caplog.text
        assert "misalign features and labels" in caplog.text

    def test_drop_strategy(self):
        glob_conf.config["FEATS"]["nan_strategy"] = "drop"
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0]})
        result = u.handle_nan(df, context="test")
        assert len(result) == 2
        assert not result.isna().any().any()

    def test_warns_with_count_and_percentage(self, caplog):
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 4.0]})
        with caplog.at_level(logging.WARNING):
            u.handle_nan(df, context="Model, train")
        assert "2 NaN values" in caplog.text
        assert "50.0%" in caplog.text
        assert "Model, train" in caplog.text

    def test_mean_strategy_all_nan_column_falls_back_to_zero(self):
        glob_conf.config["FEATS"]["nan_strategy"] = "mean"
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, 3.0], "b": [np.nan, np.nan]})
        result = u.handle_nan(df, context="test")
        assert not result.isna().any().any()
        assert result.iloc[0, 1] == pytest.approx(0.0)
        assert result.iloc[1, 1] == pytest.approx(0.0)

    def test_median_strategy_all_nan_column_falls_back_to_zero(self):
        glob_conf.config["FEATS"]["nan_strategy"] = "median"
        u = Util("test")
        df = pd.DataFrame({"a": [1.0, 3.0], "b": [np.nan, np.nan]})
        result = u.handle_nan(df, context="test")
        assert not result.isna().any().any()
        assert result.iloc[0, 1] == pytest.approx(0.0)
        assert result.iloc[1, 1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# append_to_result_file
# ---------------------------------------------------------------------------


class TestAppendToResultFile:
    def test_creates_file_and_writes_line(self, tmp_path):
        u = Util("test")
        path = str(tmp_path / "results.txt")
        u.append_to_result_file(path, "hello")
        assert (tmp_path / "results.txt").read_text() == "hello\n"

    def test_appends_multiple_lines(self, tmp_path):
        u = Util("test")
        path = str(tmp_path / "results.txt")
        u.append_to_result_file(path, "line1")
        u.append_to_result_file(path, "line2")
        lines = (tmp_path / "results.txt").read_text().splitlines()
        assert lines == ["line1", "line2"]

    def test_appends_to_existing_content(self, tmp_path):
        p = tmp_path / "results.txt"
        p.write_text("existing\n")
        u = Util("test")
        u.append_to_result_file(str(p), "new")
        lines = p.read_text().splitlines()
        assert lines == ["existing", "new"]

    def test_does_not_duplicate_existing_line(self, tmp_path):
        p = tmp_path / "results.txt"
        p.write_text("already here\n")
        u = Util("test")
        u.append_to_result_file(str(p), "already here")
        assert p.read_text() == "already here\n"

    def test_duplicate_check_is_exact_match(self, tmp_path):
        u = Util("test")
        path = str(tmp_path / "results.txt")
        u.append_to_result_file(path, "line")
        u.append_to_result_file(path, "line extra")
        lines = (tmp_path / "results.txt").read_text().splitlines()
        assert lines == ["line", "line extra"]


# ---------------------------------------------------------------------------
# filter_filepath
# ---------------------------------------------------------------------------


class TestFilterFilepath:
    """Regression: a file with multiple segments/utterances must not be
    over-matched. filter_filepath used to match only on (grandparent dir,
    parent dir, file name), ignoring start/end entirely -- so aligning a
    small split (e.g. a cached train/test selection) against a larger,
    unfiltered feature set pulled in *every* segment of any file the split
    happened to touch, not just the specific segments actually selected.
    """

    def test_disambiguates_multiple_segments_of_same_file(self):
        u = Util("test")
        idx_target = pd.MultiIndex.from_tuples(
            [
                ("/data/a.wav", pd.Timedelta(0), pd.Timedelta(seconds=1)),
                ("/data/a.wav", pd.Timedelta(seconds=1), pd.Timedelta(seconds=2)),
                ("/data/a.wav", pd.Timedelta(seconds=2), pd.Timedelta(seconds=3)),
                ("/data/b.wav", pd.Timedelta(0), pd.Timedelta(seconds=1)),
            ],
            names=["file", "start", "end"],
        )
        df_target = pd.DataFrame({"x": [1, 2, 3, 4]}, index=idx_target)

        # df_source selected only ONE of a.wav's three segments.
        idx_source = pd.MultiIndex.from_tuples(
            [("/data/a.wav", pd.Timedelta(seconds=1), pd.Timedelta(seconds=2))],
            names=["file", "start", "end"],
        )
        df_source = pd.DataFrame({"y": [1]}, index=idx_source)

        u = Util("test")
        result = u.filter_filepath(df_source, df_target)

        assert len(result) == 1
        assert result["x"].iloc[0] == 2

    def test_matches_when_file_and_segment_align(self):
        u = Util("test")
        idx = pd.MultiIndex.from_tuples(
            [("/data/a.wav", pd.Timedelta(0), pd.Timedelta(seconds=1))],
            names=["file", "start", "end"],
        )
        df_source = pd.DataFrame({"y": [1]}, index=idx)
        df_target = pd.DataFrame({"x": [10]}, index=idx)

        result = u.filter_filepath(df_source, df_target)

        assert len(result) == 1

    def test_robust_to_different_absolute_path_prefix(self):
        """The file-path component still matches on (grandparent, parent,
        filename), so the same logical file under a different absolute
        path prefix continues to match -- this is the reason
        filter_filepath doesn't just compare full paths."""
        u = Util("test")
        idx_source = pd.MultiIndex.from_tuples(
            [
                (
                    "/home/alice/data/sess1/a.wav",
                    pd.Timedelta(0),
                    pd.Timedelta(seconds=1),
                )
            ],
            names=["file", "start", "end"],
        )
        idx_target = pd.MultiIndex.from_tuples(
            [
                (
                    "/mnt/shared/data/sess1/a.wav",
                    pd.Timedelta(0),
                    pd.Timedelta(seconds=1),
                )
            ],
            names=["file", "start", "end"],
        )
        df_source = pd.DataFrame({"y": [1]}, index=idx_source)
        df_target = pd.DataFrame({"x": [10]}, index=idx_target)

        result = u.filter_filepath(df_source, df_target)

        assert len(result) == 1

    def test_plain_filewise_index_still_works(self):
        """Non-segmented (single-level) indices are unaffected."""
        u = Util("test")
        df_source = pd.DataFrame(
            {"y": [1]}, index=pd.Index(["/data/a.wav"], name="file")
        )
        df_target = pd.DataFrame(
            {"x": [10, 20]},
            index=pd.Index(["/data/a.wav", "/data/b.wav"], name="file"),
        )

        result = u.filter_filepath(df_source, df_target)

        assert len(result) == 1
        assert result["x"].iloc[0] == 10

    def test_no_match_returns_empty(self):
        u = Util("test")
        idx_source = pd.MultiIndex.from_tuples(
            [("/data/a.wav", pd.Timedelta(0), pd.Timedelta(seconds=1))],
            names=["file", "start", "end"],
        )
        idx_target = pd.MultiIndex.from_tuples(
            [("/data/c.wav", pd.Timedelta(0), pd.Timedelta(seconds=1))],
            names=["file", "start", "end"],
        )
        df_source = pd.DataFrame({"y": [1]}, index=idx_source)
        df_target = pd.DataFrame({"x": [10]}, index=idx_target)

        result = u.filter_filepath(df_source, df_target)

        assert len(result) == 0

    def test_result_is_reordered_to_match_df_source(self):
        """Regression: callers consume the aligned dataframes *positionally*
        (row i of features paired with row i of labels, e.g.
        MLPModel.get_loader's `df_x.values[i]` next to
        `df_y[...].iloc[i]`). filter_filepath used to just boolean-mask
        df_target, preserving df_target's own row order -- so whenever
        df_target's order didn't already happen to match df_source's (e.g.
        features come out in extraction order, labels come out in
        split/concat or cached-CSV order), every row got silently paired
        with the wrong label. The result must always come back in
        df_source's row order, not df_target's."""
        u = Util("test")
        # df_source (e.g. labels) in one order...
        idx_source = pd.MultiIndex.from_tuples(
            [
                ("/data/b.wav", pd.Timedelta(0), pd.Timedelta(seconds=1)),
                ("/data/a.wav", pd.Timedelta(0), pd.Timedelta(seconds=1)),
                ("/data/c.wav", pd.Timedelta(0), pd.Timedelta(seconds=1)),
            ],
            names=["file", "start", "end"],
        )
        # ...df_target (e.g. extracted features) in a *different* order,
        # with values that identify which file they came from.
        idx_target = pd.MultiIndex.from_tuples(
            [
                ("/data/a.wav", pd.Timedelta(0), pd.Timedelta(seconds=1)),
                ("/data/b.wav", pd.Timedelta(0), pd.Timedelta(seconds=1)),
                ("/data/c.wav", pd.Timedelta(0), pd.Timedelta(seconds=1)),
            ],
            names=["file", "start", "end"],
        )
        df_source = pd.DataFrame({"y": [1, 2, 3]}, index=idx_source)
        # x[i] tags row i with the file it actually belongs to (idx_target
        # is in a/b/c order), independent of df_source's b/a/c order.
        df_target = pd.DataFrame({"x": ["a", "b", "c"]}, index=idx_target)

        result = u.filter_filepath(df_source, df_target)

        # Row i of the result must correspond to row i of df_source: the
        # tag must match df_source's file at that same position.
        result_files = [t[0] for t in result.index]
        source_files = [t[0] for t in df_source.index]
        assert result_files == source_files
        assert list(result["x"]) == ["b", "a", "c"]
