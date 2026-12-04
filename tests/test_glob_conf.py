from concurrent.futures import ThreadPoolExecutor

import nkululeko.glob_conf as glob_conf


@glob_conf.bind_experiment_context
class _ContextBoundExperiment:
    def __init__(self, name):
        self.context = glob_conf.ExperimentContext(config={"name": name})

    def set_module(self, module):
        glob_conf.set_module(module)


class TestGlobConf:
    """Test global configuration management."""

    def setup_method(self):
        """Reset all globals before each test."""
        glob_conf.config = None
        glob_conf.label_encoder = None
        glob_conf.util = None
        glob_conf.module = None
        glob_conf.report = None
        glob_conf.labels = None
        glob_conf.target = None

    def test_initial_state(self):
        """Test that all globals start as None."""
        assert glob_conf.config is None
        assert glob_conf.label_encoder is None
        assert glob_conf.util is None
        assert glob_conf.module is None
        assert glob_conf.report is None
        assert glob_conf.labels is None
        assert glob_conf.target is None

    def test_init_config(self):
        """Test init_config sets config global."""
        mock_config = {"EXP": {"name": "test"}}
        glob_conf.init_config(mock_config)
        assert glob_conf.config == mock_config
        assert glob_conf.config["EXP"]["name"] == "test"

    def test_init_config_overwrite(self):
        """Test init_config overwrites existing config."""
        glob_conf.init_config({"first": True})
        glob_conf.init_config({"second": True})
        assert "second" in glob_conf.config
        assert "first" not in glob_conf.config

    def test_set_label_encoder(self):
        """Test set_label_encoder sets label_encoder global."""
        mock_encoder = type("MockEncoder", (), {"transform": lambda self, x: x})()
        glob_conf.set_label_encoder(mock_encoder)
        assert glob_conf.label_encoder is mock_encoder

    def test_set_util(self):
        """Test set_util sets util global."""
        mock_util = type("MockUtil", (), {"debug": lambda self, msg: None})()
        glob_conf.set_util(mock_util)
        assert glob_conf.util is mock_util

    def test_set_module(self):
        """Test set_module sets module global."""
        glob_conf.set_module("nkululeko")
        assert glob_conf.module == "nkululeko"

    def test_set_module_different_values(self):
        """Test set_module with various module names."""
        for module_name in ["demo", "predict", "ensemble", "flags"]:
            glob_conf.set_module(module_name)
            assert glob_conf.module == module_name

    def test_set_report(self):
        """Test set_report sets report global."""
        mock_report = {"result": 0.85}
        glob_conf.set_report(mock_report)
        assert glob_conf.report == mock_report

    def test_set_labels(self):
        """Test set_labels sets labels global."""
        labels = ["happy", "sad", "angry"]
        glob_conf.set_labels(labels)
        assert glob_conf.labels == labels
        assert len(glob_conf.labels) == 3

    def test_set_labels_empty(self):
        """Test set_labels with empty list."""
        glob_conf.set_labels([])
        assert glob_conf.labels == []

    def test_set_target(self):
        """Test set_target sets target global."""
        glob_conf.set_target("emotion")
        assert glob_conf.target == "emotion"

    def test_set_target_different_values(self):
        """Test set_target with various target names."""
        for target in ["emotion", "valence", "arousal", "dominance"]:
            glob_conf.set_target(target)
            assert glob_conf.target == target

    def test_all_setters_together(self):
        """Test all setters work together without interference."""
        glob_conf.init_config({"EXP": {"name": "test"}})
        glob_conf.set_label_encoder("encoder")
        glob_conf.set_util("util")
        glob_conf.set_module("test_module")
        glob_conf.set_report("report")
        glob_conf.set_labels(["a", "b"])
        glob_conf.set_target("emotion")

        assert glob_conf.config == {"EXP": {"name": "test"}}
        assert glob_conf.label_encoder == "encoder"
        assert glob_conf.util == "util"
        assert glob_conf.module == "test_module"
        assert glob_conf.report == "report"
        assert glob_conf.labels == ["a", "b"]
        assert glob_conf.target == "emotion"

    def test_set_none_values(self):
        """Test that setters accept None."""
        glob_conf.init_config(None)
        glob_conf.set_label_encoder(None)
        glob_conf.set_util(None)
        glob_conf.set_module(None)
        glob_conf.set_report(None)
        glob_conf.set_labels(None)
        glob_conf.set_target(None)

        assert glob_conf.config is None
        assert glob_conf.label_encoder is None
        assert glob_conf.util is None
        assert glob_conf.module is None
        assert glob_conf.report is None
        assert glob_conf.labels is None
        assert glob_conf.target is None

    def test_contexts_are_isolated_across_threads(self):
        """Each experiment context keeps its state during concurrent work."""
        first = glob_conf.ExperimentContext(config={"name": "first"})
        second = glob_conf.ExperimentContext(config={"name": "second"})

        def read_context(context, module):
            with glob_conf.use_context(context):
                glob_conf.set_module(module)
                return glob_conf.config["name"], glob_conf.module

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(
                    lambda args: read_context(*args),
                    ((first, "first-module"), (second, "second-module")),
                )
            )

        assert results == [("first", "first-module"), ("second", "second-module")]
        assert first.module == "first-module"
        assert second.module == "second-module"

    def test_bound_methods_activate_their_experiment_context(self):
        """Context binding prevents sequential experiments leaking state."""
        first = _ContextBoundExperiment("first")
        second = _ContextBoundExperiment("second")

        first.set_module("first-module")
        second.set_module("second-module")

        assert first.context.module == "first-module"
        assert second.context.module == "second-module"

    def test_set_context_selects_an_experiment_context(self):
        """The compatibility facade supports existing orchestration code."""
        context = glob_conf.ExperimentContext(config={"name": "selected"})
        previous_context = glob_conf.get_context()

        try:
            glob_conf.set_context(context)

            assert glob_conf.config == {"name": "selected"}
        finally:
            glob_conf.set_context(previous_context)

    def test_wildcard_import_includes_legacy_state_attributes(self):
        """The migration facade preserves the legacy wildcard import surface."""
        namespace = {}

        exec("from nkululeko.glob_conf import *", namespace)

        assert "config" in namespace
        assert "labels" in namespace

    def test_delattr_on_state_field_resets_to_default(self):
        """A state field is never actually stored in the module's own
        __dict__ (it's proxied to the active ExperimentContext), so
        pytest >= 9.2's monkeypatch.setattr() undo -- which inspects
        __dict__ directly rather than trusting __getattribute__ (pytest
        #10644) -- always concludes the field didn't exist before and
        calls delattr() on teardown. That must not raise."""
        glob_conf.set_target("emotion")
        assert glob_conf.target == "emotion"

        del glob_conf.target

        assert glob_conf.target is None

    def test_delattr_matches_monkeypatch_undo_exactly(self):
        """Reproduces pytest>=9.2's own undo() sequence directly, instead
        of relying on the monkeypatch fixture (whose own teardown would
        mask the bug this guards against)."""
        glob_conf.config = {"DATA": {}}

        setattr(glob_conf, "config", {"DATA": {"target": "none"}})
        delattr(glob_conf, "config")  # must not raise AttributeError

        assert glob_conf.config is None

    def test_delattr_on_non_state_attribute_still_raises(self):
        """Only the proxied state fields get the reset-to-default
        treatment; deleting an attribute that was never set at all
        behaves like a normal module."""
        import pytest

        with pytest.raises(AttributeError):
            del glob_conf.not_a_real_attribute
