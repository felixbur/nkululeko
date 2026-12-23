"""Tests for nkululeko/utils/targets.py - several targets (GH #86)."""

import configparser

import pytest

from nkululeko.experiment_context import ExperimentContext
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.targets import (
    check_multi_target_config,
    configured_targets,
    get_multi_targets,
    get_other_labels,
    get_target_weights,
    normalize_targets,
    parse_targets,
)
from nkululeko.utils.util import Util


def _config(**sections):
    config = configparser.ConfigParser()
    config["EXP"] = {"root": "/tmp/", "name": "test"}
    config["DATA"] = {"databases": "['db']"}
    config["FEATS"] = {"type": "['os']"}
    config["MODEL"] = {"type": "svm"}
    for section, values in sections.items():
        if section not in config:
            config[section] = {}
        config[section].update(values)
    return config


def _util(**sections):
    config = _config(**sections)
    context = ExperimentContext(config=config, targets=normalize_targets(config))
    return Util("test", context=context)


class TestParseTargets:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("emotion", ["emotion"]),
            ("['emotion']", ["emotion"]),
            ("['emotion', 'age', 'gender']", ["emotion", "age", "gender"]),
            ("('emotion', 'age')", ["emotion", "age"]),
            (" [' emotion ', 'age'] ", ["emotion", "age"]),
            ("none", ["none"]),
        ],
    )
    def test_valid(self, raw, expected):
        assert parse_targets(raw) == expected

    @pytest.mark.parametrize(
        "raw", ["[]", "['emotion', 1]", "['emotion', '']", "[emotion, age]", "['a'"]
    )
    def test_invalid(self, raw):
        with pytest.raises(ValueError):
            parse_targets(raw)

    def test_duplicates(self):
        with pytest.raises(ValueError, match="duplicates"):
            parse_targets("['emotion', 'emotion']")


class TestNormalizeTargets:
    def test_single_target_is_unchanged(self):
        config = _config(DATA={"target": "emotion"})
        assert normalize_targets(config) == ["emotion"]
        assert config["DATA"]["target"] == "emotion"
        assert "targets" not in config["DATA"]

    def test_list_with_one_target_equals_plain_name(self):
        config = _config(DATA={"target": "['emotion']"})
        assert normalize_targets(config) == ["emotion"]
        assert config == _config(DATA={"target": "emotion"})

    @pytest.mark.parametrize("key", ["target", "targets"])
    def test_several_targets(self, key):
        config = _config(DATA={key: "['emotion', 'age']"})
        assert normalize_targets(config) == ["emotion", "age"]
        assert config["DATA"]["target"] == "emotion"
        assert configured_targets(config) == ["emotion", "age"]

    def test_is_idempotent(self):
        config = _config(DATA={"target": "['emotion', 'age']"})
        normalize_targets(config)
        assert normalize_targets(config) == ["emotion", "age"]

    def test_no_target(self):
        config = _config()
        assert normalize_targets(config) == []
        assert "target" not in config["DATA"]

    def test_no_data_section(self):
        assert normalize_targets(configparser.ConfigParser()) == []

    def test_contradiction(self):
        config = _config(DATA={"target": "gender", "targets": "['emotion', 'age']"})
        with pytest.raises(ValueError, match="contradict"):
            normalize_targets(config)


class TestLabelsPerTarget:
    TARGETS = {"target": "['emotion', 'speaker']"}

    def _labels(self, labels, target=None):
        config = _config(DATA={**self.TARGETS, "labels": labels})
        if target:
            config["DATA"]["target"] = target
        normalize_targets(config)
        normalize_targets(config)  # changes nothing
        return config

    def test_dict(self):
        config = self._labels("{'emotion': ['sad', 'happy'], 'speaker': ['s1', 's2']}")
        assert config["DATA"]["labels"] == "['sad', 'happy']"
        assert get_other_labels(config, "speaker") == ["s1", "s2"]

    def test_dict_without_the_first_target(self):
        config = self._labels("{'speaker': ['s1', 's2']}")
        assert "labels" not in config["DATA"]
        assert get_other_labels(config, "speaker") == ["s1", "s2"]

    def test_list_is_unchanged(self):
        config = self._labels("['sad', 'happy']")
        assert config["DATA"]["labels"] == "['sad', 'happy']"
        assert get_other_labels(config, "speaker") is None

    def test_dict_for_a_single_target(self):
        config = self._labels("{'emotion': ['sad', 'happy']}", target="emotion")
        assert config["DATA"]["labels"] == "['sad', 'happy']"

    @pytest.mark.parametrize(
        "labels", ["{'speakr': ['s1']}", "{'speaker': 's1'}", "{'speaker': []}", "{'a'"]
    )
    def test_invalid(self, labels):
        with pytest.raises(ValueError, match="DATA.labels"):
            self._labels(labels)

    def test_not_for_regression(self):
        data = {**self.TARGETS, "labels": "{'speaker': ['s1', 's2']}"}
        with pytest.raises(NkululukoError, match="DATA.labels per target"):
            check_multi_target_config(_util(DATA=data, EXP={"type": "regression"}))


class TestGetMultiTargets:
    def test_only_for_several(self):
        assert get_multi_targets(ExperimentContext()) == []
        assert get_multi_targets(ExperimentContext(targets=["a"])) == []
        assert get_multi_targets(ExperimentContext(targets=["a", "b"])) == ["a", "b"]


class TestCheckConfig:
    TARGETS = {"target": "['emotion', 'age']"}

    @pytest.mark.parametrize("model", ["svm", "xgb", "mlp", "mlp_reg", "tree_reg"])
    def test_supported_model(self, model):
        check_multi_target_config(_util(DATA=self.TARGETS, MODEL={"type": model}))

    @pytest.mark.parametrize("model", ["cnn", "adm", "aasist", "finetune", "lstm"])
    def test_unsupported_model(self, model):
        util = _util(DATA=self.TARGETS, MODEL={"type": model})
        with pytest.raises(NkululukoError, match=f"{model} does not support several"):
            check_multi_target_config(util)

    @pytest.mark.parametrize(
        "section, key, value",
        [
            ("DATA", "tests", "['other']"),
            ("DATA", "type", "continuous"),
            ("DATA", "target_divide_by", "100"),
            ("DATA", "db.scale", "True"),
            ("DATA", "db.reverse", "True"),
            ("EXP", "save_test", "out.csv"),
            ("MODEL", "logo", "5"),
            ("MODEL", "k_fold_cross", "5"),
            ("PLOT", "combine_per_speaker", "mean"),
        ],
    )
    def test_unsupported_option(self, section, key, value):
        sections = {"DATA": dict(self.TARGETS)}
        sections.setdefault(section, {})[key] = value
        with pytest.raises(NkululukoError, match="not supported with several targets"):
            check_multi_target_config(_util(**sections))

    def test_option_that_is_off_is_fine(self):
        check_multi_target_config(
            _util(DATA={**self.TARGETS, "db.scale": "False"}, MODEL={"logo": "False"})
        )

    def test_feature_balancing_depends_on_model(self):
        feats = {"balancing": "ros"}
        check_multi_target_config(_util(DATA=self.TARGETS, FEATS=feats))
        with pytest.raises(NkululukoError, match="FEATS.balancing"):
            check_multi_target_config(
                _util(DATA=self.TARGETS, FEATS=feats, MODEL={"type": "mlp"})
            )


class TestTargetWeights:
    def test_default(self):
        assert get_target_weights(_util(), ["a", "b"]) == [1.0, 1.0]

    def test_configured(self):
        util = _util(MODEL={"target_weights": "[1, 0.5]"})
        assert get_target_weights(util, ["a", "b"]) == [1.0, 0.5]

    @pytest.mark.parametrize(
        "raw", ["[1]", "[1, -1]", "[0, 0]", "0.5", "[1, 'x']", "[1, 1e999]", "[1,"]
    )
    def test_invalid(self, raw):
        with pytest.raises(NkululukoError, match="target_weights"):
            get_target_weights(_util(MODEL={"target_weights": raw}), ["a", "b"])


class TestNames:
    """Runs with other targets must not share result or checkpoint files."""

    def test_single_target_name_is_unchanged(self):
        assert _util(DATA={"target": "emotion"}).get_exp_name() == "db_emotion_svm_os"
        assert _util(DATA={"target": "['emotion']"}).get_exp_name() == (
            "db_emotion_svm_os"
        )

    def test_several_targets(self):
        util = _util(DATA={"target": "['emotion', 'age']"})
        assert util.get_target_name() == "emotion+age"
        assert util.get_exp_name() == "db_emotion+age_svm_os"

    @pytest.mark.parametrize("res_name", [None, "my_run"])
    def test_each_target_has_its_own_name(self, res_name):
        exp = {"res_name": res_name} if res_name else {}
        util = _util(DATA={"target": "['emotion', 'age']"}, EXP=exp)
        names = {util.get_exp_name(), _util(DATA={"target": "age"}).get_exp_name()}
        for target in ("emotion", "age"):
            context = util.context.for_target(target)
            names.add(Util("test", context=context).get_exp_name())
        assert len(names) == 4

    def test_weights_are_part_of_the_name(self):
        data = {"target": "['emotion', 'age']"}
        model = {"type": "mlp", "target_weights": "[1, 0.5]"}
        assert _util(DATA=data, MODEL=model).get_exp_name().endswith("_tw-1-0p5")
        model["target_weights"] = "[1, 1]"
        assert "_tw" not in _util(DATA=data, MODEL=model).get_exp_name()
        assert "_tw" not in _util(DATA={"target": "age"}, MODEL=model).get_exp_name()
