"""Tests for nkululeko/resample.py main() CLI entry point.

Regression for https://github.com/felixbur/nkululeko/issues/409: --config
should default to exp.ini in the current directory instead of requiring the
user to always pass --file, --folder, or an explicit --config.
"""

import sys
from unittest.mock import MagicMock, patch

import audiofile
import numpy as np
import pandas as pd
import pytest

import nkululeko.resample as resample_mod
from nkululeko.resample import main


class TestResampleConfigDefault:
    def test_config_defaults_to_exp_ini(self):
        """With no --config given, the tool must look for exp.ini in the
        current directory rather than erroring out immediately."""
        with patch.object(sys, "argv", ["resample"]):
            with patch(
                "nkululeko.resample.os.path.isfile", return_value=False
            ) as mock_isfile:
                with pytest.raises(SystemExit):
                    main()

        mock_isfile.assert_called_once_with("exp.ini")

    def test_no_longer_requires_file_folder_or_config_upfront(self, capsys):
        """The old eager "must provide one of --file/--folder/--config"
        check is gone -- omitting all three now falls through to the
        exp.ini default instead of erroring immediately."""
        with patch.object(sys, "argv", ["resample"]):
            with patch("nkululeko.resample.os.path.isfile", return_value=False):
                with pytest.raises(SystemExit):
                    main()

        captured = capsys.readouterr()
        assert "Either --file, --folder, or --config" not in captured.out
        assert "no such file: exp.ini" in captured.out

    def test_explicit_config_still_takes_precedence(self):
        """An explicitly passed --config is used as-is, not overridden by
        the exp.ini default."""
        with patch.object(sys, "argv", ["resample", "--config", "myconf.ini"]):
            with patch(
                "nkululeko.resample.os.path.isfile", return_value=False
            ) as mock_isfile:
                with pytest.raises(SystemExit):
                    main()

        mock_isfile.assert_called_once_with("myconf.ini")


def _df(n):
    return pd.DataFrame({"val": list(range(n))})


class _FakeExperimentFactory:
    """Builds a fake Experiment exposing just what main()'s INI path uses."""

    def __init__(self, df_train, df_test, df_dev=None):
        self._df_train = df_train
        self._df_test = df_test
        self._df_dev = df_dev

    def __call__(self, config):
        e = MagicMock()
        e.name = "x"
        e.df_train = self._df_train
        e.df_test = self._df_test
        e.df_dev = self._df_dev
        return e


class _FakeResampler:
    """Captures the df/replace args main() would otherwise resample for real."""

    captured = {}

    def __init__(self, df, replace=False, **kwargs):
        type(self).captured = {"df": df, "replace": replace}

    def resample(self):
        pass


class TestResampleSampleSelectionDev:
    """Regression for https://github.com/felixbur/nkululeko/issues/493:
    resample.py used to ignore a separate dev split entirely."""

    def _run(self, monkeypatch, tmp_path, sample_selection, df_train, df_test, df_dev):
        cfg_path = tmp_path / "exp.ini"
        cfg_path.write_text("[EXP]\nname = x\nroot = ./\n")

        cfg = {"EXP": {}}
        if sample_selection is not None:
            cfg["EXP"]["sample_selection"] = sample_selection

        monkeypatch.setattr(
            resample_mod,
            "Experiment",
            _FakeExperimentFactory(df_train, df_test, df_dev),
        )

        def fake_util_factory(*args, **kwargs):
            u = MagicMock()
            u.config_val.side_effect = lambda section, key, default: (
                cfg[section][key] if section in cfg and key in cfg[section] else default
            )
            u.error.side_effect = SystemExit
            return u

        monkeypatch.setattr(resample_mod, "Util", fake_util_factory)
        monkeypatch.setattr(resample_mod, "Resampler", _FakeResampler)

        with patch.object(sys, "argv", ["resample", "--config", str(cfg_path)]):
            main()

        return _FakeResampler.captured

    def test_all_includes_dev_when_present(self, monkeypatch, tmp_path):
        captured = self._run(
            monkeypatch,
            tmp_path,
            sample_selection=None,
            df_train=_df(2),
            df_test=_df(3),
            df_dev=_df(4),
        )
        assert captured["df"].shape[0] == 9

    def test_all_without_dev_split(self, monkeypatch, tmp_path):
        """No EXP.traindevtest -> df_dev stays None; 'all' must still work."""
        captured = self._run(
            monkeypatch,
            tmp_path,
            sample_selection=None,
            df_train=_df(2),
            df_test=_df(3),
            df_dev=None,
        )
        assert captured["df"].shape[0] == 5

    def test_all_with_empty_dev_split(self, monkeypatch, tmp_path):
        """split3 enabled but the dev df happens to be empty: don't crash
        or inflate the row count."""
        captured = self._run(
            monkeypatch,
            tmp_path,
            sample_selection=None,
            df_train=_df(2),
            df_test=_df(3),
            df_dev=pd.DataFrame(),
        )
        assert captured["df"].shape[0] == 5

    def test_explicit_dev_selection(self, monkeypatch, tmp_path):
        captured = self._run(
            monkeypatch,
            tmp_path,
            sample_selection="dev",
            df_train=_df(2),
            df_test=_df(3),
            df_dev=_df(4),
        )
        assert captured["df"].shape[0] == 4

    def test_explicit_dev_selection_without_dev_split_errors(
        self, monkeypatch, tmp_path
    ):
        with pytest.raises(SystemExit):
            self._run(
                monkeypatch,
                tmp_path,
                sample_selection="dev",
                df_train=_df(2),
                df_test=_df(3),
                df_dev=None,
            )

    def test_explicit_dev_selection_with_empty_dev_errors(self, monkeypatch, tmp_path):
        with pytest.raises(SystemExit):
            self._run(
                monkeypatch,
                tmp_path,
                sample_selection="dev",
                df_train=_df(2),
                df_test=_df(3),
                df_dev=pd.DataFrame(),
            )

    def test_unknown_sample_selection_still_errors(self, monkeypatch, tmp_path):
        with pytest.raises(SystemExit):
            self._run(
                monkeypatch,
                tmp_path,
                sample_selection="bogus",
                df_train=_df(2),
                df_test=_df(3),
                df_dev=None,
            )


class TestResampleWithoutTarget:
    """Regression for https://github.com/felixbur/nkululeko/issues/72: a list
    of files is enough, no target, split or [EXP] section is needed."""

    @pytest.mark.parametrize(
        "exp_section",
        ["", "[EXP]\nroot = ./\nname = x\n", "[EXP]\nsample_selection = train\n"],
    )
    def test_resamples_all_files(self, exp_section, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        files = ["b.wav", "a.wav"]
        for file in files:
            audiofile.write(file, np.zeros(4410, "float32"), 44100)
        pd.DataFrame({"file": files}).to_csv("x.csv", index=False)
        if "sample_selection" in exp_section:
            exp_section += "root = ./\nname = x\n"
        (tmp_path / "exp.ini").write_text(
            f"{exp_section}[DATA]\ndatabases = ['train']\ntrain = ./x.csv\n"
            "train.type = csv\ntrain.absolute_path = False\n"
            "train.split_strategy = train\n"
        )
        with patch.object(sys, "argv", ["resample"]):
            main()
        for file in files:
            new_file = file.replace(".wav", "_16kHz.wav")
            assert audiofile.sampling_rate(new_file) == 16000
        assert len(pd.read_csv("resampled.csv")) == 2


def test_target_file_has_the_labels(monkeypatch, tmp_path):
    """RESAMPLE.target was ignored, and the labels were written as numbers."""
    monkeypatch.chdir(tmp_path)
    rows = ["file,emotion"]
    for name, emotion in (("a", "happy"), ("b", "angry")):
        audiofile.write(f"{name}.wav", np.zeros(4410, "float32"), 44100)
        rows.append(f"{name}.wav,{emotion}")
    (tmp_path / "x.csv").write_text("\n".join(rows))
    (tmp_path / "exp.ini").write_text(
        "[EXP]\nroot = ./res/\nname = x\n[DATA]\ndatabases = ['x']\nx = ./x.csv\n"
        "x.type = csv\nx.absolute_path = False\nx.split_strategy = train\n"
        "target = emotion\nlabels = ['angry', 'happy']\n"
        "[RESAMPLE]\ntarget = my_list.csv\n"
    )
    with patch.object(sys, "argv", ["resample"]):
        main()
    df = pd.read_csv("my_list.csv")
    assert list(df["emotion"]) == ["happy", "angry"]
    assert "class_label" not in df.columns
    assert not (tmp_path / "resampled.csv").exists()
