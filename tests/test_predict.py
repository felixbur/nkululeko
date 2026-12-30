"""Tests for the unified nkululeko.predict module.

Covers:

- pure helpers (`_first_extractor`, `_flatten_features`, `_build_segmented_df`)
- the AUTOPREDICT_TARGETS table
- the argparse CLI (`_build_parser`)
- config loading (`_load_config`)
- input-mode handlers (`_run_files`, `_run_list`, `_run_folder`) with the
  prediction backend mocked
- dispatch logic (`_predict_df`) between model / autopredict / feature paths
- the backwards-compatible `do_test` entry point
- `main()` smoke behaviour (`--help`, missing input)
"""

import argparse
import configparser
import os
import sys
from unittest.mock import MagicMock, patch

import audformat
import audiofile
import numpy as np
import pandas as pd
import pytest
import soundfile as sf


def _write_silent_wav(path, samples=1600, sr=16000):
    """Write a tiny valid WAV file used by tests that need a real audio file
    on disk (e.g. anything that exercises `_resolve_nat_ends`)."""
    sf.write(str(path), np.zeros(samples, dtype="float32"), sr)


def _setup_predict_with_model_env(monkeypatch, tmp_path, wavs, predict_return=None):
    """Common scaffolding for `_predict_with_model` resume tests: a fake
    Experiment/model/feature-extractor and a config good enough to reach the
    per-row loop. Returns (seg_df, util, fake_model)."""
    import configparser

    import nkululeko.glob_conf as glob_conf
    import nkululeko.experiment as expmod
    from nkululeko import predict as predict_mod

    cfg = configparser.ConfigParser()
    cfg["EXP"] = {"root": str(tmp_path), "name": "x"}
    cfg["DATA"] = {"databases": "['adhoc']", "target": "emotion"}
    cfg["FEATS"] = {"type": "['praat']"}
    cfg["MODEL"] = {}
    monkeypatch.setattr(glob_conf, "config", cfg)

    fake_model = MagicMock()
    fake_model.predict_sample.return_value = (
        predict_return if predict_return is not None else {0: 0.7, 1: 0.3}
    )
    fake_expr = MagicMock()
    fake_expr.runmgr.get_best_model.return_value = fake_model
    fake_expr.label_encoder = None
    monkeypatch.setattr(expmod, "Experiment", lambda *a, **kw: fake_expr)

    fresh_extractor = MagicMock()
    fresh_extractor.extract_sample.return_value = np.array([1.0, 2.0])
    monkeypatch.setattr(
        predict_mod, "_get_feature_extractor", MagicMock(return_value=fresh_extractor)
    )

    seg_df = predict_mod._build_segmented_df([str(w) for w in wavs])

    util = MagicMock()
    util.get_save_name.return_value = str(tmp_path / "whatever")
    util.exp_is_classification.return_value = True
    util.config_val.side_effect = lambda section, key, default: (
        cfg[section][key] if section in cfg and key in cfg[section] else default
    )
    return seg_df, util, fake_model


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestFirstExtractor:
    """`_first_extractor` normalizes the various FEATS.type encodings."""

    def test_list_value(self):
        from nkululeko.predict import _first_extractor

        assert _first_extractor(["wav2vec2", "opensmile"]) == "wav2vec2"

    def test_empty_list_value(self):
        from nkululeko.predict import _first_extractor

        assert _first_extractor([]) is None

    def test_python_literal_list_string(self):
        from nkululeko.predict import _first_extractor

        assert _first_extractor("['wav2vec2', 'opensmile']") == "wav2vec2"

    def test_plain_string(self):
        from nkululeko.predict import _first_extractor

        assert _first_extractor("audmodel") == "audmodel"

    def test_comma_separated(self):
        from nkululeko.predict import _first_extractor

        assert _first_extractor("wav2vec2,opensmile") == "wav2vec2"

    def test_quoted_single_string(self):
        from nkululeko.predict import _first_extractor

        # ast.literal_eval interprets a single quoted string literal.
        assert _first_extractor("'audmodel'") == "audmodel"


class TestFlattenFeatures:
    """`_flatten_features` produces a 1-D ndarray for every supported input."""

    def test_scalar(self):
        from nkululeko.predict import _flatten_features

        np.testing.assert_array_equal(_flatten_features(3.14), np.array([3.14]))

    def test_int_scalar(self):
        from nkululeko.predict import _flatten_features

        np.testing.assert_array_equal(_flatten_features(2), np.array([2]))

    def test_tuple(self):
        from nkululeko.predict import _flatten_features

        np.testing.assert_array_equal(
            _flatten_features((1.0, 2.0, 3.0)), np.array([1.0, 2.0, 3.0])
        )

    def test_1d_array(self):
        from nkululeko.predict import _flatten_features

        arr = np.array([1, 2, 3])
        np.testing.assert_array_equal(_flatten_features(arr), arr)

    def test_2d_array_flattens(self):
        from nkululeko.predict import _flatten_features

        out = _flatten_features(np.array([[1, 2], [3, 4]]))
        assert out.shape == (4,)
        np.testing.assert_array_equal(out, np.array([1, 2, 3, 4]))

    def test_series(self):
        from nkululeko.predict import _flatten_features

        out = _flatten_features(pd.Series([1, 2, 3]))
        np.testing.assert_array_equal(out, np.array([1, 2, 3]))

    def test_dataframe(self):
        from nkululeko.predict import _flatten_features

        out = _flatten_features(pd.DataFrame({"a": [1], "b": [2]}))
        assert out.shape == (2,)

    def test_list(self):
        from nkululeko.predict import _flatten_features

        np.testing.assert_array_equal(
            _flatten_features([1.0, 2.0]), np.array([1.0, 2.0])
        )


class TestBuildSegmentedDf:
    """`_build_segmented_df` produces a 0-column audformat-segmented frame."""

    def test_segmented_index(self, tmp_path):
        from nkululeko.predict import _build_segmented_df

        a = tmp_path / "a.wav"
        b = tmp_path / "b.wav"
        _write_silent_wav(a)
        _write_silent_wav(b)

        df = _build_segmented_df([str(a), str(b)])
        assert df.shape == (2, 0)
        assert audformat.is_segmented_index(df.index)
        files = df.index.get_level_values("file").tolist()
        assert files == [str(a), str(b)]

    def test_relative_paths_made_absolute(self, tmp_path, monkeypatch):
        from nkululeko.predict import _build_segmented_df

        monkeypatch.chdir(tmp_path)
        _write_silent_wav("a.wav")
        df = _build_segmented_df(["a.wav"])
        path = df.index.get_level_values("file")[0]
        assert os.path.isabs(path)

    def test_nat_ends_resolved_to_real_duration(self, tmp_path):
        """Regression: feature extractors emit indices with real end times.
        `_build_segmented_df` must do the same so `Featureset.filter()` can
        match by index equality (otherwise predictions become NaN)."""
        from nkululeko.predict import _build_segmented_df

        wav = tmp_path / "x.wav"
        _write_silent_wav(wav, samples=16000, sr=16000)  # exactly 1 s

        df = _build_segmented_df([str(wav)])
        end = df.index.get_level_values("end")[0]
        assert not pd.isna(end)
        assert end == pd.Timedelta(seconds=1)


class TestAutopredictTargets:
    """Sanity check for the autopredict-target table."""

    def test_standard_targets_present(self):
        from nkululeko.predict import AUTOPREDICT_TARGETS

        for t in (
            "age",
            "gender",
            "emotion",
            "mos",
            "snr",
            "speaker",
            "arousal",
            "valence",
            "dominance",
            "pesq",
            "sdr",
            "stoi",
            "text",
            "translation",
            "textclassification",
            "audmodel_pred",
        ):
            assert t in AUTOPREDICT_TARGETS

    def test_audmodel_target_name_does_not_collide_with_the_extractor_name(self):
        """Review on #468: "audmodel" is already a recognized generic
        feature-extractor name (predict.py's model_lower dispatch,
        documented in predict.md), extracting raw features. Reusing it
        for the autopredict target too would make AUTOPREDICT_TARGETS
        (checked before the feature-extractor fallback) silently swallow
        that pre-existing, documented `--model audmodel` usage."""
        from nkululeko.predict import AUTOPREDICT_TARGETS

        assert "audmodel" not in AUTOPREDICT_TARGETS

    def test_audmodel_pred_target_dispatches_to_audmodel_predictor(self):
        """GH #459/#468: [PREDICT] targets=['audmodel_pred'] (Experiment.autopredict())
        is unreachable from any entry point -- nkululeko.nkululeko never calls
        it, and this standalone CLI has its own separate dispatch.
        "audmodel_pred" must be reachable here (python -m nkululeko.predict
        --model audmodel_pred), the only mechanism that actually runs for
        any autopredict target."""
        from nkululeko.predict import _dispatch_autopredict

        df = pd.DataFrame({"dummy": [1, 2]})
        with patch("nkululeko.autopredict.ap_audmodel.AudmodelPredictor") as mock_cls:
            mock_instance = mock_cls.return_value
            mock_instance.predict.return_value = "RESULT"

            result = _dispatch_autopredict("audmodel_pred", df)

        mock_cls.assert_called_once_with(df)
        mock_instance.predict.assert_called_once_with("all")
        assert result == "RESULT"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestBuildParser:
    def test_defaults(self):
        from nkululeko.predict import DEFAULT_OUTFILE, _build_parser

        args = _build_parser().parse_args([])
        assert args.file is None
        assert args.folder is None
        assert args.list_path is None
        assert args.mic is False
        assert args.outfile == DEFAULT_OUTFILE
        assert args.ptype == "feats"
        assert args.config is None
        assert args.config_positional is None
        assert args.model is None
        # Playback is enabled by default in --mic mode.
        assert args.no_playback is False

    def test_no_playback_flag(self):
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args(["--no_playback"])
        assert args.no_playback is True

    def test_restart_flag_defaults_false(self):
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args([])
        assert args.restart is False

    def test_restart_flag_settable(self):
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args(["--restart"])
        assert args.restart is True

    def test_language_flag_defaults_to_none(self):
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args([])
        assert args.language is None

    def test_language_flag_accepts_iso_code(self):
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args(["--language", "de"])
        assert args.language == "de"

    def test_file_accepts_multiple_values(self):
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args(["--file", "a.wav", "b.wav"])
        assert args.file == ["a.wav", "b.wav"]

    def test_list_path_attribute_name(self):
        """--list maps to the `list_path` attribute (since `list` is reserved)."""
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args(["--list", "in.csv"])
        assert args.list_path == "in.csv"

    def test_config_accepted_positionally(self):
        """GH #458: config file accepted positionally, like other modules
        (e.g. nkululeko.augment), not just via --config."""
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args(["myconfig.ini"])
        assert args.config_positional == "myconfig.ini"

    def test_positional_config_takes_priority_in_main(self, monkeypatch):
        """main() resolves args.config from the positional argument,
        matching nkululeko.augment's convention."""
        import nkululeko.predict as predict_mod

        captured = {}

        def fake_load_config(args):
            captured["config"] = args.config
            raise SystemExit(0)

        monkeypatch.setattr(predict_mod, "_load_config", fake_load_config)
        monkeypatch.setattr("sys.argv", ["nkululeko.predict", "positional.ini"])

        with pytest.raises(SystemExit):
            predict_mod.main()

        assert captured["config"] == "positional.ini"

    def test_mutually_exclusive_sources(self):
        from nkululeko.predict import _build_parser

        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--file", "a.wav", "--mic"])

    def test_type_choice_validated(self):
        from nkululeko.predict import _build_parser

        with pytest.raises(SystemExit):
            _build_parser().parse_args(["--type", "bogus"])

    def test_full_argument_set(self):
        from nkululeko.predict import _build_parser

        args = _build_parser().parse_args(
            [
                "--list",
                "in.csv",
                "--config",
                "exp.ini",
                "--type",
                "model",
                "--outfile",
                "out.csv",
                "--model",
                "emotion",
            ]
        )
        assert args.list_path == "in.csv"
        assert args.config == "exp.ini"
        assert args.ptype == "model"
        assert args.outfile == "out.csv"
        assert args.model == "emotion"


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_default_config_when_no_arg(self):
        import ast

        from nkululeko.predict import _load_config

        args = argparse.Namespace(config=None)
        config = _load_config(args)
        for section in ("EXP", "DATA", "FEATS", "MODEL"):
            assert section in config
        # DATA.databases must remain parseable for downstream consumers.
        ast.literal_eval(config["DATA"]["databases"])
        # no_reuse is the safe default for ad-hoc runs (no cache reuse).
        assert config["FEATS"]["no_reuse"] == "True"

    def test_loads_explicit_config_and_adds_missing_sections(self, tmp_path):
        from nkululeko.predict import _load_config

        src = configparser.ConfigParser()
        src["EXP"] = {"root": "./", "name": "x"}
        src["DATA"] = {"target": "emotion"}
        p = tmp_path / "x.ini"
        with open(p, "w") as fh:
            src.write(fh)

        args = argparse.Namespace(config=str(p))
        loaded = _load_config(args)
        assert loaded["EXP"]["name"] == "x"
        assert "FEATS" in loaded
        assert "MODEL" in loaded
        # databases gets a default when not provided
        assert "databases" in loaded["DATA"]

    def test_nonexistent_config_exits(self):
        from nkululeko.predict import _load_config

        args = argparse.Namespace(config="/does/not/exist.ini")
        with pytest.raises(SystemExit):
            _load_config(args)

    def test_tmp_root_created_and_atexit_cleans_up(self):
        """When --config is omitted, _load_config creates a temp root and
        registers an atexit handler to delete it. We can't easily wait for
        interpreter shutdown, so we exercise the registered cleanup helper
        directly to confirm the directory is removed."""
        import atexit
        import tempfile as _tempfile

        from nkululeko.predict import _cleanup_path, _load_config

        args = argparse.Namespace(config=None)
        config = _load_config(args)
        tmp_root = config["EXP"]["root"]
        try:
            assert os.path.isdir(tmp_root)
            assert tmp_root.startswith(_tempfile.gettempdir())
            # Confirm the atexit handler will clean it up.
            _cleanup_path(tmp_root)
            assert not os.path.exists(tmp_root)
        finally:
            # Unregister so the suite-shutdown atexit doesn't fire on a
            # stale path from this test.
            atexit.unregister(_cleanup_path)

    def test_cleanup_path_missing_dir_is_noop(self):
        """`_cleanup_path` on a missing path must not raise."""
        from nkululeko.predict import _cleanup_path

        _cleanup_path("/no/such/path/that/should/exist")  # should not raise

    def test_cleanup_path_none_is_noop(self):
        from nkululeko.predict import _cleanup_path

        _cleanup_path(None)  # should not raise

    def test_explicit_config_does_not_create_tmp_root(self, tmp_path):
        """`_load_config` with an explicit --config must not create a temp
        root nor register a cleanup."""
        import atexit

        from nkululeko.predict import _load_config

        cfg_path = tmp_path / "x.ini"
        cfg_path.write_text("[EXP]\nname = x\nroot = ./\n")

        args = argparse.Namespace(config=str(cfg_path))
        # If a cleanup were wrongly registered, the assertion below would
        # not catch it directly — but the EXP.root won't point at a temp
        # dir, which is the observable contract.
        config = _load_config(args)
        assert config["EXP"]["root"] == "./"
        # No temp dir should have been created when an explicit config is supplied.   
        assert "nkulu_predict_" not in config["EXP"]["root"] 


class TestApplyLanguageOverride:
    """`_apply_language_override` writes the CLI value into both config keys."""

    def test_sets_both_keys(self):
        from nkululeko.predict import _apply_language_override

        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"name": "x"}
        _apply_language_override(cfg, "de")
        assert cfg["EXP"]["language"] == "de"
        assert cfg["PREDICT"]["target_language"] == "de"

    def test_creates_missing_sections(self):
        from nkululeko.predict import _apply_language_override

        cfg = configparser.ConfigParser()
        _apply_language_override(cfg, "pl")
        assert "EXP" in cfg
        assert "PREDICT" in cfg
        assert cfg["EXP"]["language"] == "pl"
        assert cfg["PREDICT"]["target_language"] == "pl"

    def test_overrides_existing_values(self):
        from nkululeko.predict import _apply_language_override

        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"language": "de"}
        cfg["PREDICT"] = {"target_language": "de"}
        _apply_language_override(cfg, "en")
        assert cfg["EXP"]["language"] == "en"
        assert cfg["PREDICT"]["target_language"] == "en"


class TestMainLanguageOverride:
    """End-to-end: `--language` writes into glob_conf.config before dispatch."""

    def test_main_propagates_language_into_glob_conf(self, tmp_path):
        from nkululeko import predict as predict_mod
        import nkululeko.glob_conf as glob_conf

        # Real wav so _build_segmented_df can read its duration.
        wav = tmp_path / "x.wav"
        _write_silent_wav(wav)

        # Capture glob_conf.config at the moment _predict_df is called.
        captured = {}

        def fake_predict_df(seg_df, args, util, **kwargs):
            captured["language"] = glob_conf.config["EXP"]["language"]
            captured["target_language"] = glob_conf.config["PREDICT"]["target_language"]
            return pd.DataFrame({"text": ["hi"]}, index=seg_df.index)

        argv = [
            "predict.py",
            "--file",
            str(wav),
            "--model",
            "text",
            "--language",
            "de",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(predict_mod, "_predict_df", side_effect=fake_predict_df),
        ):
            predict_mod.main()

        assert captured["language"] == "de"
        assert captured["target_language"] == "de"


# ---------------------------------------------------------------------------
# _run_files
# ---------------------------------------------------------------------------


class TestRunFiles:
    """`_run_files` writes a `<name>_result.txt` per valid input file."""

    def test_per_file_output(self, tmp_path):
        f1 = tmp_path / "one.wav"
        f2 = tmp_path / "two.wav"
        _write_silent_wav(f1)
        _write_silent_wav(f2)

        def fake_predict_df(seg_df, args, util, **kwargs):
            return pd.DataFrame(
                {"emotion_pred": ["happy", "sad"]},
                index=seg_df.index,
            )

        from nkululeko.predict import _run_files

        util = MagicMock()
        with patch("nkululeko.predict._predict_df", side_effect=fake_predict_df):
            _run_files([str(f1), str(f2)], argparse.Namespace(), util)

        r1 = tmp_path / "one_result.txt"
        r2 = tmp_path / "two_result.txt"
        assert r1.is_file()
        assert r2.is_file()
        assert "emotion_pred: happy" in r1.read_text()
        assert "emotion_pred: sad" in r2.read_text()

    def test_multi_column_predictions(self, tmp_path):
        """Every prediction column is written to the per-file output."""
        audio = tmp_path / "x.wav"
        _write_silent_wav(audio)

        def fake_predict_df(seg_df, args, util, **kwargs):
            return pd.DataFrame(
                {"angry": [0.8], "happy": [0.1], "predicted": ["angry"]},
                index=seg_df.index,
            )

        from nkululeko.predict import _run_files

        util = MagicMock()
        with patch("nkululeko.predict._predict_df", side_effect=fake_predict_df):
            _run_files([str(audio)], argparse.Namespace(), util)

        body = (tmp_path / "x_result.txt").read_text()
        assert "angry: 0.8" in body
        assert "happy: 0.1" in body
        assert "predicted: angry" in body

    def test_skips_missing_files(self, tmp_path):
        f1 = tmp_path / "real.wav"
        _write_silent_wav(f1)
        missing = tmp_path / "ghost.wav"

        def fake_predict_df(seg_df, args, util, **kwargs):
            return pd.DataFrame({"col": ["x"]}, index=seg_df.index)

        from nkululeko.predict import _run_files

        util = MagicMock()
        with patch("nkululeko.predict._predict_df", side_effect=fake_predict_df):
            _run_files([str(f1), str(missing)], argparse.Namespace(), util)

        assert util.warn.called
        assert (tmp_path / "real_result.txt").is_file()
        assert not (tmp_path / "ghost_result.txt").is_file()

    def test_no_valid_files_calls_error(self):
        from nkululeko.predict import _run_files

        util = MagicMock()
        util.error.side_effect = SystemExit
        with pytest.raises(SystemExit):
            _run_files(["/nope/missing.wav"], argparse.Namespace(), util)


# ---------------------------------------------------------------------------
# _run_list
# ---------------------------------------------------------------------------


class TestRunList:
    def test_preserves_original_columns(self, tmp_path):
        f1 = tmp_path / "a.wav"
        f2 = tmp_path / "b.wav"
        _write_silent_wav(f1)
        _write_silent_wav(f2)

        csv = tmp_path / "in.csv"
        pd.DataFrame(
            {
                "file": [str(f1), str(f2)],
                "speaker": ["s1", "s2"],
                "note": ["x", "y"],
            }
        ).to_csv(csv, index=False)

        outfile = tmp_path / "out.csv"

        def fake_predict_df(seg_df, args, util, **kwargs):
            return pd.DataFrame(
                {"snr_pred": [1.5, 2.5]},
                index=seg_df.index,
            )

        from nkululeko.predict import _run_list

        args = argparse.Namespace(outfile=str(outfile))
        util = MagicMock()
        with patch("nkululeko.predict._predict_df", side_effect=fake_predict_df):
            _run_list(str(csv), args, util)

        result = pd.read_csv(outfile)
        # Original columns survive, prediction column is appended.
        assert "speaker" in result.columns
        assert "note" in result.columns
        assert "snr_pred" in result.columns
        assert sorted(result["speaker"].tolist()) == ["s1", "s2"]

    def test_passes_out_path_and_restart_to_predict_df(self, tmp_path):
        """_run_list must thread outfile/restart through to _predict_df so
        the model/feats backends can resume from a previous run."""
        f1 = tmp_path / "a.wav"
        _write_silent_wav(f1)
        csv = tmp_path / "in.csv"
        pd.DataFrame({"file": [str(f1)]}).to_csv(csv, index=False)

        outfile = tmp_path / "out.csv"
        captured = {}

        def fake_predict_df(seg_df, args, util, **kwargs):
            captured.update(kwargs)
            return pd.DataFrame({"predicted": [1]}, index=seg_df.index)

        from nkululeko.predict import _run_list

        args = argparse.Namespace(outfile=str(outfile), restart=True)
        util = MagicMock()
        with patch("nkululeko.predict._predict_df", side_effect=fake_predict_df):
            _run_list(str(csv), args, util)

        assert captured["out_path"] == str(outfile)
        assert captured["restart"] is True

    def test_missing_csv_errors(self):
        from nkululeko.predict import _run_list

        util = MagicMock()
        util.error.side_effect = SystemExit
        with pytest.raises(SystemExit):
            _run_list("/no/such.csv", argparse.Namespace(outfile="x.csv"), util)

    def test_single_column_file_list(self, tmp_path):
        """A CSV with only a `file` column is parsed by audformat as an Index
        (not a DataFrame); _run_list must handle that case."""
        f1 = tmp_path / "a.wav"
        f2 = tmp_path / "b.wav"
        _write_silent_wav(f1)
        _write_silent_wav(f2)

        csv = tmp_path / "files_only.csv"
        with open(csv, "w") as fh:
            fh.write("file\n")
            fh.write(f"{f1}\n")
            fh.write(f"{f2}\n")

        outfile = tmp_path / "out.csv"

        def fake_predict_df(seg_df, args, util, **kwargs):
            return pd.DataFrame(
                {"snr_pred": [1.0, 2.0]},
                index=seg_df.index,
            )

        from nkululeko.predict import _run_list

        args = argparse.Namespace(outfile=str(outfile))
        util = MagicMock()
        with patch("nkululeko.predict._predict_df", side_effect=fake_predict_df):
            _run_list(str(csv), args, util)

        result = pd.read_csv(outfile)
        assert "snr_pred" in result.columns
        assert len(result) == 2


# ---------------------------------------------------------------------------
# _run_folder
# ---------------------------------------------------------------------------


class TestRunFolder:
    def test_empty_folder_calls_error(self, tmp_path):
        from nkululeko.predict import _run_folder

        util = MagicMock()
        util.error.side_effect = SystemExit
        with pytest.raises(SystemExit):
            _run_folder(str(tmp_path), argparse.Namespace(outfile="x.csv"), util)

    def test_nonexistent_folder_calls_error(self):
        from nkululeko.predict import _run_folder

        util = MagicMock()
        util.error.side_effect = SystemExit
        with pytest.raises(SystemExit):
            _run_folder("/no/such/folder", argparse.Namespace(outfile="x.csv"), util)

    def test_finds_audio_and_writes_csv(self, tmp_path):
        _write_silent_wav(tmp_path / "a.wav")
        _write_silent_wav(tmp_path / "b.wav")
        (tmp_path / "notes.txt").touch()  # ignored extension

        out = tmp_path / "out.csv"

        def fake_predict_df(seg_df, args, util, **kwargs):
            return pd.DataFrame(
                {"x_pred": list(range(len(seg_df)))},
                index=seg_df.index,
            )

        from nkululeko.predict import _run_folder

        util = MagicMock()
        args = argparse.Namespace(outfile=str(out))
        with patch("nkululeko.predict._predict_df", side_effect=fake_predict_df):
            _run_folder(str(tmp_path), args, util)

        df = pd.read_csv(out)
        # 2 audio files (txt excluded)
        assert len(df) == 2
        assert "x_pred" in df.columns


# ---------------------------------------------------------------------------
# _run_mic
# ---------------------------------------------------------------------------


def _run_mic_with_mocks(args, monkeypatch):
    """Invoke `_run_mic` with one recording iteration and quit.

    Returns the mocked `sounddevice` module so callers can inspect calls.
    """
    sd_mock = MagicMock()
    sd_mock.rec.return_value = np.zeros((1600, 1), dtype="float32")
    sf_mock = MagicMock()
    monkeypatch.setitem(sys.modules, "sounddevice", sd_mock)
    monkeypatch.setitem(sys.modules, "soundfile", sf_mock)

    # First input() returns "" (record once), second returns "q" (quit).
    answers = iter(["", "q"])
    monkeypatch.setattr("builtins.input", lambda *a, **kw: next(answers))

    # Skip touching real files / extractors.
    util = MagicMock()
    from nkululeko import predict as predict_mod

    monkeypatch.setattr(
        predict_mod,
        "_build_segmented_df",
        lambda files: pd.DataFrame(
            index=pd.MultiIndex.from_tuples(
                [(files[0], pd.Timedelta(0), pd.Timedelta(seconds=1))],
                names=["file", "start", "end"],
            )
        ),
    )
    monkeypatch.setattr(
        predict_mod,
        "_predict_df",
        lambda seg_df, args, util: pd.DataFrame({"age_pred": [42]}, index=seg_df.index),
    )
    monkeypatch.setattr(os, "remove", lambda *a, **kw: None)

    predict_mod._run_mic(args, util)
    return sd_mock


class TestRunMic:
    def test_playback_by_default(self, monkeypatch):
        args = argparse.Namespace(no_playback=False)
        sd = _run_mic_with_mocks(args, monkeypatch)
        assert sd.rec.called
        assert sd.play.called  # playback ran

    def test_no_playback_when_flag_set(self, monkeypatch):
        args = argparse.Namespace(no_playback=True)
        sd = _run_mic_with_mocks(args, monkeypatch)
        assert sd.rec.called
        assert not sd.play.called  # playback suppressed

    def test_playback_failure_warns_but_continues(self, monkeypatch):
        """A playback exception must be caught — prediction still runs."""
        sd_mock = MagicMock()
        sd_mock.rec.return_value = np.zeros((1600, 1), dtype="float32")
        sd_mock.play.side_effect = RuntimeError("no audio device")
        sf_mock = MagicMock()
        monkeypatch.setitem(sys.modules, "sounddevice", sd_mock)
        monkeypatch.setitem(sys.modules, "soundfile", sf_mock)

        answers = iter(["", "q"])
        monkeypatch.setattr("builtins.input", lambda *a, **kw: next(answers))

        from nkululeko import predict as predict_mod

        monkeypatch.setattr(
            predict_mod,
            "_build_segmented_df",
            lambda files: pd.DataFrame(
                index=pd.MultiIndex.from_tuples(
                    [(files[0], pd.Timedelta(0), pd.Timedelta(seconds=1))],
                    names=["file", "start", "end"],
                )
            ),
        )
        predict_mock = MagicMock(
            return_value=pd.DataFrame(
                {"age_pred": [42]},
                index=pd.MultiIndex.from_tuples(
                    [("x", pd.Timedelta(0), pd.Timedelta(seconds=1))],
                    names=["file", "start", "end"],
                ),
            )
        )
        monkeypatch.setattr(predict_mod, "_predict_df", predict_mock)
        monkeypatch.setattr(os, "remove", lambda *a, **kw: None)

        util = MagicMock()
        args = argparse.Namespace(no_playback=False)
        predict_mod._run_mic(args, util)

        # Prediction ran despite playback failure; util.warn was invoked.
        assert predict_mock.called
        assert util.warn.called


# ---------------------------------------------------------------------------
# _predict_df dispatch
# ---------------------------------------------------------------------------


class TestPredictDfDispatch:
    def test_model_path(self):
        from nkululeko.predict import _predict_df

        args = argparse.Namespace(ptype="model", model=None)
        util = MagicMock()
        with patch(
            "nkululeko.predict._predict_with_model", return_value="MODEL"
        ) as mock:
            assert _predict_df(pd.DataFrame(), args, util) == "MODEL"
            mock.assert_called_once()

    def test_autopredict_path(self):
        from nkululeko.predict import _predict_df

        args = argparse.Namespace(ptype="feats", model="emotion")
        util = MagicMock()
        with patch(
            "nkululeko.predict._predict_with_autopredict", return_value="AP"
        ) as mock:
            assert _predict_df(pd.DataFrame(), args, util) == "AP"
            mock.assert_called_once()
            # target arg is the lowercased model name
            assert mock.call_args.args[1] == "emotion"

    def test_autopredict_case_insensitive(self):
        from nkululeko.predict import _predict_df

        args = argparse.Namespace(ptype="feats", model="EMOTION")
        util = MagicMock()
        with patch(
            "nkululeko.predict._predict_with_autopredict", return_value="AP"
        ) as mock:
            _predict_df(pd.DataFrame(), args, util)
            assert mock.call_args.args[1] == "emotion"

    def test_feature_extractor_fallback(self):
        from nkululeko.predict import _predict_df

        args = argparse.Namespace(ptype="feats", model="wav2vec2")
        util = MagicMock()
        with patch(
            "nkululeko.predict._predict_with_features", return_value="FEAT"
        ) as mock:
            assert _predict_df(pd.DataFrame(), args, util) == "FEAT"
            mock.assert_called_once()

    def test_overlapping_name_resolves_to_autopredict(self):
        """`mos` and `snr` are both autopredict targets and extractor names —
        the dispatch must prefer the autopredict path."""
        from nkululeko.predict import _predict_df

        util = MagicMock()
        for name in ("mos", "snr"):
            args = argparse.Namespace(ptype="feats", model=name)
            with (
                patch(
                    "nkululeko.predict._predict_with_autopredict", return_value="AP"
                ) as ap,
                patch("nkululeko.predict._predict_with_features") as feat,
            ):
                _predict_df(pd.DataFrame(), args, util)
                ap.assert_called_once()
                feat.assert_not_called()


# ---------------------------------------------------------------------------
# _get_feature_extractor dispatch
# ---------------------------------------------------------------------------


class TestGetFeatureExtractor:
    """Regression: specific aud* extractors must not be swallowed by the
    generic `wav2vec2 in name` / `wav2vec in name` substring checks."""

    def test_audwav2vec2_dispatches_to_audwav2vec2set(self, monkeypatch):
        """Bug: `audwav2vec2` was matched by `"wav2vec2" in name` and routed
        to the generic `Wav2vec2` loader, which then tried to fetch the
        bogus HF model `facebook/audwav2vec2` and crashed."""
        from nkululeko.predict import _get_feature_extractor

        # Track which extractor class was instantiated.
        captured = {}

        class FakeAudwav2vec2Set:
            def __init__(self, name, data, ftype):
                captured["cls"] = "audwav2vec2"

            def _load_model(self):
                pass

        class FakeWav2vec2:
            def __init__(self, *a, **kw):
                captured["cls"] = "wav2vec2"

            def init_model(self):
                pass

        # Replace both modules so we can tell which branch was taken without
        # actually downloading any models.
        from nkululeko.feat_extract import feats_audwav2vec2, feats_wav2vec2

        monkeypatch.setattr(feats_audwav2vec2, "Audwav2vec2Set", FakeAudwav2vec2Set)
        monkeypatch.setattr(feats_wav2vec2, "Wav2vec2", FakeWav2vec2)

        _get_feature_extractor("audwav2vec2", MagicMock())
        assert captured["cls"] == "audwav2vec2"

    def test_auddim_dispatches_to_auddimset(self, monkeypatch):
        from nkululeko.predict import _get_feature_extractor

        captured = {}

        class FakeAuddimSet:
            def __init__(self, *a, **kw):
                captured["cls"] = "auddim"

            def _load_model(self):
                pass

        from nkululeko.feat_extract import feats_auddim

        monkeypatch.setattr(feats_auddim, "AuddimSet", FakeAuddimSet)
        _get_feature_extractor("auddim", MagicMock())
        assert captured["cls"] == "auddim"

    def test_plain_wav2vec2_still_dispatches_to_generic(self, monkeypatch):
        """Ensure the fix didn't accidentally divert plain `wav2vec2` names."""
        from nkululeko.predict import _get_feature_extractor

        captured = {}

        class FakeWav2vec2:
            def __init__(self, *a, **kw):
                captured["cls"] = "wav2vec2"

            def init_model(self):
                pass

        from nkululeko.feat_extract import feats_wav2vec2

        monkeypatch.setattr(feats_wav2vec2, "Wav2vec2", FakeWav2vec2)
        _get_feature_extractor("wav2vec2-large-robust", MagicMock())
        assert captured["cls"] == "wav2vec2"

    def test_unknown_extractor_calls_error(self):
        from nkululeko.predict import _get_feature_extractor

        util = MagicMock()
        util.error.side_effect = SystemExit
        with pytest.raises(SystemExit):
            _get_feature_extractor("totally-unknown-thing", util)


# ---------------------------------------------------------------------------
# _load_resumable_rows / _atomic_to_csv
# ---------------------------------------------------------------------------


class TestLoadResumableRows:
    """Regression: --restart must not just skip resuming -- it must remove
    the stale --outfile too. Otherwise the incremental per-row writer (which
    only ever appends, and only writes a header when the file doesn't yet
    exist) would append freshly recomputed rows after the old ones instead
    of starting clean, and if that --restart run were itself interrupted, a
    later plain resume would see every row as "already done" (old + new both
    present) and skip recomputing the stale ones."""

    def test_restart_removes_existing_outfile(self, tmp_path):
        from nkululeko.predict import _build_segmented_df, _load_resumable_rows

        wav = tmp_path / "a.wav"
        _write_silent_wav(wav)
        seg_df = _build_segmented_df([str(wav)])

        out_path = tmp_path / "out.csv"
        done_df = seg_df.copy()
        done_df["predicted"] = 1.0
        done_df.to_csv(out_path)
        assert out_path.exists()

        util = MagicMock()
        done, remaining = _load_resumable_rows(str(out_path), seg_df, True, util)

        assert done is None
        assert len(remaining) == 1
        assert not out_path.exists()

    def test_restart_with_no_existing_outfile_is_a_noop(self, tmp_path):
        from nkululeko.predict import _build_segmented_df, _load_resumable_rows

        wav = tmp_path / "a.wav"
        _write_silent_wav(wav)
        seg_df = _build_segmented_df([str(wav)])
        out_path = tmp_path / "does_not_exist.csv"

        util = MagicMock()
        done, remaining = _load_resumable_rows(str(out_path), seg_df, True, util)

        assert done is None
        assert len(remaining) == 1

    def test_failed_rows_are_tried_again(self, tmp_path):
        """A file without a prediction must not count as done (GH #538)."""
        from nkululeko.predict import _build_segmented_df, _load_resumable_rows

        wavs = [str(tmp_path / f"{name}.wav") for name in "abc"]
        for wav in wavs:
            _write_silent_wav(wav)
        seg_df = _build_segmented_df(wavs)
        seg_df["speaker"] = ["x", "y", None]
        previous = seg_df.copy()
        previous["anger"] = [0.9, np.nan, 0.2]
        previous["predicted"] = ["anger", np.nan, "fear"]
        out_path = tmp_path / "out.csv"
        previous.to_csv(out_path)

        done, remaining = _load_resumable_rows(
            str(out_path), seg_df, False, MagicMock()
        )

        assert list(done["predicted"]) == ["anger", "fear"]
        assert list(remaining.index.get_level_values("file")) == [wavs[1]]

    def test_only_failed_rows(self, tmp_path):
        from nkululeko.predict import _build_segmented_df, _load_resumable_rows

        wav = tmp_path / "a.wav"
        _write_silent_wav(wav)
        seg_df = _build_segmented_df([str(wav)])
        out_path = tmp_path / "out.csv"
        seg_df.assign(predicted=np.nan).to_csv(out_path)

        done, remaining = _load_resumable_rows(
            str(out_path), seg_df, False, MagicMock()
        )

        assert done is None
        assert len(remaining) == 1

    def test_restart_removal_failure_warns(self, tmp_path, monkeypatch):
        """If the stale file can't be removed, warn -- don't fail silently
        into the append-after-old-rows corruption this is meant to prevent."""
        from nkululeko.predict import _build_segmented_df, _load_resumable_rows

        wav = tmp_path / "a.wav"
        _write_silent_wav(wav)
        seg_df = _build_segmented_df([str(wav)])

        out_path = tmp_path / "out.csv"
        seg_df.to_csv(out_path)

        monkeypatch.setattr(os, "remove", MagicMock(side_effect=OSError("locked")))

        util = MagicMock()
        _load_resumable_rows(str(out_path), seg_df, True, util)

        assert util.warn.called


class TestAtomicToCsv:
    def test_writes_via_temp_then_replaces(self, tmp_path):
        from nkululeko.predict import _atomic_to_csv

        path = tmp_path / "out.csv"
        _atomic_to_csv(pd.DataFrame({"a": [1, 2]}), str(path))

        assert path.exists()
        assert not (tmp_path / "out.csv.tmp").exists()
        assert pd.read_csv(path)["a"].tolist() == [1, 2]

    def test_does_not_corrupt_existing_file_on_write_failure(self, tmp_path):
        from nkululeko.predict import _atomic_to_csv

        path = tmp_path / "out.csv"
        path.write_text("original content\n")

        broken_df = MagicMock()
        broken_df.to_csv.side_effect = OSError("disk full")

        with pytest.raises(OSError):
            _atomic_to_csv(broken_df, str(path))

        assert path.read_text() == "original content\n"

    def test_cleans_up_temp_file_on_write_failure(self, tmp_path, monkeypatch):
        """A failed df.to_csv() must not leave a stray out.csv.tmp behind."""
        from nkululeko.predict import _atomic_to_csv

        path = tmp_path / "out.csv"

        def fake_to_csv(tmp_path_arg):
            # Simulate a real writer that got partway through before failing.
            with open(tmp_path_arg, "w") as fh:
                fh.write("partial")
            raise OSError("disk full")

        broken_df = MagicMock()
        broken_df.to_csv.side_effect = fake_to_csv

        with pytest.raises(OSError):
            _atomic_to_csv(broken_df, str(path))

        assert not (tmp_path / "out.csv.tmp").exists()
        assert not path.exists()


# ---------------------------------------------------------------------------
# _predict_with_model
# ---------------------------------------------------------------------------


class TestPredictWithModel:
    """Regression: --type model must build a fresh feature extractor from
    FEATS.type, not use the (lie-prone) pickled extractor on the experiment.

    Background: experiment.save() strips inner model/model_interface fields
    so the object can be pickled, but leaves `model_loaded=True` behind.
    A pickled extractor therefore reports as "loaded" but would AttributeError
    in extract_sample(). We must always re-instantiate."""

    def test_missing_feats_type_calls_error(self, monkeypatch, tmp_path):
        from nkululeko.predict import _predict_with_model

        # Minimal in-memory config without FEATS.type set.
        import configparser

        import nkululeko.glob_conf as glob_conf

        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"root": "./", "name": "x"}
        cfg["DATA"] = {"databases": "['adhoc']"}
        cfg["FEATS"] = {}
        cfg["MODEL"] = {}
        monkeypatch.setattr(glob_conf, "config", cfg)

        # Stub out Experiment to avoid pickle / filesystem access.
        from nkululeko import predict as predict_mod

        fake_expr = MagicMock()
        monkeypatch.setattr(
            predict_mod,
            "Experiment",
            lambda *a, **kw: fake_expr,
            raising=False,
        )
        # Patch the import inside _predict_with_model.
        import nkululeko.experiment as expmod

        monkeypatch.setattr(expmod, "Experiment", lambda *a, **kw: fake_expr)

        util = MagicMock()
        util.error.side_effect = SystemExit
        util.get_save_name.return_value = str(tmp_path / "does_not_matter")

        with pytest.raises(SystemExit):
            _predict_with_model(pd.DataFrame(), argparse.Namespace(), util)

    def test_builds_fresh_extractor_from_feats_type(self, monkeypatch, tmp_path):
        """`_predict_with_model` should call `_get_feature_extractor(name)`
        where `name` is the first entry of `FEATS.type`."""
        import configparser

        import nkululeko.glob_conf as glob_conf
        from nkululeko import predict as predict_mod

        # Real audio file so duration-resolution works upstream.
        wav = tmp_path / "x.wav"
        _write_silent_wav(wav)

        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"root": str(tmp_path), "name": "x"}
        cfg["DATA"] = {"databases": "['adhoc']", "target": "emotion"}
        cfg["FEATS"] = {"type": "['praat']"}
        cfg["MODEL"] = {}
        monkeypatch.setattr(glob_conf, "config", cfg)

        # Fake experiment with the bits _predict_with_model uses.
        fake_model = MagicMock()
        fake_model.predict_sample.return_value = {0: 0.7, 1: 0.3}
        fake_expr = MagicMock()
        fake_expr.runmgr.get_best_model.return_value = fake_model
        # Sentinel value on the pickled feature_extractor — we should NOT use it.
        fake_expr.feature_extractor = MagicMock(name="PICKLED-EXTRACTOR-UNUSED")
        fake_expr.label_encoder = None
        import nkululeko.experiment as expmod

        monkeypatch.setattr(expmod, "Experiment", lambda *a, **kw: fake_expr)

        # Spy on _get_feature_extractor.
        fresh_extractor = MagicMock()
        fresh_extractor.extract_sample.return_value = np.array([1.0, 2.0])
        spy = MagicMock(return_value=fresh_extractor)
        monkeypatch.setattr(predict_mod, "_get_feature_extractor", spy)

        # Build the input.
        seg_df = predict_mod._build_segmented_df([str(wav)])

        util = MagicMock()
        util.get_save_name.return_value = str(tmp_path / "whatever")
        util.exp_is_classification.return_value = True
        util.config_val.side_effect = lambda section, key, default: (
            cfg[section][key] if section in cfg and key in cfg[section] else default
        )

        preds = predict_mod._predict_with_model(seg_df, argparse.Namespace(), util)

        # Spy was called with the FEATS.type entry, not "PICKLED-EXTRACTOR-UNUSED".
        assert spy.called
        assert spy.call_args.args[0] == "praat"
        # Pickled extractor was not consulted.
        fake_expr.feature_extractor.extract_sample.assert_not_called()
        # The fresh extractor produced features and we got back a prediction row.
        assert len(preds) == 1

    def test_predicted_label_prefers_predict_sample_override_over_argmax(
        self, monkeypatch, tmp_path
    ):
        """Regression (GH #440): predict_sample() (see model.py) can carry
        the actual predict()-derived label under PREDICTED_LABEL_KEY,
        since for calibrated classifiers like SVC(probability=True) it can
        genuinely disagree with argmax(predict_proba) under class_weight
        on imbalanced data. _predict_with_model must prefer that override,
        not silently recompute (and potentially get wrong) the winning
        label via max(row, key=...) over the probability columns."""
        import configparser

        import nkululeko.glob_conf as glob_conf
        from nkululeko import predict as predict_mod
        from nkululeko.constants import PREDICTED_LABEL_KEY

        wav = tmp_path / "x.wav"
        _write_silent_wav(wav)

        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"root": str(tmp_path), "name": "x"}
        cfg["DATA"] = {"databases": "['adhoc']", "target": "emotion"}
        cfg["FEATS"] = {"type": "['praat']"}
        cfg["MODEL"] = {}
        monkeypatch.setattr(glob_conf, "config", cfg)

        # Class 0 has the highest probability (naive argmax would pick it),
        # but the classifier's own predict() -- stashed under the sentinel
        # key -- says class 1 actually won (the exact SVC/Platt-scaling
        # divergence this key exists to carry through).
        fake_model = MagicMock()
        fake_model.predict_sample.return_value = {
            0: 0.7,
            1: 0.3,
            PREDICTED_LABEL_KEY: 1,
        }
        fake_expr = MagicMock()
        fake_expr.runmgr.get_best_model.return_value = fake_model
        fake_expr.label_encoder = MagicMock()
        fake_expr.label_encoder.inverse_transform.side_effect = (
            lambda arr: np.array(["angry" if arr[0] == 1 else "happy"])
        )
        import nkululeko.experiment as expmod

        monkeypatch.setattr(expmod, "Experiment", lambda *a, **kw: fake_expr)
        monkeypatch.setattr(
            predict_mod,
            "_get_feature_extractor",
            MagicMock(
                return_value=MagicMock(
                    extract_sample=MagicMock(return_value=np.array([1.0, 2.0]))
                )
            ),
        )

        seg_df = predict_mod._build_segmented_df([str(wav)])

        util = MagicMock()
        util.get_save_name.return_value = str(tmp_path / "whatever")
        util.exp_is_classification.return_value = True
        util.config_val.side_effect = lambda section, key, default: (
            cfg[section][key] if section in cfg and key in cfg[section] else default
        )

        preds = predict_mod._predict_with_model(seg_df, argparse.Namespace(), util)

        # Would be "happy" (the argmax of the probability columns) without
        # the fix; must be "angry" (the classifier's actual predict()).
        assert preds.iloc[0]["predicted"] == "angry"
        # The sentinel key must not leak into the output as a bogus
        # probability column.
        assert PREDICTED_LABEL_KEY not in preds.columns

    def test_finetune_model_skips_feature_extractor(self, monkeypatch, tmp_path):
        """Regression for GH #150: MODEL.type = finetune conventionally
        pairs with FEATS.type = [], which _first_extractor()/
        _get_feature_extractor() previously turned into an AttributeError
        ('NoneType' object has no attribute 'lower') before predict_sample()
        was ever reached. Finetuned models must skip extractor resolution
        entirely and get the raw audio signal instead."""
        import configparser

        import nkululeko.glob_conf as glob_conf
        import nkululeko.experiment as expmod
        from nkululeko import predict as predict_mod

        wav = tmp_path / "x.wav"
        _write_silent_wav(wav)

        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"root": str(tmp_path), "name": "x"}
        cfg["DATA"] = {"databases": "['adhoc']", "target": "emotion"}
        cfg["FEATS"] = {"type": "[]"}
        cfg["MODEL"] = {"type": "finetune"}
        monkeypatch.setattr(glob_conf, "config", cfg)

        fake_model = MagicMock()
        fake_model.predict_sample.return_value = {"anger": 0.7, "neutral": 0.3}
        fake_expr = MagicMock()
        fake_expr.runmgr.get_best_model.return_value = fake_model
        fake_expr.label_encoder = None
        monkeypatch.setattr(expmod, "Experiment", lambda *a, **kw: fake_expr)

        # Must not be called at all for a finetuned model.
        spy = MagicMock(side_effect=AssertionError("extractor should not be built"))
        monkeypatch.setattr(predict_mod, "_get_feature_extractor", spy)

        seg_df = predict_mod._build_segmented_df([str(wav)])

        util = MagicMock()
        util.get_save_name.return_value = str(tmp_path / "whatever")
        util.exp_is_classification.return_value = True
        util.config_val.side_effect = lambda section, key, default: (
            cfg[section][key] if section in cfg and key in cfg[section] else default
        )

        preds = predict_mod._predict_with_model(seg_df, argparse.Namespace(), util)

        assert not spy.called
        # predict_sample was called with the raw (signal, ) pair, not features.
        assert fake_model.predict_sample.called
        (signal_arg,), _kwargs = fake_model.predict_sample.call_args
        assert isinstance(signal_arg, np.ndarray)
        assert len(preds) == 1
        # No label_encoder configured -> raw predict_sample() keys are kept
        # as-is (already label strings for TunedModel, unlike the numeric
        # class indices other model types return).
        assert preds.iloc[0]["anger"] == 0.7
        assert preds.iloc[0]["neutral"] == 0.3

    def test_finetune_regression_flattens_to_scalar(self, monkeypatch, tmp_path):
        """TunedModel.predict_sample() returns a 1-element array (e.g.
        array([0.42])) for regression, unlike other model types' bare
        scalar - the output column must still be a plain float."""
        import configparser

        import nkululeko.glob_conf as glob_conf
        import nkululeko.experiment as expmod
        from nkululeko import predict as predict_mod

        wav = tmp_path / "x.wav"
        _write_silent_wav(wav)

        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"root": str(tmp_path), "name": "x"}
        cfg["DATA"] = {"databases": "['adhoc']", "target": "arousal"}
        cfg["FEATS"] = {"type": "[]"}
        cfg["MODEL"] = {"type": "finetune"}
        monkeypatch.setattr(glob_conf, "config", cfg)

        fake_model = MagicMock()
        fake_model.predict_sample.return_value = np.array([0.42], dtype=np.float32)
        fake_expr = MagicMock()
        fake_expr.runmgr.get_best_model.return_value = fake_model
        fake_expr.label_encoder = None
        monkeypatch.setattr(expmod, "Experiment", lambda *a, **kw: fake_expr)
        monkeypatch.setattr(
            predict_mod,
            "_get_feature_extractor",
            MagicMock(side_effect=AssertionError("extractor should not be built")),
        )

        seg_df = predict_mod._build_segmented_df([str(wav)])

        util = MagicMock()
        util.get_save_name.return_value = str(tmp_path / "whatever")
        util.exp_is_classification.return_value = False
        util.config_val.side_effect = lambda section, key, default: (
            cfg[section][key] if section in cfg and key in cfg[section] else default
        )

        preds = predict_mod._predict_with_model(seg_df, argparse.Namespace(), util)

        assert preds.iloc[0]["predicted"] == pytest.approx(0.42, abs=1e-6)
        assert isinstance(preds.iloc[0]["predicted"], float)

    def test_all_rows_failing_calls_error(self, monkeypatch, tmp_path):
        """Regression: if every row raises during prediction (e.g. the
        CUDA-tensor-to-numpy bug hitting every single row of a corpus),
        _predict_with_model must report an error and exit -- not silently
        return a DataFrame with no prediction columns, which _run_list would
        then write out looking like a successful, if empty, run."""
        import configparser

        import nkululeko.glob_conf as glob_conf
        from nkululeko import predict as predict_mod

        wav = tmp_path / "x.wav"
        _write_silent_wav(wav)

        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"root": str(tmp_path), "name": "x"}
        cfg["DATA"] = {"databases": "['adhoc']", "target": "emotion"}
        cfg["FEATS"] = {"type": "['praat']"}
        cfg["MODEL"] = {}
        monkeypatch.setattr(glob_conf, "config", cfg)

        fake_model = MagicMock()
        fake_model.predict_sample.side_effect = RuntimeError(
            "can't convert cuda:0 device type tensor to numpy"
        )
        fake_expr = MagicMock()
        fake_expr.runmgr.get_best_model.return_value = fake_model
        fake_expr.label_encoder = None
        import nkululeko.experiment as expmod

        monkeypatch.setattr(expmod, "Experiment", lambda *a, **kw: fake_expr)

        fresh_extractor = MagicMock()
        fresh_extractor.extract_sample.return_value = np.array([1.0, 2.0])
        monkeypatch.setattr(
            predict_mod, "_get_feature_extractor", MagicMock(return_value=fresh_extractor)
        )

        seg_df = predict_mod._build_segmented_df([str(wav)])

        util = MagicMock()
        util.get_save_name.return_value = str(tmp_path / "whatever")
        util.exp_is_classification.return_value = True
        util.config_val.side_effect = lambda section, key, default: (
            cfg[section][key] if section in cfg and key in cfg[section] else default
        )
        util.error.side_effect = SystemExit

        with pytest.raises(SystemExit):
            predict_mod._predict_with_model(seg_df, argparse.Namespace(), util)

        assert util.error.called

    def test_resume_skips_rows_already_in_outfile(self, monkeypatch, tmp_path):
        """Rows already present in --outfile from an earlier, interrupted
        run must be skipped -- only the remaining rows get (re)computed."""
        from nkululeko import predict as predict_mod

        wav1, wav2 = tmp_path / "one.wav", tmp_path / "two.wav"
        _write_silent_wav(wav1)
        _write_silent_wav(wav2)
        seg_df, util, fake_model = _setup_predict_with_model_env(
            monkeypatch, tmp_path, [wav1, wav2], predict_return=0.42
        )
        util.exp_is_classification.return_value = False

        # Pre-populate out_path with the same column shape a real run would
        # have produced (regression -> a single "predicted" column), as if a
        # previous, interrupted run already finished wav1.
        out_path = tmp_path / "out.csv"
        done_df = predict_mod._build_segmented_df([str(wav1)])
        done_df["predicted"] = 0.99
        done_df.to_csv(out_path)

        preds = predict_mod._predict_with_model(
            seg_df, argparse.Namespace(), util, out_path=str(out_path)
        )

        fake_model.predict_sample.assert_called_once()
        assert len(preds) == 2

    def test_resume_appends_new_rows_to_outfile(self, monkeypatch, tmp_path):
        """The newly-computed row must be appended to --outfile immediately,
        alongside whatever a previous run already wrote there."""
        from nkululeko import predict as predict_mod

        wav1, wav2 = tmp_path / "one.wav", tmp_path / "two.wav"
        _write_silent_wav(wav1)
        _write_silent_wav(wav2)
        seg_df, util, fake_model = _setup_predict_with_model_env(
            monkeypatch, tmp_path, [wav1, wav2], predict_return=0.42
        )
        util.exp_is_classification.return_value = False

        # Pre-populate out_path with the same column shape a real run would
        # have produced (regression -> a single "predicted" column), as if a
        # previous, interrupted run already finished wav1.
        out_path = tmp_path / "out.csv"
        done_df = predict_mod._build_segmented_df([str(wav1)])
        done_df["predicted"] = 0.99
        done_df.to_csv(out_path)

        predict_mod._predict_with_model(
            seg_df, argparse.Namespace(), util, out_path=str(out_path)
        )

        on_disk = audformat.utils.read_csv(str(out_path))
        assert len(on_disk) == 2
        wav2_row = on_disk.loc[on_disk.index.get_level_values("file") == str(wav2)]
        assert len(wav2_row) == 1

    @pytest.mark.parametrize("newer", [True, False])
    def test_resume_warns_if_the_model_is_newer(self, monkeypatch, tmp_path, newer):
        """The rows in --outfile may be from an older model (GH #538)."""
        from nkululeko import predict as predict_mod

        wav = tmp_path / "one.wav"
        _write_silent_wav(wav)
        seg_df, util, _ = _setup_predict_with_model_env(monkeypatch, tmp_path, [wav])
        out_path = tmp_path / "out.csv"
        seg_df.assign(predicted="0").to_csv(out_path)
        experiment = tmp_path / "whatever"
        experiment.touch()
        written = out_path.stat().st_mtime
        experiment_time = written + (60 if newer else -60)
        os.utime(experiment, (experiment_time, experiment_time))

        predict_mod._predict_with_model(
            seg_df, argparse.Namespace(), util, out_path=str(out_path)
        )

        warnings = [str(call) for call in util.warn.call_args_list]
        assert any("--restart" in text for text in warnings) == newer

    def test_restart_flag_ignores_existing_outfile(self, monkeypatch, tmp_path):
        """--restart must recompute every row, not just the missing ones."""
        from nkululeko import predict as predict_mod

        wav1, wav2 = tmp_path / "one.wav", tmp_path / "two.wav"
        _write_silent_wav(wav1)
        _write_silent_wav(wav2)
        seg_df, util, fake_model = _setup_predict_with_model_env(
            monkeypatch, tmp_path, [wav1, wav2], predict_return=0.42
        )
        util.exp_is_classification.return_value = False

        # Pre-populate out_path with the same column shape a real run would
        # have produced (regression -> a single "predicted" column), as if a
        # previous, interrupted run already finished wav1.
        out_path = tmp_path / "out.csv"
        done_df = predict_mod._build_segmented_df([str(wav1)])
        done_df["predicted"] = 0.99
        done_df.to_csv(out_path)

        predict_mod._predict_with_model(
            seg_df, argparse.Namespace(), util, out_path=str(out_path), restart=True
        )

        assert fake_model.predict_sample.call_count == 2

    def _run_scaled(self, monkeypatch, tmp_path, scale, scaler_feats, model_type="svm"):
        """Run `_predict_with_model` on two files with float32 features of
        shape (1, 2). Returns (list of predict_sample inputs, util)."""
        import nkululeko.experiment as expmod
        import nkululeko.glob_conf as glob_conf
        from nkululeko import predict as predict_mod

        wavs = [tmp_path / "a.wav", tmp_path / "b.wav"]
        for wav in wavs:
            _write_silent_wav(wav)
        seg_df, util, fake_model = _setup_predict_with_model_env(
            monkeypatch, tmp_path, wavs
        )
        glob_conf.config["MODEL"]["type"] = model_type
        if scale:
            glob_conf.config["FEATS"]["scale"] = scale
        expmod.Experiment().scaler_feats = scaler_feats
        extractor = predict_mod._get_feature_extractor()
        extractor.extract_sample.return_value = np.array(
            [[2.0, 300.0]], dtype=np.float32
        )
        predict_mod._predict_with_model(seg_df, argparse.Namespace(), util)
        return [c.args[0] for c in fake_model.predict_sample.call_args_list], util

    @staticmethod
    def _fitted_scaler(scale):
        """A Scaler as it is stored in the experiment, fitted on two features
        with very different ranges."""
        from nkululeko.scaler import Scaler

        train = pd.DataFrame(
            {"f1": [0.0, 1.0, 2.0], "f2": [100.0, 200.0, 600.0]}, index=list("abc")
        )
        speakers = pd.DataFrame({"speaker": ["s1", "s1", "s1"]}, index=train.index)
        scaler_feats = Scaler(
            speakers, speakers, train.copy(), train.copy(), scale, context=MagicMock()
        )
        scaler_feats.scale()
        return scaler_feats

    @pytest.mark.parametrize(
        "scale, expected",
        [
            ("standard", [[1.2247449, 0.0]]),
            ("minmax", [[1.0, 0.4]]),
        ],
    )
    def test_scale_uses_fitted_scaler(self, monkeypatch, tmp_path, scale, expected):
        """Regression for GH #505: samples were scaled by their own mean and
        standard deviation instead of the scaler fitted in training."""
        inputs, util = self._run_scaled(
            monkeypatch, tmp_path, scale, self._fitted_scaler(scale)
        )

        assert len(inputs) == 2
        for features in inputs:
            np.testing.assert_allclose(features, expected, atol=1e-6)
            # the MLP models need float32
            assert features.dtype == np.float32
            assert features.shape == (1, 2)
        util.warn.assert_not_called()

    @pytest.mark.parametrize("shape", [(2,), (1, 2)])
    def test_scale_sample_keeps_shape_and_dtype(self, shape):
        from nkululeko.predict import _scale_sample

        features = np.array([2.0, 300.0], dtype=np.float32).reshape(shape)
        scaled = _scale_sample(features, self._fitted_scaler("minmax").scaler)

        assert scaled.shape == shape
        assert scaled.dtype == np.float32
        np.testing.assert_allclose(scaled.flatten(), [1.0, 0.4], atol=1e-6)

    @pytest.mark.parametrize("scale", ["speaker", "bins", "standard"])
    def test_scale_without_fitted_scaler_warns_once(self, monkeypatch, tmp_path, scale):
        """speaker and bins have no scaler for new samples, and an experiment
        may have been saved without one: per-sample scaling and one warning."""
        scaler_feats = None if scale == "standard" else self._fitted_scaler(scale)
        inputs, util = self._run_scaled(monkeypatch, tmp_path, scale, scaler_feats)

        assert len(inputs) == 2
        for features in inputs:
            np.testing.assert_allclose(features, [[-1.0, 1.0]])
        util.warn.assert_called_once()
        assert f"FEATS.scale = {scale}" in util.warn.call_args.args[0]
        assert "unreliable" in util.warn.call_args.args[0]

    def test_no_scaling_without_scale(self, monkeypatch, tmp_path):
        inputs, util = self._run_scaled(
            monkeypatch, tmp_path, None, self._fitted_scaler("standard")
        )

        for features in inputs:
            np.testing.assert_array_equal(features, [[2.0, 300.0]])
        util.warn.assert_not_called()

    @pytest.mark.parametrize(
        "columns, trained, expected",
        [
            (["f1", "f2", "f3"], ["f1", "f2", "f3"], [1, 2, 3]),
            # in the order of the training
            (["f1", "f2", "f3"], ["f3", "f1"], [3, 1]),
            # nothing to select by: unnamed features, or unknown training columns
            (None, ["f3", "f1"], [1, 2, 3]),
            (["f1", "f2", "f3"], [], [1, 2, 3]),
        ],
    )
    @pytest.mark.parametrize("shape", [(3,), (1, 3)])
    def test_select_trained_features(self, columns, trained, expected, shape):
        from nkululeko.predict import _select_trained_features

        features = np.array([1, 2, 3], dtype=np.float32).reshape(shape)
        selected = _select_trained_features(features, columns, trained)

        assert selected.dtype == np.float32
        assert selected.ndim == len(shape)
        assert selected.flatten().tolist() == expected

    def test_select_fails_if_a_trained_feature_is_missing(self):
        """Even if the number of features is right, the values would be wrong."""
        from nkululeko.predict import _select_trained_features

        with pytest.raises(ValueError, match="1 of the 2 features .* e.g. other"):
            _select_trained_features(np.ones(2), ["f1", "f2"], ["f1", "other"])

    def test_model_gets_only_the_selected_features(self, monkeypatch, tmp_path):
        """With FEATS.features the model got all features and failed (#516)."""
        import nkululeko.experiment as expmod
        from nkululeko import predict as predict_mod

        wav = tmp_path / "a.wav"
        _write_silent_wav(wav)
        seg_df, util, fake_model = _setup_predict_with_model_env(
            monkeypatch, tmp_path, [wav]
        )
        expmod.Experiment().feats_train = pd.DataFrame(columns=["f3", "f1"])
        extractor = predict_mod._get_feature_extractor()
        extractor.extract_sample.return_value = np.array([[1.0, 2.0, 3.0]])
        extractor.sample_columns = ["f1", "f2", "f3"]

        predict_mod._predict_with_model(seg_df, argparse.Namespace(), util)

        features = fake_model.predict_sample.call_args.args[0]
        np.testing.assert_array_equal(features, [[3.0, 1.0]])

    @pytest.mark.parametrize("feats_type", ["os", "praat", "voicesauce"])
    def test_sample_columns_are_the_training_columns(
        self, monkeypatch, tmp_path, feats_type
    ):
        """The features are selected by name, so extract_sample() has to use
        the names and the order of extract()."""
        import configparser

        from nkululeko.experiment_context import ExperimentContext, use_context
        from nkululeko.feature_extractor import FeatureExtractor

        audio = os.path.abspath("data/test/audio/03a01Fa.wav")
        monkeypatch.chdir(tmp_path)  # praat writes a file here
        config = configparser.ConfigParser()
        config["EXP"] = {"root": str(tmp_path), "name": "exp"}
        config["DATA"] = {"databases": "['db']"}
        config["FEATS"] = {"type": f"['{feats_type}']"}
        config["MODEL"] = {"type": "svm"}
        context = ExperimentContext(config=config)
        index = audformat.utils.to_segmented_index(
            audformat.filewise_index([audio]), allow_nat=False
        )
        with use_context(context):
            extractor = FeatureExtractor(
                pd.DataFrame(index=index), [feats_type], "db", "train", context=context
            )
            trained = extractor.extract()
            signal, sr = audiofile.read(audio, always_2d=True)
            sample = extractor.feat_extractor.extract_sample(signal, sr)

        assert extractor.feat_extractor.sample_columns == list(trained.columns)
        np.testing.assert_allclose(sample, trained.to_numpy(), rtol=1e-3)

    @pytest.mark.parametrize("scale", ["standard", "speaker"])
    def test_finetune_model_is_not_scaled(self, monkeypatch, tmp_path, scale):
        """Finetuned models take the raw (here: silent) audio signal."""
        inputs, util = self._run_scaled(
            monkeypatch,
            tmp_path,
            scale,
            self._fitted_scaler(scale),
            model_type="finetune",
        )

        for signal in inputs:
            assert signal.shape == (1, 1600)
            assert not signal.any()
        util.warn.assert_not_called()


class TestPredictWithFeatures:
    def test_all_rows_failing_calls_error(self, monkeypatch, tmp_path):
        """Same regression as TestPredictWithModel, but for the --type feats
        path: if feature extraction fails for every row, report an error and
        exit rather than silently writing an empty-of-features CSV."""
        from nkululeko import predict as predict_mod

        wav = tmp_path / "x.wav"
        _write_silent_wav(wav)

        broken_extractor = MagicMock()
        broken_extractor.extract_sample.side_effect = RuntimeError("boom")
        monkeypatch.setattr(
            predict_mod,
            "_get_feature_extractor",
            MagicMock(return_value=broken_extractor),
        )

        seg_df = predict_mod._build_segmented_df([str(wav)])

        util = MagicMock()
        util.error.side_effect = SystemExit

        with pytest.raises(SystemExit):
            predict_mod._predict_with_features(seg_df, "praat", util)

        assert util.error.called

    def _setup(self, monkeypatch, tmp_path, wav1, wav2):
        from nkululeko import predict as predict_mod

        _write_silent_wav(wav1)
        _write_silent_wav(wav2)

        extractor = MagicMock()
        extractor.extract_sample.return_value = np.array([1.0, 2.0])
        monkeypatch.setattr(
            predict_mod, "_get_feature_extractor", MagicMock(return_value=extractor)
        )

        seg_df = predict_mod._build_segmented_df([str(wav1), str(wav2)])

        # Pre-populate out_path as if a previous, interrupted run already
        # finished wav1, using the same feat_0/feat_1 shape a real run would.
        out_path = tmp_path / "out.csv"
        done_df = predict_mod._build_segmented_df([str(wav1)])
        done_df["feat_0"] = 9.0
        done_df["feat_1"] = 8.0
        done_df.to_csv(out_path)

        return seg_df, extractor, out_path

    def test_resume_skips_rows_already_in_outfile(self, monkeypatch, tmp_path):
        from nkululeko import predict as predict_mod

        wav1, wav2 = tmp_path / "one.wav", tmp_path / "two.wav"
        seg_df, extractor, out_path = self._setup(monkeypatch, tmp_path, wav1, wav2)

        util = MagicMock()
        preds = predict_mod._predict_with_features(
            seg_df, "praat", util, out_path=str(out_path)
        )

        extractor.extract_sample.assert_called_once()
        assert len(preds) == 2

    def test_resume_appends_new_rows_to_outfile(self, monkeypatch, tmp_path):
        from nkululeko import predict as predict_mod

        wav1, wav2 = tmp_path / "one.wav", tmp_path / "two.wav"
        seg_df, extractor, out_path = self._setup(monkeypatch, tmp_path, wav1, wav2)

        util = MagicMock()
        predict_mod._predict_with_features(
            seg_df, "praat", util, out_path=str(out_path)
        )

        on_disk = audformat.utils.read_csv(str(out_path))
        assert len(on_disk) == 2
        wav2_row = on_disk.loc[on_disk.index.get_level_values("file") == str(wav2)]
        assert len(wav2_row) == 1

    def test_restart_flag_ignores_existing_outfile(self, monkeypatch, tmp_path):
        from nkululeko import predict as predict_mod

        wav1, wav2 = tmp_path / "one.wav", tmp_path / "two.wav"
        seg_df, extractor, out_path = self._setup(monkeypatch, tmp_path, wav1, wav2)

        util = MagicMock()
        predict_mod._predict_with_features(
            seg_df, "praat", util, out_path=str(out_path), restart=True
        )

        assert extractor.extract_sample.call_count == 2


# ---------------------------------------------------------------------------
# do_test backwards-compat shim
# ---------------------------------------------------------------------------


class TestDoTest:
    def test_missing_config_exits(self):
        from nkululeko.predict import do_test

        with pytest.raises(SystemExit):
            do_test("/no/such/config.ini", "out.csv")


# ---------------------------------------------------------------------------
# _run_from_config
# ---------------------------------------------------------------------------


def _make_segmented_df(files):
    """Build a small audformat-segmented DataFrame for fake df_train/df_test."""
    starts = [pd.Timedelta(0)] * len(files)
    ends = [pd.Timedelta(seconds=1)] * len(files)
    idx = audformat.segmented_index(files=files, starts=starts, ends=ends)
    return pd.DataFrame({"emotion": ["happy"] * len(files)}, index=idx)


class _FakeExperimentFactory:
    """Builds a fake Experiment with the methods _run_from_config calls."""

    def __init__(self, df_train, df_test):
        self._df_train = df_train
        self._df_test = df_test

    def __call__(self, config):
        e = MagicMock()
        e.df_train = self._df_train
        e.df_test = self._df_test
        return e


class TestRunFromConfig:
    """`_run_from_config` reads EXP.sample_selection (defaults to 'all'),
    runs the prediction over the selected subset, and writes one CSV."""

    def _run(self, monkeypatch, tmp_path, sample_selection=None, n_train=2, n_test=3):
        """Drive _run_from_config with a stubbed Experiment + predict_df."""
        import configparser

        import nkululeko.glob_conf as glob_conf
        from nkululeko import predict as predict_mod
        import nkululeko.experiment as expmod

        # Real wavs so segmented indices are valid; n_train+n_test files.
        train_files, test_files = [], []
        for i in range(n_train):
            p = tmp_path / f"train_{i}.wav"
            _write_silent_wav(p)
            train_files.append(str(p))
        for i in range(n_test):
            p = tmp_path / f"test_{i}.wav"
            _write_silent_wav(p)
            test_files.append(str(p))

        df_train = _make_segmented_df(train_files)
        df_test = _make_segmented_df(test_files)
        monkeypatch.setattr(
            expmod, "Experiment", _FakeExperimentFactory(df_train, df_test)
        )

        # Minimal config; EXP.sample_selection only set when caller asks.
        cfg = configparser.ConfigParser()
        cfg["EXP"] = {"name": "x", "root": str(tmp_path)}
        if sample_selection is not None:
            cfg["EXP"]["sample_selection"] = sample_selection
        cfg["DATA"] = {"databases": "['adhoc']"}
        cfg["FEATS"] = {}
        cfg["MODEL"] = {}
        monkeypatch.setattr(glob_conf, "config", cfg)

        # Capture the seg_df passed to _predict_df so we can assert on size.
        seen = {}

        def fake_predict_df(seg_df, args, util, **kwargs):
            seen["n_rows"] = len(seg_df)
            return pd.DataFrame({"snr_pred": [1.0] * len(seg_df)}, index=seg_df.index)

        monkeypatch.setattr(predict_mod, "_predict_df", fake_predict_df)

        out = tmp_path / "out.csv"
        args = argparse.Namespace(
            config="dummy.ini",
            outfile=str(out),
            ptype="feats",
            model="snr",
        )
        util = MagicMock()
        util.error.side_effect = SystemExit
        util.config_val.side_effect = lambda section, key, default: (
            cfg[section][key] if section in cfg and key in cfg[section] else default
        )

        predict_mod._run_from_config(args, util)
        return seen, out

    def test_defaults_to_all(self, monkeypatch, tmp_path):
        seen, out = self._run(
            monkeypatch, tmp_path, sample_selection=None, n_train=2, n_test=3
        )
        # default = all -> concatenated rows
        assert seen["n_rows"] == 5
        assert out.is_file()
        # Output has the prediction column merged in.
        result = pd.read_csv(out)
        assert "snr_pred" in result.columns

    def test_sample_selection_all(self, monkeypatch, tmp_path):
        seen, _ = self._run(
            monkeypatch, tmp_path, sample_selection="all", n_train=2, n_test=3
        )
        assert seen["n_rows"] == 5

    def test_sample_selection_train(self, monkeypatch, tmp_path):
        seen, _ = self._run(
            monkeypatch, tmp_path, sample_selection="train", n_train=2, n_test=3
        )
        assert seen["n_rows"] == 2

    def test_sample_selection_test(self, monkeypatch, tmp_path):
        seen, _ = self._run(
            monkeypatch, tmp_path, sample_selection="test", n_train=2, n_test=3
        )
        assert seen["n_rows"] == 3

    def test_unknown_sample_selection_errors(self, monkeypatch, tmp_path):
        with pytest.raises(SystemExit):
            self._run(monkeypatch, tmp_path, sample_selection="bogus")

    def test_empty_selection_errors(self, monkeypatch, tmp_path):
        with pytest.raises(SystemExit):
            self._run(
                monkeypatch, tmp_path, sample_selection="train", n_train=0, n_test=3
            )


class TestMainFallthroughToConfig:
    """End-to-end: --config without any input flag dispatches to _run_from_config."""

    def test_main_with_only_config_calls_run_from_config(self, tmp_path, monkeypatch):
        from nkululeko import predict as predict_mod

        # Write a real config file so _load_config can read it.
        cfg_path = tmp_path / "exp.ini"
        cfg_path.write_text(
            "[EXP]\nroot = ./\nname = x\nsample_selection = train\n"
            "[DATA]\ndatabases = ['adhoc']\n"
            "[FEATS]\ntype = ['snr']\n"
            "[MODEL]\n"
        )

        called = {"yes": False}

        def fake_run_from_config(args, util):
            called["yes"] = True
            # match the EXP.sample_selection we set above
            assert util.config_val("EXP", "sample_selection", "all") == "train"

        monkeypatch.setattr(predict_mod, "_run_from_config", fake_run_from_config)

        argv = ["predict.py", "--config", str(cfg_path)]
        with patch.object(sys, "argv", argv):
            predict_mod.main()

        assert called["yes"]


# ---------------------------------------------------------------------------
# main() smoke
# ---------------------------------------------------------------------------


class TestMain:
    def test_help_exits_cleanly(self):
        from nkululeko.predict import main

        with patch.object(sys, "argv", ["predict.py", "--help"]):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_no_input_and_no_config_errors(self):
        """Without --file/--folder/--list/--mic AND without --config,
        util.error is invoked. (With --config we fall through to
        _run_from_config; see TestRunFromConfig.)"""
        from nkululeko.predict import main

        # `--model snr` satisfies the FEATS-type pre-check so we hit the
        # "no input given" branch (util.error -> sys.exit).
        with patch.object(sys, "argv", ["predict.py", "--model", "snr"]):
            with pytest.raises(SystemExit):
                main()

    def test_type_model_requires_config(self):
        """`--type model` without `--config` must call util.error -> exit."""
        from nkululeko.predict import main

        with patch.object(
            sys,
            "argv",
            ["predict.py", "--type", "model", "--file", "x.wav"],
        ):
            with pytest.raises(SystemExit):
                main()


# ---------------------------------------------------------------------------
# Integration through main() with backends mocked
# ---------------------------------------------------------------------------


class TestMainEndToEnd:
    def test_main_dispatches_to_files(self, tmp_path):
        """End-to-end: main() drives _run_files for --file, given a stub backend."""
        from nkululeko import predict as predict_mod

        audio = tmp_path / "sample.wav"
        _write_silent_wav(audio)

        def fake_predict_df(seg_df, args, util, **kwargs):
            return pd.DataFrame(
                {"snr_pred": [42.0]},
                index=seg_df.index,
            )

        argv = [
            "predict.py",
            "--file",
            str(audio),
            "--model",
            "snr",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(predict_mod, "_predict_df", side_effect=fake_predict_df),
        ):
            predict_mod.main()

        out = tmp_path / "sample_result.txt"
        assert out.is_file()
        assert "snr_pred: 42.0" in out.read_text()
