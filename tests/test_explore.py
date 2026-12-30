"""Tests for nkululeko/explore.py's CLI argument handling."""

import os
import tempfile
from unittest.mock import MagicMock

import audiofile
import numpy as np
import pytest


class TestExploreMainConfigArgument:
    def test_config_accepted_positionally(self, capsys, monkeypatch):
        """GH #458: explore should run without --config, like most other
        modules (e.g. nkululeko.augment), accepting the config file as a
        positional argument instead."""
        import nkululeko.explore as explore_mod

        monkeypatch.setattr("sys.argv", ["nkululeko.explore", "positional.ini"])

        with pytest.raises(SystemExit):
            explore_mod.main()

        captured = capsys.readouterr()
        assert "positional.ini" in captured.out

    def test_positional_config_takes_priority_over_default(self, capsys, monkeypatch):
        import nkululeko.explore as explore_mod

        monkeypatch.setattr("sys.argv", ["nkululeko.explore", "mine.ini"])

        with pytest.raises(SystemExit):
            explore_mod.main()

        captured = capsys.readouterr()
        assert "mine.ini" in captured.out
        assert "exp.ini" not in captured.out

    def test_no_args_falls_back_to_default_config(self, capsys, monkeypatch):
        import nkululeko.explore as explore_mod

        monkeypatch.setattr("sys.argv", ["nkululeko.explore"])

        with pytest.raises(SystemExit):
            explore_mod.main()

        captured = capsys.readouterr()
        assert "exp.ini" in captured.out


class TestSavedExperimentIsStale:
    """Review on #468: explore's saved-experiment pickle (expr.load()) is a
    second cache layer separate from the traindf.csv/testdf.csv split
    cache -- loading it bypasses load_datasets()/Dataset.prepare()
    entirely, so should_reuse_split()'s source-mtime check never runs on
    this path. _saved_experiment_is_stale() applies the same check here."""

    def _util(self, data_files):
        util = MagicMock()
        util.config_val_data.side_effect = (
            lambda name, key, default: data_files.get(name, default)
        )
        util.config_val_bool.return_value = False
        return util

    def test_false_when_no_csv_backed_dataset(self):
        from nkululeko.explore import _saved_experiment_is_stale

        util = self._util({"mydb": "mydb"})  # audb-managed, no local file
        config = {"DATA": {"databases": "['mydb']"}}

        assert not _saved_experiment_is_stale("/no/such/save.pkl", config, util)

    def test_false_when_source_is_older_than_save_file(self):
        from nkululeko.explore import _saved_experiment_is_stale

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "data.csv")
            save_path = os.path.join(tmp, "save.pkl")
            open(csv_path, "w").close()
            open(save_path, "w").close()
            os.utime(csv_path, (1, 1))

            util = self._util({"mydb": csv_path})
            config = {"DATA": {"databases": "['mydb']"}}

            assert not _saved_experiment_is_stale(save_path, config, util)

    def test_true_when_source_is_newer_than_save_file(self):
        from nkululeko.explore import _saved_experiment_is_stale

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "data.csv")
            save_path = os.path.join(tmp, "save.pkl")
            open(save_path, "w").close()
            os.utime(save_path, (1, 1))
            open(csv_path, "w").close()

            util = self._util({"mydb": csv_path})
            config = {"DATA": {"databases": "['mydb']"}}

            assert _saved_experiment_is_stale(save_path, config, util)

    def test_false_when_save_file_does_not_exist_yet(self):
        """First run: there's nothing to compare against, so this isn't
        "stale" -- it's just not there, handled separately by the
        FileNotFoundError fallback."""
        from nkululeko.explore import _saved_experiment_is_stale

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "data.csv")
            open(csv_path, "w").close()

            util = self._util({"mydb": csv_path})
            config = {"DATA": {"databases": "['mydb']"}}

            assert not _saved_experiment_is_stale(
                os.path.join(tmp, "no_such_save.pkl"), config, util
            )

    def test_false_when_databases_key_is_missing(self):
        from nkululeko.explore import _saved_experiment_is_stale

        util = self._util({})
        assert not _saved_experiment_is_stale("/no/such/save.pkl", {"DATA": {}}, util)


class TestShouldReuseSavedExperiment:
    """Review on #468 (round 2): DATA.no_reuse=True must force a fresh
    load of the saved experiment regardless of _saved_experiment_is_stale()
    -- that check only catches one specific kind of staleness (a newer
    CSV) and was never meant to be the only way to force a fresh run."""

    def _util(self, data_files, no_reuse=False):
        util = MagicMock()
        util.config_val_data.side_effect = (
            lambda name, key, default: data_files.get(name, default)
        )
        util.config_val_bool.return_value = no_reuse
        return util

    def test_reused_when_not_stale_and_no_reuse_unset(self):
        from nkululeko.explore import _should_reuse_saved_experiment

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "data.csv")
            save_path = os.path.join(tmp, "save.pkl")
            open(csv_path, "w").close()
            open(save_path, "w").close()
            os.utime(csv_path, (1, 1))

            util = self._util({"mydb": csv_path}, no_reuse=False)
            config = {"DATA": {"databases": "['mydb']"}}

            assert _should_reuse_saved_experiment(save_path, config, util)

    def test_not_reused_when_no_reuse_set_even_if_not_stale(self):
        from nkululeko.explore import _should_reuse_saved_experiment

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "data.csv")
            save_path = os.path.join(tmp, "save.pkl")
            open(csv_path, "w").close()
            open(save_path, "w").close()
            os.utime(csv_path, (1, 1))

            util = self._util({"mydb": csv_path}, no_reuse=True)
            config = {"DATA": {"databases": "['mydb']"}}

            assert not _should_reuse_saved_experiment(save_path, config, util)

    def test_not_reused_when_stale_even_if_no_reuse_unset(self):
        from nkululeko.explore import _should_reuse_saved_experiment

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "data.csv")
            save_path = os.path.join(tmp, "save.pkl")
            open(save_path, "w").close()
            os.utime(save_path, (1, 1))
            open(csv_path, "w").close()

            util = self._util({"mydb": csv_path}, no_reuse=False)
            config = {"DATA": {"databases": "['mydb']"}}

            assert not _should_reuse_saved_experiment(save_path, config, util)


class TestExploreWithoutTarget:
    """Data that has no labels yet can be explored."""

    def _run(self, tmp_path, monkeypatch, target, expl):
        import nkululeko.explore as explore_mod

        monkeypatch.chdir(tmp_path)
        rng = np.random.default_rng(0)
        rows = [f"{i}.wav,s{i % 3},{rng.random()}" for i in range(8)]
        for i in range(8):
            audiofile.write(f"{i}.wav", rng.random(1600).astype("float32"), 16000)
        (tmp_path / "x.csv").write_text("\n".join(["file,speaker,size", *rows]))
        (tmp_path / "exp.ini").write_text(
            "[EXP]\nroot = ./res/\nname = exp\n[DATA]\ndatabases = ['x']\n"
            "x = ./x.csv\nx.type = csv\nx.absolute_path = False\n"
            f"x.split_strategy = train\n{target}\n[FEATS]\ntype = ['os']\n"
            f"[MODEL]\ntype = xgb\n[EXPL]\n{expl}\n"
        )
        monkeypatch.setattr("sys.argv", ["nkululeko.explore"])
        explore_mod.main()
        return os.listdir("res/exp/images")

    @pytest.mark.parametrize("target", ["target = none", ""])
    def test_value_counts(self, target, tmp_path, monkeypatch):
        expl = "value_counts = [['speaker'], ['speaker', 'size']]"
        images = self._run(tmp_path, monkeypatch, target, expl)
        assert "speaker_distribution_samples.png" in images
        assert "speaker-size_samples.png" in images

    @pytest.mark.parametrize(
        "option",
        ["feature_distributions = True", "shap = True", "scatter = ['pca']"],
    )
    def test_options_that_need_a_target(self, option, tmp_path, monkeypatch, capsys):
        with pytest.raises(SystemExit):
            self._run(tmp_path, monkeypatch, "target = none", option)
        output = capsys.readouterr().out
        assert "need a target" in output
        assert option.split(" =")[0] in output
