"""Tests for nkululeko/export.py."""

import os

import audformat
import audiofile
import numpy as np
import pandas as pd
import pytest

from nkululeko.export import _process_split, main
from nkululeko.utils.errors import NkululukoError

SR = 16000


@pytest.fixture
def audio_dir(tmp_path, monkeypatch):
    """A working directory with three one-second files of different levels."""
    monkeypatch.chdir(tmp_path)
    for name, level in (("a", 0.1), ("b", 0.2), ("c", 0.3)):
        path = f"data/{name}/1.wav"
        os.makedirs(os.path.dirname(path))
        audiofile.write(path, np.full(SR, level, "float32"), SR)
    return tmp_path


def _df(rows):
    """A dataframe from (name, start, end) tuples, labelled with the name."""
    names, starts, ends = zip(*rows)
    index = audformat.segmented_index([f"data/{n}/1.wav" for n in names], starts, ends)
    return pd.DataFrame({"label": names}, index=index)


def _exported_level(file):
    return round(float(audiofile.read(os.path.join("exported", file))[0].mean()), 2)


def _check_labels(df):
    levels = {"a": 0.1, "b": 0.2, "c": 0.3}
    for (file, _, _), label in zip(df.index, df["label"]):
        assert _exported_level(file) == levels[label]


@pytest.mark.parametrize("orig_root", ["data", "data/"])
def test_labels_stay_with_their_files(audio_dir, orig_root):
    df = _df([("c", 0, 1), ("a", 0, 1), ("b", 0, 1)])
    result = _process_split(df, "train", False, "exported", orig_root)
    files = result.index.get_level_values("file")
    assert list(files) == ["data/c/1.wav", "data/a/1.wav", "data/b/1.wav"]
    _check_labels(result)


def test_split_of_a_larger_dataframe(audio_dir):
    df = _df([("c", 0, 1), ("a", 0, 1), ("b", 0, 1)]).iloc[:2]
    result = _process_split(df, "test", False, "exported", "data")
    assert list(result["label"]) == ["c", "a"]
    assert set(result["split"]) == {"test"}
    _check_labels(result)


def test_empty_split(audio_dir):
    result = _process_split(pd.DataFrame(), "test", False, "exported", "data")
    assert result.empty


def test_several_segments_of_a_file_without_splitting(audio_dir):
    df = _df([("b", 0.5, 1), ("a", 0, 1), ("b", 0, 0.5)])
    result = _process_split(df, "train", False, "exported", "data")
    # the original files are kept, so the segments are still needed
    starts = result.index.get_level_values("start").total_seconds()
    assert list(starts) == [0.5, 0, 0]
    _check_labels(result)


def test_segments_as_files(audio_dir):
    # two segments start at the same time
    df = _df([("b", 0.5, 1), ("a", 0, 1), ("b", 0, 0.5), ("b", 0, 0.25)])
    result = _process_split(df, "train", True, "exported", "data")
    files = result.index.get_level_values("file")
    assert files[0] == "data/b/1_0.5-1.0.wav"
    assert files.nunique() == 4
    _check_labels(result)
    # start and end refer to the new files
    for (file, start, end), duration in zip(result.index, [0.5, 1, 0.5, 0.25]):
        assert start.total_seconds() == 0
        assert end.total_seconds() == duration
        assert audiofile.duration(os.path.join("exported", file)) == duration


@pytest.mark.parametrize("orig_root", ["./data", "ABSOLUTE", "other/../data"])
def test_other_ways_to_write_orig_root(audio_dir, orig_root):
    if orig_root == "ABSOLUTE":
        orig_root = str(audio_dir / "data")
    df = _df([("a", 0, 1)])
    result = _process_split(df, "train", False, "exported", orig_root)
    assert result.index[0][0] == "data/a/1.wav"


def test_orig_root_as_part_of_the_path(audio_dir, monkeypatch):
    df = _df([("a", 0, 1)])
    df.index = audformat.segmented_index([str(audio_dir / "data/a/1.wav")], [0], [1])
    (audio_dir / "elsewhere").mkdir()
    monkeypatch.chdir(audio_dir / "elsewhere")
    result = _process_split(df, "train", False, "exported", "data")
    assert result.index[0][0] == "data/a/1.wav"


def test_wrong_orig_root(audio_dir):
    with pytest.raises(NkululukoError, match="orig_root ./other .* data/a"):
        _process_split(_df([("a", 0, 1)]), "train", False, "exported", "./other")


class TestMain:
    def _run(self, audio_dir, monkeypatch, export, folder):
        config = "[EXP]\nroot = ./res/\nname = x\ntraindevtest = True\n[DATA]\n"
        config += "databases = ['train', 'dev', 'test']\ntarget = label\n"
        config += "labels = ['x', 'y']\n"
        for name, split in (("a", "train"), ("b", "dev"), ("c", "test")):
            rows = f"file,label\ndata/{name}/1.wav,x\ndata/{name}/2.wav,y\n"
            audiofile.write(f"data/{name}/2.wav", np.zeros(SR, "float32"), SR)
            (audio_dir / f"{split}.csv").write_text(rows)
            config += f"{split} = ./{split}.csv\n{split}.type = csv\n"
            config += f"{split}.absolute_path = False\n"
            config += f"{split}.split_strategy = {split}\n"
        (audio_dir / "exp.ini").write_text(f"{config}[EXPORT]\n{export}\n")
        monkeypatch.setattr("sys.argv", ["export"])
        main()
        return pd.read_csv(audio_dir / folder / "export.csv")

    @pytest.mark.parametrize(
        "option, folder",
        [
            ("target_root = ./new/", "new"),
            ("root = ./old/", "old"),
            ("root = ./old/\ntarget_root = ./new/", "new"),
            ("", "exported_data"),
        ],
    )
    def test_folder_and_default_orig_root(self, audio_dir, monkeypatch, option, folder):
        df = self._run(audio_dir, monkeypatch, option, folder)
        # the common folder of all files is used if there is no orig_root
        assert os.path.isfile(audio_dir / folder / "data/a/1.wav")
        # all splits are exported, with their labels
        assert dict(df["split"].value_counts()) == {"train": 2, "dev": 2, "test": 2}
        assert set(df["label"]) == {"x", "y"}
