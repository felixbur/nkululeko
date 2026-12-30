"""Tests for random splicing."""

from unittest.mock import MagicMock

import audformat
import audiofile
import numpy as np
import pandas as pd

from nkululeko.augmenting import randomsplicer


def test_files_with_the_same_name(tmp_path, monkeypatch):
    """s2/angry/1.wav replaced the result of s1/angry/1.wav."""
    files = [str(tmp_path / speaker / "angry" / "1.wav") for speaker in ("s1", "s2")]
    for file, value in zip(files, (0.1, 0.2)):
        (tmp_path / file).parent.mkdir(parents=True)
        audiofile.write(file, np.full(1600, value, "float32"), 16000)
    util = MagicMock()
    util.config_val.side_effect = lambda section, key, default: default
    util.get_path.return_value = f"{tmp_path}/store/"
    monkeypatch.setattr(randomsplicer, "Util", lambda *args: util)
    monkeypatch.setattr(
        randomsplicer.rsp, "random_splicing", lambda signal, *args, **kwargs: signal
    )
    index = audformat.segmented_index(files, [0, 0], [0.1, 0.1])
    df = pd.DataFrame({"speaker": ["s1", "s2"]}, index=index)
    result = randomsplicer.Randomsplicer(df).run("all")
    values = [
        round(float(audiofile.read(file)[0].mean()), 2)
        for file in result.index.get_level_values("file")
    ]
    assert values == [0.1, 0.2]
