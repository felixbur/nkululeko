"""Speaker prediction with a fake pyannote pipeline, so that it runs without the package."""

import importlib
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import audformat
import audiofile
import numpy as np
import pandas as pd
import pytest

from nkululeko.utils.util import Util


class Annotation:
    def __init__(self, turns):
        self.turns = turns

    def itertracks(self, yield_label):
        return self.turns


def find_speakers(file):
    """The value of the audio samples is the number of the speaker, 0 is silence."""
    signal, rate = audiofile.read(file)
    values = np.round(signal * 10).astype(int)
    starts = [0, *(np.flatnonzero(np.diff(values)) + 1)]
    ends = [*starts[1:], len(values)]
    return Annotation(
        [
            (SimpleNamespace(start=s / rate, end=e / rate), None, f"s{values[s]}")
            for s, e in zip(starts, ends)
            if values[s]
        ]
    )


@pytest.fixture
def predict(monkeypatch, tmp_path):
    pipeline = MagicMock(side_effect=find_speakers)
    audio = MagicMock()
    audio.Pipeline.from_pretrained.return_value = pipeline
    monkeypatch.setitem(sys.modules, "pyannote", MagicMock(audio=audio))
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    # import it with the fake package, and remove it afterwards
    name = "nkululeko.autopredict.ap_sid"
    monkeypatch.setitem(sys.modules, name, None)
    del sys.modules[name]
    ap_sid = importlib.import_module(name)

    def make_util(*args):
        util = Util(has_config=False)
        util.config_val = lambda section, key, default: default or "x"
        util.get_path = lambda name: f"{tmp_path}/"
        return util

    monkeypatch.setattr(ap_sid, "Util", make_util)
    monkeypatch.chdir(tmp_path)
    audiofile.write("a.wav", np.repeat([0.1, 0.2, 0.3], 4000).astype("float32"), 1000)
    audiofile.write("b.wav", np.repeat([0, 0.4], [3000, 2000]).astype("float32"), 1000)
    audiofile.write("c.wav", np.zeros(1000, "float32"), 1000)

    def run(*samples):
        df = pd.DataFrame(index=audformat.segmented_index(*zip(*samples)))
        return list(ap_sid.SIDPredictor(df).predict("all")["speaker"])

    run.pipeline = pipeline
    return run


def test_speakers_of_segments(predict):
    """GH bagustris/nkululeko#94: the start of the segments was counted twice."""
    samples = [("a.wav", 0, 4), ("a.wav", 4, 8), ("a.wav", 8, 12)]
    assert predict(*samples) == ["s1", "s2", "s3"]
    # other samples don't get the stored result
    assert predict(samples[2], samples[1]) == ["s3", "s2"]
    assert predict.pipeline.call_count == 2
    # the same samples do
    assert predict(*samples) == ["s1", "s2", "s3"]
    assert predict.pipeline.call_count == 2
    # no temporary files are left in the current folder
    assert [f for f in os.listdir() if f.endswith(".wav") and len(f) > 5] == []


def test_silence_at_the_start(predict):
    assert predict(("b.wav", 0, 5)) == ["s4"]


def test_no_speech(predict):
    from nkululeko.utils.errors import NkululukoError

    with pytest.raises(NkululukoError, match="no speech found"):
        predict(("c.wav", 0, 1))
