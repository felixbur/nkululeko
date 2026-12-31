"""Tests for cutting long segments, with fake speech detection models."""

import importlib
import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import audformat
import pandas as pd
import pytest

from nkululeko.segmenting.split import speech_in_sample, split_segment
from nkululeko.utils.pyannote_compat import load_pipeline, speaker_turns


@pytest.mark.parametrize(
    "segment, expected",
    [
        ((0, 25), [(0, 10), (10, 20), (20, 25)]),
        # a rest shorter than min_length is added to the part before
        ((0, 21), [(0, 10), (10, 21)]),
        ((0, 11), [(0, 11)]),
        ((0, 22), [(0, 10), (10, 20), (20, 22)]),
        ((5, 25), [(5, 15), (15, 25)]),
        ((0, 10), [(0, 10)]),
        # short segments are kept if they were not cut
        ((30, 31), [(30, 31)]),
    ],
)
def test_split_segment(segment, expected):
    assert split_segment(*segment, min_length=2, max_length=10) == expected


SPEECH = [(0, 25), (30, 31)]
CUT = [(0, 10), (10, 20), (20, 25), (30, 31)]


def seconds(index):
    return [(s.total_seconds(), e.total_seconds()) for _, s, e in index]


def import_fresh(name, monkeypatch):
    # remove it afterwards, so that no other test gets the fake model
    monkeypatch.setitem(sys.modules, name, None)
    del sys.modules[name]
    return importlib.import_module(name)


def test_silero_keeps_all_speech(monkeypatch):
    """GH bagustris/nkululeko#89: the rest and short segments were lost."""

    def timestamps(*args, **kwargs):
        return [{"start": s * 16000, "end": e * 16000} for s, e in SPEECH]

    utils = (timestamps, None, MagicMock(), None, None)
    with patch("torch.hub.load", return_value=(None, utils)):
        module = import_fresh("nkululeko.segmenting.seg_silero", monkeypatch)
    segmenter = module.Silero_segmenter(not_testing=False)
    assert seconds(segmenter.get_segmentation(("a.wav",), 2, 10)) == CUT


def test_silero_with_several_samples_per_file(monkeypatch):
    """GH bagustris/nkululeko#92: all speech of the file was used for each sample."""

    def timestamps(*args, **kwargs):
        return [{"start": s * 16000, "end": e * 16000} for s, e in SPEECH]

    utils = (timestamps, None, MagicMock(), None, None)
    with patch("torch.hub.load", return_value=(None, utils)):
        module = import_fresh("nkululeko.segmenting.seg_silero", monkeypatch)
    index = audformat.segmented_index(["a.wav"] * 3, [0, 20, 26], [20, 26, 29])
    df = pd.DataFrame({"emotion": ["happy", "angry", "sad"]}, index=index)
    result = module.Silero_segmenter(not_testing=False).segment_dataframe(df)
    assert seconds(result.index) == [(0, 20), (20, 25)]
    assert list(result["emotion"]) == ["happy", "angry"]


def test_speech_in_sample():
    sample = ("a.wav", timedelta(seconds=5), timedelta(seconds=30))
    assert speech_in_sample(0, 40, sample) == [(5, 30)]
    assert speech_in_sample(0, 40, sample, 2, 20) == [(5, 25), (25, 30)]
    assert speech_in_sample(0, 5, sample) == []
    assert speech_in_sample(0, 40, ("a.wav", timedelta(0), pd.NaT)) == [(0, 40)]


class Annotation:
    def __init__(self, turns):
        self.turns = turns

    def itertracks(self, yield_label):
        return [
            (SimpleNamespace(start=s, end=e), None, f"s{i}")
            for i, (s, e) in enumerate(self.turns)
        ]


@pytest.fixture
def pyannote(monkeypatch, tmp_path):
    """The segmenter with a fake pipeline that finds SPEECH in all files."""
    pipeline = MagicMock(
        side_effect=lambda file: SimpleNamespace(speaker_diarization=Annotation(SPEECH))
    )
    audio = MagicMock()
    audio.Pipeline.from_pretrained.return_value = pipeline
    monkeypatch.setitem(sys.modules, "pyannote", MagicMock(audio=audio))
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    module = import_fresh("nkululeko.segmenting.seg_pyannote", monkeypatch)
    options = {"hf_token": "x"}
    util = MagicMock()
    util.config_val.side_effect = lambda section, key, default: options.get(
        key, default
    )
    util.get_path.return_value = str(tmp_path)
    monkeypatch.setattr(module, "Util", lambda *args: util)
    return SimpleNamespace(
        segmenter=module.Pyannote_segmenter(), options=options, pipeline=pipeline
    )


def samples(files, **columns):
    index = audformat.segmented_index(files, [0] * len(files), [40] * len(files))
    return pd.DataFrame(columns, index=index)


def test_pyannote_keeps_all_speech(pyannote):
    """GH bagustris/nkululeko#89, also with a result from the cache."""
    df = samples(["a.wav"], emotion=["happy"])
    segment = pyannote.segmenter.segment_dataframe
    assert seconds(segment(df).index) == SPEECH
    pyannote.options["max_length"] = "10"
    result = segment(df)
    assert seconds(result.index) == CUT
    assert list(result["speaker"]) == ["s0", "s0", "s0", "s1"]
    pyannote.options["max_length"] = "20"
    assert seconds(segment(df).index) == [(0, 20), (20, 25), (30, 31)]
    assert pyannote.pipeline.call_count == 1


def test_pyannote_files_with_the_same_name(pyannote):
    """GH bagustris/nkululeko#90: b/1.wav got the segments of a/1.wav."""
    df = samples(["a/1.wav", "b/1.wav"], emotion=["happy", "angry"])
    result = pyannote.segmenter.segment_dataframe(df)
    files = list(result.index.get_level_values("file"))
    assert files == ["a/1.wav"] * 2 + ["b/1.wav"] * 2
    assert list(result["emotion"]) == ["happy"] * 2 + ["angry"] * 2


def test_pyannote_cache_has_no_labels(pyannote):
    segment = pyannote.segmenter.segment_dataframe
    segment(samples(["a.wav"], emotion=["angry"]))
    result = segment(samples(["a.wav"], emotion=["happy"]))
    assert list(result["emotion"]) == ["happy"] * 2


def test_pyannote_versions():
    class Version3:
        @classmethod
        def from_pretrained(cls, checkpoint_path, use_auth_token=None):
            return checkpoint_path, use_auth_token

    class Version4:
        @classmethod
        def from_pretrained(cls, checkpoint, token=None):
            return checkpoint, token

    for version in (Version3, Version4):
        assert load_pipeline(version, "name", "x") == ("name", "x")
    turns = [(0, 25, "s0"), (30, 31, "s1")]
    annotation = Annotation(SPEECH)
    assert speaker_turns(annotation) == turns
    assert speaker_turns(SimpleNamespace(speaker_diarization=annotation)) == turns
