"""The caches for transcriptions and translations."""

import sys
from unittest.mock import MagicMock, patch

import audformat
import audiofile
import numpy as np
import pandas as pd
import pytest

from nkululeko.utils.util import Util


@pytest.fixture
def util(tmp_path):
    util = Util(has_config=False)
    util.get_path = lambda name: str(tmp_path / name)
    return util


def test_transcriptions(util, tmp_path):
    """Files with the same name, and new segments, got other transcriptions."""
    from nkululeko.autopredict import whisper_transcriber

    files = [str(tmp_path / folder / "1.wav") for folder in ("a", "b")]
    for file, seconds in zip(files, (2, 4)):
        (tmp_path / file).parent.mkdir()
        audiofile.write(file, np.zeros(seconds * 1000, "float32"), 1000)

    calls = []

    def transcribe_array(signal, sampling_rate):
        calls.append(signal.shape[-1])
        return str(signal.shape[-1])

    def transcribe(starts, ends, **kwargs):
        with patch.object(whisper_transcriber, "whisper", MagicMock()):
            transcriber = whisper_transcriber.Transcriber(util=util, **kwargs)
        transcriber.transcribe_array = transcribe_array
        index = audformat.segmented_index(files, starts, ends)
        return list(transcriber.transcribe_index(index)["text"])

    assert transcribe([0, 0], [2, 4]) == ["2000", "4000"]
    assert transcribe([0, 0], [2, 4]) == ["2000", "4000"]
    assert calls == [2000, 4000]  # the second time from the cache
    assert transcribe([0, 1], [1, 4]) == ["1000", "3000"]
    assert len(calls) == 4
    transcribe([0, 1], [1, 4], language="de")
    assert len(calls) == 6


def test_translations(util, monkeypatch):
    """Files with the same name, and new texts, got other translations."""
    monkeypatch.setitem(sys.modules, "googletrans", MagicMock())
    from nkululeko.autopredict.google_translator import GoogleTranslator

    translator = GoogleTranslator(language="de", util=util)
    calls = []

    async def translate_texts(texts):
        calls.extend(texts)
        return [f"{text}!" for text in texts]

    translator.translate_texts = translate_texts

    def translate(file, text):
        index = audformat.segmented_index([file], [0], [2])
        df = translator.translate_index(pd.DataFrame({"text": [text]}, index=index))
        return df["de"].iloc[0]

    assert translate("a/1.wav", "A") == "A!"
    assert translate("a/1.wav", "A") == "A!"
    assert calls == ["A"]  # the second time from the cache
    assert translate("b/1.wav", "B") == "B!"
    assert translate("a/1.wav", "C") == "C!"


def test_transcription_keeps_files_of_the_user(tmp_path, monkeypatch):
    """GH bagustris/nkululeko#96: temp.wav in the current folder was replaced."""
    from nkululeko.autopredict import whisper_transcriber

    monkeypatch.chdir(tmp_path)
    (tmp_path / "temp.wav").write_text("my file")
    with patch.object(whisper_transcriber, "whisper", MagicMock()):
        transcriber = whisper_transcriber.Transcriber()
    transcriber.transcribe_file = lambda path: audiofile.duration(path)
    assert transcriber.transcribe_array(np.zeros(2000, "float32"), 1000) == 2
    assert (tmp_path / "temp.wav").read_text() == "my file"
