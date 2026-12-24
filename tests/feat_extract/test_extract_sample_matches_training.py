"""predict must compute the same features for a file as the training."""

import configparser
import os

import audiofile
import numpy as np
import pandas as pd
import pytest

from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.feat_extract.feats_audio import read_audio, to_mono
from nkululeko.predict import _get_feature_extractor
from nkululeko.utils.util import Util

AUDIO = os.path.abspath("data/test/audio/03a01Fa.wav")  # 16 kHz, mono
TYPES = {
    "lfcc": "torchaudio",
    "cqcc": "librosa",
    "sptk": "diffsptk",
    "praat": "parselmouth",
    "voicesauce": "parselmouth",
}


@pytest.fixture
def context(tmp_path):
    config = configparser.ConfigParser()
    config.read_dict(
        {
            "EXP": {"root": str(tmp_path), "name": "exp"},
            "DATA": {"databases": "['db']"},
            "FEATS": {},
            "MODEL": {"device": "cpu"},
        }
    )
    context = ExperimentContext(config=config, module="test")
    with use_context(context):
        yield context


def _write(path, sampling_rate, stereo=False):
    """Write the test audio with another sampling rate, optionally in stereo."""
    signal, original_rate = audiofile.read(AUDIO, always_2d=True)
    signal = to_mono(signal, original_rate, sampling_rate)
    if stereo:
        signal = np.vstack([signal, 0.5 * signal])
    audiofile.write(str(path), signal, sampling_rate, bit_depth=32)
    return str(path)


def _training_features(name, files, context):
    """Extract features as in the training, from the files of a database."""
    index = pd.MultiIndex.from_tuples(
        [(f, pd.Timedelta(0), pd.Timedelta(audiofile.duration(f), "s")) for f in files],
        names=["file", "start", "end"],
    )
    extractor = _get_feature_extractor(name, Util("test", context=context))
    extractor.data_df = pd.DataFrame(index=index)
    extractor.extract()
    return extractor.df


@pytest.mark.parametrize("sampling_rate, stereo", [(16000, False), (44100, True)])
@pytest.mark.parametrize("name", TYPES)
def test_same_features(tmp_path, monkeypatch, context, name, sampling_rate, stereo):
    pytest.importorskip(TYPES[name])
    file = _write(tmp_path / "audio.wav", sampling_rate, stereo)
    expected = _training_features(name, [file], context)

    folder = tmp_path / "folder"
    folder.mkdir()
    monkeypatch.chdir(folder)
    extractor = _get_feature_extractor(name, Util("test", context=context))
    signal, sr = audiofile.read(file, always_2d=True)
    features = np.asarray(extractor.extract_sample(signal, sr))

    assert features.size == expected.shape[1] > 1
    np.testing.assert_allclose(features.ravel(), expected.to_numpy()[0], rtol=1e-5)
    # no temporary files are left behind
    assert os.listdir(folder) == []


@pytest.mark.parametrize("name", ["lfcc", "cqcc", "sptk"])
def test_sampling_rate_of_the_file(tmp_path, context, name):
    """The features must not depend on the sampling rate of the file (#532)."""
    pytest.importorskip(TYPES[name])
    files = [_write(tmp_path / f"{rate}.wav", rate) for rate in (16000, 48000)]
    low, high = _training_features(name, files, context).to_numpy()
    # not equal, because resampling changes the highest frequencies a bit;
    # without resampling the difference is more than 30 %
    assert np.linalg.norm(low - high) < 0.1 * np.linalg.norm(low)


def test_read_audio_resamples_a_segment(tmp_path):
    file = _write(tmp_path / "audio.wav", 48000, stereo=True)
    signal, sample_rate = read_audio(file, sample_rate=8000, offset=0.5, duration=1)
    assert signal.shape == (1, 8000)
    assert signal.dtype == np.float32
    assert sample_rate == 8000


def test_to_mono_keeps_a_matching_signal():
    signal = np.arange(5, dtype=np.float32)
    np.testing.assert_array_equal(to_mono(signal, 16000, 16000), signal[None, :])


def test_praat_sample_without_voice(context):
    """Files without jitter and shimmer values also get features."""
    pytest.importorskip("parselmouth")
    extractor = _get_feature_extractor("praat", Util("test", context=context))
    noise = np.random.default_rng(0).normal(0, 1e-4, (1, 8000)).astype(np.float32)
    features = extractor.extract_sample(noise, 16000)
    assert features.shape == (1, 45)
    assert np.isfinite(features).all()


def test_praat_uses_a_file_of_its_own_for_each_sample(monkeypatch, context):
    """Parallel processes in one folder must not share the file (#519)."""
    pytest.importorskip("parselmouth")
    from nkululeko.feat_extract import feats_praat_core

    seen = []
    compute_features = feats_praat_core.compute_features

    def spy(index):
        seen.append(index.get_level_values("file")[0])
        assert os.path.isfile(seen[-1])
        if len(seen) > 2:
            raise RuntimeError("extraction failed")
        return compute_features(index)

    monkeypatch.setattr(feats_praat_core, "compute_features", spy)
    extractor = _get_feature_extractor("praat", Util("test", context=context))
    signal, sr = audiofile.read(AUDIO, always_2d=True)
    for _ in range(2):
        extractor.extract_sample(signal, sr)
    with pytest.raises(RuntimeError):
        extractor.extract_sample(signal, sr)
    assert len(set(seen)) == 3
    assert not any(os.path.exists(file) for file in seen)
