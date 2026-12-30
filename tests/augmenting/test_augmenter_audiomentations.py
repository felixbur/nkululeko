"""Unit tests for AugmenterAudiomentations (nkululeko/augmenting/augmenter_audiomentations.py).

Regression: augment() iterated every *row's* file index value, so a
segmented dataframe (multiple (start, end) rows per file) redundantly
re-ran the randomized augmentation pipeline once per segment, with
whichever run happened last mapped to every segment of that file. Also,
the output path was built from a hardcoded '/' split rather than os.path,
which isn't portable to Windows paths.
"""

import configparser
import os

import audiofile
import audiomentations
import numpy as np
import pandas as pd
import pytest

import nkululeko.glob_conf as glob_conf
from nkululeko.augmenting.augmenter_audiomentations import (
    AugmenterAudiomentations,
    build_augmentation,
)
from nkululeko.utils.errors import NkululukoError


@pytest.fixture(autouse=True)
def setup_glob_conf(tmp_path):
    config = configparser.ConfigParser()
    config["EXP"] = {"type": "classification", "name": "testexp", "root": str(tmp_path)}
    config["DATA"] = {"target": "emotion", "databases": "['emodb']"}
    config["MODEL"] = {"type": "xgb"}
    config["FEATS"] = {"type": "['os']"}
    glob_conf.config = config
    yield
    glob_conf.config = None


def _make_wav(path, sr=16000, duration=1.0, freq=440.0):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = 0.1 * np.sin(2 * np.pi * freq * t).astype(np.float32)
    audiofile.write(str(path), signal=signal, sampling_rate=sr)


def _make_df(files):
    starts = [pd.Timedelta(0)] * len(files)
    ends = [pd.Timedelta(seconds=1)] * len(files)
    idx = pd.MultiIndex.from_arrays(
        [files, starts, ends], names=["file", "start", "end"]
    )
    return pd.DataFrame({"label": range(len(files))}, index=idx)


def _make_segmented_df(files, starts, ends):
    idx = pd.MultiIndex.from_arrays(
        [files, starts, ends], names=["file", "start", "end"]
    )
    return pd.DataFrame({"label": range(len(files))}, index=idx)


class TestAugmenterAudiomentationsAugment:
    def test_same_file_augmented_once_across_multiple_segments(self, tmp_path):
        wav_dir = tmp_path / "audio"
        wav_dir.mkdir()
        wav_path = wav_dir / "f0.wav"
        _make_wav(wav_path)
        df = _make_segmented_df(
            [str(wav_path)] * 3,
            [pd.Timedelta(0), pd.Timedelta(seconds=1), pd.Timedelta(seconds=2)],
            [
                pd.Timedelta(seconds=1),
                pd.Timedelta(seconds=2),
                pd.Timedelta(seconds=3),
            ],
        )
        augmenter = AugmenterAudiomentations(df)
        call_count = {"n": 0}
        original_call = augmenter.audioment

        def counting_call(samples, sample_rate):
            call_count["n"] += 1
            return original_call(samples=samples, sample_rate=sample_rate)

        augmenter.audioment = counting_call

        df_ret = augmenter.augment("all")

        assert call_count["n"] == 1
        assert len(df_ret) == 3
        assert len(set(df_ret.index.get_level_values(0))) == 1

    def test_same_subfolder_and_filename_in_different_datasets_dont_collide(
        self, tmp_path
    ):
        dataset_a = tmp_path / "dataset_a" / "wav"
        dataset_b = tmp_path / "dataset_b" / "wav"
        dataset_a.mkdir(parents=True)
        dataset_b.mkdir(parents=True)
        path_a = dataset_a / "f0.wav"
        path_b = dataset_b / "f0.wav"
        _make_wav(path_a, freq=200.0)
        _make_wav(path_b, freq=800.0)

        augmenter = AugmenterAudiomentations(_make_df([str(path_a), str(path_b)]))
        df_ret = augmenter.augment("all")

        new_files = list(df_ret.index.get_level_values(0))
        assert len(set(new_files)) == 2


class TestBuildAugmentation:
    """[AUGMENT] augmentations used to be run with eval()."""

    def test_builds_the_chain_of_the_example(self):
        config = configparser.ConfigParser()
        config.read(
            os.path.join(
                os.path.dirname(__file__), "../../examples/emodb_aug_train.ini"
            )
        )

        chain = build_augmentation(config["AUGMENT"]["augmentations"])

        assert isinstance(chain, audiomentations.Compose)
        noise, shift, band_pass = chain.transforms
        assert isinstance(noise, audiomentations.AddGaussianNoise)
        assert noise.max_amplitude == 0.05
        assert isinstance(shift, audiomentations.Shift)
        assert shift.p == 0.5
        assert isinstance(band_pass, audiomentations.BandPassFilter)

    def test_builds_the_default_chain(self):
        chain = AugmenterAudiomentations(_make_df(["f.wav"])).audioment
        assert len(chain.transforms) == 5

    def test_keeps_nested_chains_and_negative_numbers(self):
        chain = build_augmentation(
            "OneOf([Gain(min_gain_db=-12.0, max_gain_db=-3), Compose([Shift()])])"
        )
        assert chain.transforms[0].min_gain_db == -12.0
        assert isinstance(chain.transforms[1], audiomentations.Compose)

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('touch {marker}')",
            "Compose([Shift(p=open('{marker}', 'w').write('x'))])",
            "Compose([open('{marker}', 'w')])",
            "Compose([Shift(**dict(p=1))])",
            "Compose([Shift(p=0.5)",
            "Compose([NoSuchTransform()])",
            "core.composition.Compose([])",
            "Shift",
        ],
    )
    def test_rejects_everything_else(self, tmp_path, expression):
        marker = tmp_path / "executed"
        glob_conf.config["AUGMENT"] = {
            "augmentations": expression.replace("{marker}", str(marker))
        }
        with pytest.raises(NkululukoError, match="augmentations"):
            AugmenterAudiomentations(_make_df(["f.wav"]))
        assert not marker.exists()
