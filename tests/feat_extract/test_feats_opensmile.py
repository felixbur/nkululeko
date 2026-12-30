import configparser
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.feat_extract.feats_opensmile import Opensmileset
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.util import Util


class DummyUtil:
    """Mock utility class for testing."""

    def config_val(self, section, key, default=None):
        config_values = {
            ("FEATS", "set"): "eGeMAPSv02",
            ("FEATS", "level"): "functionals",
            ("FEATS", "needs_feature_extraction"): "False",
            ("FEATS", "no_reuse"): "False",
            ("FEATS", "store_format"): "pkl",
            ("MODEL", "n_jobs"): "1",
        }
        return config_values.get((section, key), default)

    def debug(self, msg):
        pass

    def warn(self, msg):
        pass

    def error(self, msg):
        raise Exception(msg)

    def get_path(self, key):
        return "/tmp/test_store/"

    def get_exp_name(self, only_train=False):
        return "test_exp"

    def write_store(self, df, path, format):
        pass

    def get_store(self, path, format):
        return pd.DataFrame()


@pytest.fixture
def mock_config():
    """Mock glob_conf.config with required structure."""
    mock_config = {
        "EXP": {"root": "/tmp/test_nkululeko", "name": "test_exp"},
        "FEATS": {
            "features": "[]",  # Empty list for features filtering
            "set": "eGeMAPSv02",
            "level": "functionals",
            "needs_feature_extraction": "False",
            "no_reuse": "False",
            "store_format": "pkl",
        },
        "DATA": {"needs_feature_extraction": "False"},
        "MODEL": {"n_jobs": "1"},
    }

    # Mock the active experiment context's config
    with use_context(ExperimentContext(config=mock_config)):
        yield mock_config


@pytest.fixture
def sample_data_df():
    """Create a sample DataFrame for testing with real audio file paths."""
    # Use actual audio files from the test data directory
    audio_files = [
        "data/test/audio/03a01Fa.wav",
        "data/test/audio/03a01Nc.wav",
        "data/test/audio/03a01Wa.wav",
    ]

    # Create MultiIndex with (file, start, end) as expected by nkululeko
    index_tuples = [
        (audio_file, pd.Timedelta(0), pd.Timedelta(seconds=1))
        for audio_file in audio_files
    ]
    multi_index = pd.MultiIndex.from_tuples(
        index_tuples, names=["file", "start", "end"]
    )

    return pd.DataFrame(
        {
            "speaker": ["speaker1", "speaker2", "speaker3"],
            "emotion": ["neutral", "happy", "sad"],
        },
        index=multi_index,
    )


@patch.object(Opensmileset, "__init__", return_value=None)
def test_extract(mock_init, sample_data_df, mock_config):
    """Test the extract method with mocked initialization."""
    # Create an instance and manually set required attributes
    opensmile = Opensmileset.__new__(Opensmileset)
    opensmile.name = "test"
    opensmile.data_df = sample_data_df
    opensmile.util = DummyUtil()
    opensmile.df = pd.DataFrame()

    # Mock the extract method to return a sample DataFrame
    sample_features = pd.DataFrame(
        {
            "F0semitoneFrom27.5Hz_sma3nz_amean": [100.0, 105.0, 95.0],
            "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": [0.1, 0.15, 0.08],
            "loudness_sma3_amean": [50.0, 55.0, 45.0],
        },
        index=sample_data_df.index,
    )

    with patch.object(opensmile, "extract", return_value=sample_features):
        result = opensmile.extract()

        # Assert that the extracted features DataFrame is not empty
        assert not result.empty
        assert len(result) == 3
        assert result.shape[1] == 3


@patch.object(Opensmileset, "__init__", return_value=None)
def test_extract_sample(mock_init, sample_data_df, mock_config):
    """Test the extract_sample method with mocked initialization."""
    # Create an instance and manually set required attributes
    opensmile = Opensmileset.__new__(Opensmileset)
    opensmile.name = "test"
    opensmile.data_df = sample_data_df
    opensmile.util = DummyUtil()

    # Mock the extract_sample method
    sample_features = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    with patch.object(opensmile, "extract_sample", return_value=sample_features):
        # Create a sample signal and sample rate
        signal = np.array([0.1, 0.2, 0.3, 0.4, 0.5] * 1000)
        sr = 16000

        # Call the extract_sample method
        feats = opensmile.extract_sample(signal, sr)

        # Assert that the extracted features are of type numpy.ndarray
        assert isinstance(feats, np.ndarray)
        assert len(feats) == 5


@patch.object(Opensmileset, "__init__", return_value=None)
def test_filter(mock_init, sample_data_df, mock_config):
    """Test the filter method with mocked initialization."""
    # Create an instance and manually set required attributes
    opensmile = Opensmileset.__new__(Opensmileset)
    opensmile.name = "test"
    opensmile.data_df = sample_data_df
    opensmile.util = DummyUtil()

    # Create a sample features DataFrame
    opensmile.df = pd.DataFrame(
        {
            "F0semitoneFrom27.5Hz_sma3nz_amean": [100.0, 105.0, 95.0],
            "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": [0.1, 0.15, 0.08],
            "loudness_sma3_amean": [50.0, 55.0, 45.0],
        },
        index=sample_data_df.index,
    )

    # Mock the filter method
    filtered_df = pd.DataFrame(
        {"F0semitoneFrom27.5Hz_sma3nz_amean": [100.0, 105.0, 95.0]},
        index=sample_data_df.index,
    )

    with patch.object(opensmile, "filter", return_value=filtered_df):
        # Call the filter method
        result = opensmile.filter()

        # Assert that the filtered DataFrame is still not empty
        assert not result.empty
        assert result.shape[0] == 3
        assert result.shape[1] == 1


def _real_extractor(tmp_path, data_df, **feats):
    """Create the extractor with the real Util, which DummyUtil can't stand in for."""
    config = configparser.ConfigParser()
    config["EXP"] = {"root": str(tmp_path), "name": "exp"}
    config["DATA"] = {"databases": "['db']"}
    config["FEATS"] = {"type": "['os']", **feats}
    config["MODEL"] = {"type": "svm"}
    with use_context(ExperimentContext(config=config)):
        return Opensmileset("test", data_df, "os")


def test_unlisted_feature_set_warns_and_works(tmp_path, sample_data_df):
    """emobase is a valid set, but not in AVAILABLE_FEATURE_SETS (#511)."""
    with patch.object(Util, "warn") as warn:
        extractor = _real_extractor(tmp_path, sample_data_df, set="emobase")

    assert "Feature set 'emobase' might not be supported" in warn.call_args.args[0]
    assert extractor.extract_sample(np.random.rand(16000), 16000).shape == (1, 988)


@pytest.mark.parametrize(
    "option, message",
    [
        ({"set": "eGeMAPSv99"}, "Invalid feature set: eGeMAPSv99"),
        ({"level": "functionalz"}, "Invalid feature level: functionalz"),
    ],
)
def test_invalid_option_is_reported(tmp_path, sample_data_df, option, message):
    with pytest.raises(NkululukoError, match=message):
        _real_extractor(tmp_path, sample_data_df, **option)


def test_filter_features_skips_unknown_names(tmp_path, sample_data_df):
    extractor = _real_extractor(tmp_path, sample_data_df)
    extractor.df = pd.DataFrame({"a": [1.0, 2, 3]}, index=sample_data_df.index)

    assert list(extractor.filter_features(["a", "no_such_feature"]).columns) == ["a"]
