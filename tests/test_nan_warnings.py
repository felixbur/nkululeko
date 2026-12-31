"""Replacing missing values must not be silent (issue #35)."""

import importlib
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.feat_extract.feats_cqcc import CqccSet
from nkululeko.feat_extract.feats_lfcc import LfccSet
from nkululeko.feat_extract.feats_sptk import SptkSet
from nkululeko.utils.util import Util


def _context(**feats):
    return ExperimentContext(
        config={"DATA": {"databases": "['test_db']"}, "FEATS": feats}
    )


@pytest.mark.parametrize(
    "module, class_name, column",
    [
        ("ap_mos", "MOSPredictor", "mos"),
        ("ap_pesq", "PESQPredictor", "pesq"),
        ("ap_sdr", "SDRPredictor", "sdr"),
        ("ap_snr", "SNRPredictor", "snr"),
        ("ap_stoi", "STOIPredictor", "stoi"),
    ],
)
def test_predictors_warn(module, class_name, column):
    module = importlib.import_module(f"nkululeko.autopredict.{module}")
    with (
        patch.object(module, "FeatureExtractor") as extractor,
        use_context(_context()),
    ):
        extractor.return_value.extract.return_value = pd.DataFrame(
            {column: [15.5, np.nan, np.inf, -np.inf]}
        )
        predictor = getattr(module, class_name)(pd.DataFrame({"dummy": range(4)}))
        with patch.object(predictor.util, "warn") as warn:
            result = predictor.predict("train")

    assert result[f"{column}_pred"].tolist() == [15.5, 0, 0, 0]
    assert "3 NaN values (75.0% of data)" in warn.call_args[0][0]


@pytest.mark.parametrize(
    "feature_set, name", [(CqccSet, "cqcc"), (LfccSet, "lfcc"), (SptkSet, "sptk")]
)
@pytest.mark.parametrize(
    "config, expected",
    [({}, [1.0, 3.0, 2.0]), ({"nan_strategy": "zero"}, [1.0, 3.0, 0.0])],
)
def test_feature_types_warn(feature_set, name, config, expected):
    """They fill with the mean, unless [FEATS] nan_strategy is set."""
    features = feature_set.__new__(feature_set)
    with use_context(_context(**config)):
        features.util = Util("test")
    features.feats_type = name
    with patch.object(features.util, "warn") as warn:
        filled = features._fill_nan(
            pd.DataFrame({"a": [1.0, 3.0, np.nan], "b": [np.nan] * 3})
        )

    assert filled["a"].tolist() == expected
    assert filled["b"].tolist() == [0.0] * 3
    assert f"{name} features: replacing 4 NaN values" in warn.call_args[0][0]


@pytest.mark.parametrize("name", ["cqcc", "lfcc"])
def test_extracted_series_goes_through_fill_nan(name, tmp_path):
    module = importlib.import_module(f"nkululeko.feat_extract.feats_{name}")
    feature_set = getattr(module, f"{name.capitalize()}Set")
    index = pd.Index(["a.wav", "b.wav"])
    with use_context(_context()):
        features = feature_set("test", pd.DataFrame(index=index), name)
    rows = iter([{"f": 1.0}, {"f": np.nan}])
    features.extractor = Mock()
    features.extractor.extract = lambda *args, **kwargs: next(rows)
    with (
        patch.object(module, "read_indexed_audio", return_value=(np.ones((1, 9)), 1)),
        patch.object(features.util, "warn") as warn,
    ):
        df = features._extract_index(index)

    assert df["f"].tolist() == [1.0, 1.0]
    assert "NaN" in warn.call_args[0][0]
