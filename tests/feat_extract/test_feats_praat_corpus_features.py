"""JitterPCA, ShimmerPCA and pF depend on the other files (#535)."""

import configparser
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("parselmouth")

from nkululeko.experiment import Experiment
from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.feat_extract import feats_praat_core
from nkululeko.feat_extract.feats_praat import PraatSet
from nkululeko.feat_extract.feats_praat_core import CORPUS_FEATURES, run_pca
from nkululeko.utils.util import Util

MEASURES = (
    "localJitter localabsoluteJitter rapJitter ppq5Jitter ddpJitter localShimmer "
    "localdbShimmer apq3Shimmer apq5Shimmer apq11Shimmer ddaShimmer"
).split()


def _context(tmp_path, **feats):
    config = configparser.ConfigParser()
    config.read_dict(
        {
            "EXP": {"root": str(tmp_path), "name": "exp"},
            "DATA": {"databases": "['db']"},
            "FEATS": {"type": "['praat']", **feats},
        }
    )
    return ExperimentContext(config=config, module="test")


def _features(n=6):
    """Raw praat features of some files."""
    rng = np.random.default_rng(0)
    columns = MEASURES + [f"f{i}_median" for i in range(1, 5)]
    return pd.DataFrame(rng.uniform(1, 2, (n, len(columns))), columns=columns)


@pytest.fixture
def extract(tmp_path, monkeypatch):
    """Extract the features of six files with the given [FEATS] options."""
    calls = []

    def compute_features(index):
        calls.append(len(index))
        return feats_praat_core.add_derived_features(_features(len(index)))

    monkeypatch.setattr(feats_praat_core, "compute_features", compute_features)
    index = pd.Index([f"{i}.wav" for i in range(6)], name="file")

    def _extract(**feats):
        context = _context(tmp_path, **feats)
        with use_context(context):
            extractor = PraatSet("db", pd.DataFrame(index=index), "praat")
            extractor.util = Util("test", context=context)
            extractor.extract()
        return [n for n in CORPUS_FEATURES if n in extractor.df], len(calls)

    return _extract


@pytest.mark.parametrize(
    "feats, expected",
    [
        ({}, []),
        ({"praat.corpus_features": "False"}, []),
        ({"praat.corpus_features": "True"}, CORPUS_FEATURES),
        ({"features": "['f1_median', 'pF']"}, ["pF"]),
        ({"features": '["ShimmerPCA"]'}, ["ShimmerPCA"]),
        ({"praat.features": "['pF']"}, ["pF"]),
    ],
)
def test_corpus_features(extract, feats, expected):
    assert extract(**feats)[0] == expected


def test_option_needs_no_new_extraction(extract):
    """Stored files, also those of older versions, can be used again."""
    assert extract(**{"praat.corpus_features": "True"}) == (CORPUS_FEATURES, 1)
    assert extract() == ([], 1)
    assert extract(**{"praat.corpus_features": "True"}) == (CORPUS_FEATURES, 1)


@pytest.mark.parametrize("missing", [0, 3])
def test_one_file_does_not_switch_off_the_pca(missing):
    df = _features()
    df.loc[missing, "apq11Shimmer"] = np.nan
    result = run_pca(df)
    assert len(result) == len(df)
    assert (result != 0).all().all()


@pytest.mark.parametrize("configured", [{}, {"praat.corpus_features": "True"}])
@pytest.mark.parametrize("columns", [["f1_mean"], ["f1_mean", "pF"]])
def test_loaded_experiment(tmp_path, columns, configured):
    """The option is set in the current config, not in the one of the training."""
    trained = {
        "util": Util("test", context=_context(tmp_path)),
        "feats_train": pd.DataFrame(np.zeros((1, len(columns))), columns=columns),
        "labels": ["a", "b"],
    }
    file = tmp_path / "exp.pkl"
    file.write_bytes(pickle.dumps(trained))
    expr = Experiment.__new__(Experiment)
    expr.context = _context(tmp_path, **configured)
    expr.util = Util("experiment", context=expr.context)
    expr.load(str(file))
    kept = expr.context.config["FEATS"].get("praat.corpus_features", "False")
    assert kept == str("pF" in columns)


@pytest.mark.parametrize("configured", ["False", "True"])
@pytest.mark.parametrize("columns", [["f1_mean"], ["f1_mean", "pF"], None])
def test_bundle(tmp_path, monkeypatch, columns, configured):
    from nkululeko import feature_extractor, infer

    monkeypatch.setattr(feature_extractor, "FeatureExtractor", lambda *a, **k: a_set)
    a_set = SimpleNamespace(extract=lambda: "features")
    context = _context(tmp_path, **{"praat.corpus_features": configured})
    bundle = {"feature_schema": columns and {"columns": columns}, "manifest": {}}
    util = Util("test", context=context)
    file = "data/test/audio/03a01Fa.wav"
    assert infer._extract_features([file], bundle, util) == "features"
    kept = context.config["FEATS"]["praat.corpus_features"]
    # without the names of the features, the option stays as it is
    assert kept == (str("pF" in columns) if columns else configured)


@pytest.mark.parametrize("stored", [False, True])
def test_unused_feature_does_not_drop_a_file(tmp_path, monkeypatch, stored):
    """pF is always missing for a single file, but the model doesn't use it."""
    raw = _features(1).assign(JitterPCA=0.0, ShimmerPCA=0.0, pF=np.nan)
    monkeypatch.setattr(feats_praat_core, "compute_features", lambda index: raw.copy())
    context = _context(tmp_path, nan_strategy="drop")
    data = pd.DataFrame(index=pd.Index(["0.wav"], name="file"))
    with use_context(context):
        for _ in range(2 if stored else 1):
            extractor = PraatSet("db", data, "praat")
            extractor.util = Util("test", context=context)
            extractor.extract()
    assert len(extractor.df) == 1
    assert "pF" not in extractor.df
