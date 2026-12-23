"""Runs whole experiments with several targets (GH #86), on synthetic data with
imported features, so no audio is needed."""

import configparser
import glob
import os

import numpy as np
import pandas as pd
import pytest
import torch

import nkululeko.experiment as exp
from nkululeko.models.model_mlp_multi_target import MLPMultiTargetModel, MultiTargetLoss
from nkululeko.models.model_multi_target import MultiTargetModel
from nkululeko.nkululeko import doit
from nkululeko.utils.errors import NkululukoError

EMOTIONS = np.array(["anger", "neutral", "sadness"])
SPLITS = {"train": 90, "dev": 30, "test": 45}


def _write_data(tmp_path, change=None):
    """One CSV per split and one feature file. The features f0/f1 carry the
    emotion and valence, f2 the gender and f3 the arousal."""
    rng = np.random.default_rng(0)
    all_feats = []
    for split, n in SPLITS.items():
        emotion, gender = rng.integers(0, 3, n), rng.integers(0, 2, n)
        arousal, valence = rng.normal(size=n), rng.normal(size=n)
        base = {
            "file": [f"{tmp_path}/{split}/{i:03d}.wav" for i in range(n)],
            "start": "0 days 00:00:00",
            "end": "0 days 00:00:01",
        }
        df = pd.DataFrame(
            {
                **base,
                "speaker": [f"{split}{i % 5}" for i in range(n)],
                "emotion": EMOTIONS[emotion],
                "gender": np.array(["female", "male"])[gender],
                "arousal": arousal,
                "valence": valence,
            }
        )
        if change is not None:
            df = change(split, df)
        df.to_csv(tmp_path / f"{split}.csv", index=False)
        noise = rng.normal(scale=0.3, size=(n, 5))
        signal = np.stack(
            [emotion * 2.0, valence, gender * 2.0, arousal, np.zeros(n)], axis=1
        )
        feats = pd.DataFrame(signal + noise, columns=[f"f{i}" for i in range(5)])
        all_feats.append(pd.concat([pd.DataFrame(base), feats], axis=1))
    pd.concat(all_feats).to_csv(tmp_path / "feats.csv", index=False)


def _write_config(tmp_path, name="exp", splits=("train", "test"), **sections):
    config = configparser.ConfigParser()
    config["EXP"] = {"root": f"{tmp_path}/", "name": name}
    config["DATA"] = {"databases": str(list(splits))}
    for split in splits:
        config["DATA"][split] = f"{tmp_path}/{split}.csv"
        config["DATA"][f"{split}.type"] = "csv"
        config["DATA"][f"{split}.split_strategy"] = split
    config["FEATS"] = {"type": "['import']", "import_file": f"['{tmp_path}/feats.csv']"}
    config["MODEL"] = {"type": "svm", "n_jobs": "1"}
    for section, values in sections.items():
        if section not in config:
            config[section] = {}
        config[section].update({k: str(v) for k, v in values.items()})
    path = tmp_path / f"{name}.ini"
    with open(path, "w") as f:
        config.write(f)
    return str(path)


def _run(tmp_path, **kwargs):
    """Run the nkululeko module, return its result and the scores per target
    of the last epoch, read from the result files."""
    result, _ = doit(_write_config(tmp_path, **kwargs))
    name = kwargs.get("name", "exp")
    scores = {}
    for path in glob.glob(f"{tmp_path}/{name}/results/run_0/*_last_*.txt"):
        for line in open(path).read().splitlines():
            parts = line.split(": ")
            if len(parts) == 3 and parts[1] in ("UAR", "CCC", "MSE", "MAE", "PCC"):
                scores[parts[0]] = float(parts[2].split()[0])
    return result, scores


def _load(tmp_path, module=None, **kwargs):
    """An experiment with the data loaded and split, but no model."""
    config = configparser.ConfigParser()
    config.read(_write_config(tmp_path, **kwargs))
    expr = exp.Experiment(config)
    if module:
        expr.set_module(module)
    expr.load_datasets()
    expr.fill_train_and_tests()
    return expr


CLASSES = {"target": ["emotion", "gender"]}
VALUES = {"target": ["arousal", "valence"]}
REGRESSION = {"type": "regression"}
MLP = {
    "type": "mlp",
    "layers": [16],
    "learning_rate": 0.05,
    "random_seed": 1,
    "n_jobs": 0,
}


class TestClassicModels:
    @pytest.mark.parametrize("model", ["svm", "xgb", "bayes", "knn", "tree"])
    def test_classification(self, tmp_path, model):
        _write_data(tmp_path)
        result, scores = _run(tmp_path, DATA=CLASSES, MODEL={"type": model})
        assert set(scores) == {"emotion", "gender", "mean"}
        assert min(scores.values()) > 0.7
        assert result == pytest.approx(
            (scores["emotion"] + scores["gender"]) / 2, abs=1e-3
        )

    @pytest.mark.parametrize("model", ["svr", "xgr", "knn_reg", "lin_reg", "tree_reg"])
    def test_regression(self, tmp_path, model):
        _write_data(tmp_path)
        _, scores = _run(
            tmp_path,
            EXP=REGRESSION,
            DATA=VALUES,
            MODEL={"type": model, "measure": "ccc", "C_val": 1},
        )
        assert set(scores) == {"arousal", "valence", "mean"}
        assert min(scores.values()) > 0.5

    @pytest.mark.parametrize(
        "sections",
        [
            {},
            {"MODEL": {"class_weight": True}},
            {
                "MODEL": {
                    "tuning_params": ["C"],
                    "C": [0.01, 1],
                    "scoring": "recall_macro",
                }
            },
        ],
        ids=["plain", "class_weight", "tuning"],
    )
    def test_same_scores_as_single_target_runs(self, tmp_path, sections):
        _write_data(tmp_path)
        _, scores = _run(tmp_path, DATA=CLASSES, **sections)
        for target in CLASSES["target"]:
            single, _ = _run(tmp_path, name=target, DATA={"target": target}, **sections)
            assert scores[target] == pytest.approx(single, abs=1e-3)

    def test_feature_balancing_per_target(self, tmp_path):
        pytest.importorskip("imblearn")
        _write_data(tmp_path)
        _, scores = _run(tmp_path, DATA=CLASSES, FEATS={"balancing": "ros"})
        assert min(scores.values()) > 0.7


class TestMLP:
    def test_classification(self, tmp_path):
        _write_data(tmp_path)
        _, scores = _run(tmp_path, EXP={"epochs": 4}, DATA=CLASSES, MODEL=MLP)
        assert min(scores[t] for t in CLASSES["target"]) > 0.8

    @pytest.mark.parametrize("loss", ["mse", "1-ccc"])
    def test_regression(self, tmp_path, loss):
        _write_data(tmp_path)
        _, scores = _run(
            tmp_path,
            EXP={**REGRESSION, "epochs": 6},
            DATA=VALUES,
            MODEL={**MLP, "type": "mlp_reg", "loss": loss, "measure": "ccc"},
        )
        assert min(scores[t] for t in VALUES["target"]) > 0.7

    def test_train_dev_test_reloads_the_best_epoch(self, tmp_path):
        _write_data(tmp_path)
        result, scores = _run(
            tmp_path,
            splits=("train", "dev", "test"),
            EXP={"epochs": 4, "traindevtest": True, "save": False},
            DATA=CLASSES,
            MODEL={**MLP, "patience": 3},
        )
        assert result > 0.8
        # with save = False only the best epoch's checkpoint is kept
        assert len(glob.glob(f"{tmp_path}/exp/models/run_0/*.model")) == 1

    def test_weight_zero_leaves_a_head_untrained(self, tmp_path):
        _write_data(tmp_path)
        _, scores = _run(
            tmp_path,
            EXP={"epochs": 4},
            DATA=CLASSES,
            MODEL={**MLP, "target_weights": [1, 0]},
        )
        assert scores["emotion"] > 0.8 > scores["gender"]

    @pytest.mark.parametrize(
        "options", [{"sam": True}, {"dann_columns": ["speaker"]}], ids=["sam", "dann"]
    )
    def test_with_sam_and_domain_adversarial_training(self, tmp_path, options):
        _write_data(tmp_path)
        _, scores = _run(
            tmp_path, EXP={"epochs": 4}, DATA=CLASSES, MODEL={**MLP, **options}
        )
        assert min(scores[t] for t in CLASSES["target"]) > 0.7

    def test_model_layout(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA=CLASSES, MODEL=MLP)
        expr.extract_feats()
        expr.init_runmanager()
        expr.runmgr.do_runs()
        model = expr.runmgr.get_best_model()
        assert isinstance(model, MLPMultiTargetModel)
        assert model.class_num == 5  # 3 emotions + 2 genders
        predictions, probas = model.get_predictions()
        assert probas["emotion"].shape == (45, 3)
        assert probas["gender"].shape == (45, 2)
        assert np.allclose(probas["gender"].sum(axis=1), 1)
        assert (probas["emotion"].values.argmax(1) == predictions["emotion"]).all()
        sample = model.predict_sample(expr.feats_test.iloc[0].values)
        assert {t: len(scores) for t, scores in sample.items()} == {
            "emotion": 3,
            "gender": 2,
        }

    def test_loss_is_the_weighted_sum(self):
        mse = torch.nn.MSELoss()
        loss = MultiTargetLoss([mse, mse], [slice(0, 1), slice(1, 2)], [1, 0.5], False)
        outputs = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
        assert loss(outputs, torch.zeros(2, 2)).item() == pytest.approx(1 + 0.5 * 4)


@pytest.mark.parametrize("model", [{"type": "svm"}, MLP], ids=["svm", "mlp"])
def test_each_test_database_is_evaluated_for_each_target(tmp_path, model):
    _write_data(tmp_path)
    data = {**CLASSES, "dev.split_strategy": "test"}
    _run(tmp_path, splits=("train", "dev", "test"), DATA=data, MODEL=model)
    results = os.listdir(f"{tmp_path}/exp/results/run_0")
    for database in ("dev", "test"):
        for target in CLASSES["target"]:
            assert any(f.endswith(f"_{database}_test_{target}.txt") for f in results)


class TestCheckpoints:
    def test_classic_model_store_and_load(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA=CLASSES)
        expr.extract_feats()
        expr.init_runmanager()
        expr.runmgr.do_runs()
        model = expr.runmgr.get_best_model()  # a new model, loaded from disk
        assert isinstance(model, MultiTargetModel)
        predictions, _ = model.get_predictions()
        assert set(predictions) == {"emotion", "gender"}
        assert (predictions["gender"] == expr.df_test["gender"]).mean() > 0.8
        assert model.predict().result.test == pytest.approx(
            expr.runmgr.best_results[0].result.test
        )

    def test_stored_model_of_other_targets_is_rejected(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA=CLASSES)
        expr.extract_feats()
        expr.init_runmanager()
        expr.runmgr.do_runs()
        model = expr.runmgr.get_best_model()
        with pytest.raises(NkululukoError, match="stored model is for the targets"):
            model.clf = {"emotion": None}


class TestData:
    def test_labels_are_encoded_per_target(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA=CLASSES)
        assert set(expr.label_encoders) == {"emotion", "gender"}
        assert expr.label_encoder is expr.label_encoders["emotion"]
        for df in (expr.df_train, expr.df_test):
            decoded = expr.label_encoders["gender"].inverse_transform(df["gender"])
            assert (decoded == df["class_label_gender"]).all()
            assert set(df["class_label"]) == set(EMOTIONS)

    def test_labels_option_filters_the_first_target_only(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA={**CLASSES, "labels": ["neutral", "anger"]})
        assert set(expr.df_train["class_label"]) == {"anger", "neutral"}
        first = expr.context.for_target("emotion")
        second = expr.context.for_target("gender")
        assert first.labels == ["neutral", "anger"]  # the order is kept
        assert second.labels == ["female", "male"]
        assert "labels" not in second.config["DATA"]

    @staticmethod
    def _without_some_genders(split, df):
        df.loc[:9, "gender"] = np.nan
        return df

    def test_samples_without_all_labels_are_dropped(self, tmp_path):
        _write_data(tmp_path, self._without_some_genders)
        expr = _load(tmp_path, DATA=CLASSES)
        assert (len(expr.df_train), len(expr.df_test)) == (80, 35)
        single = _load(tmp_path, name="single", DATA={"target": "emotion"})
        assert len(single.df_train) == 90

    def test_split_cached_by_a_single_target_run_is_rebuilt(self, tmp_path):
        _write_data(tmp_path, self._without_some_genders)
        assert len(_load(tmp_path, DATA={"target": "emotion"}).df_train) == 90
        assert len(_load(tmp_path, DATA=CLASSES).df_train) == 80
        assert len(_load(tmp_path, DATA=CLASSES).df_train) == 80  # its own cache

    def test_mapping_can_leave_labels_of_other_targets_unmapped(self, tmp_path):
        _write_data(tmp_path)
        mapping = {"emotion": {"anger": "neg", "sadness": "neg", "neutral": "neu"}}
        mapping["gender"] = {"female": "f", "male": "m"}
        data = {f"{s}.mapping": mapping for s in ("train", "test")}
        expr = _load(tmp_path, DATA={**CLASSES, **data})
        assert list(expr.label_encoders["gender"].classes_) == ["f", "m"]
        assert list(expr.label_encoders["emotion"].classes_) == ["neg", "neu"]

    @pytest.mark.parametrize(
        "change, message",
        [
            (lambda s, df: df.drop(columns="gender"), "no column for the target"),
            (lambda s, df: df.assign(gender=np.nan), "no sample has a label for every"),
            (
                lambda s, df: df.assign(gender="male"),
                "only one class for target 'gender'",
            ),
            (
                lambda s, df: df.replace({"male": "other"}) if s == "test" else df,
                "not seen in training for target 'gender'",
            ),
        ],
        ids=["no_column", "no_labels", "one_class", "unseen_class"],
    )
    def test_errors_name_the_target(self, tmp_path, change, message):
        _write_data(tmp_path, change)
        with pytest.raises(NkululukoError, match=message):
            _load(tmp_path, DATA=CLASSES)

    def test_regression_target_must_be_numeric(self, tmp_path):
        _write_data(tmp_path)
        with pytest.raises(NkululukoError, match="'gender' is not numeric"):
            _load(
                tmp_path,
                EXP=REGRESSION,
                DATA={"target": ["arousal", "gender"]},
                MODEL={"type": "svr"},
            )


class TestModules:
    def _experiment(self, tmp_path):
        config = configparser.ConfigParser()
        config.read(_write_config(tmp_path, DATA=CLASSES))
        return exp.Experiment(config)

    def test_data_modules_use_the_first_target(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, module="explore", DATA=CLASSES)
        assert expr.context.targets == ["emotion"]
        assert expr.util.get_target_name() == "emotion"
        # the other target is an ordinary column, so it is not encoded
        assert set(expr.df_train["gender"]) == {"female", "male"}

    @pytest.mark.parametrize("module", ["predict", "bundle", "flags", "optim", "test"])
    def test_other_modules_reject_several_targets(self, tmp_path, module):
        with pytest.raises(NkululukoError, match=f"{module} module does not support"):
            self._experiment(tmp_path).set_module(module)

    def test_unsupported_model_fails_before_the_data_is_loaded(self, tmp_path):
        with pytest.raises(NkululukoError, match="cnn does not support several"):
            _run(tmp_path, DATA=CLASSES, MODEL={"type": "cnn"})

    def test_tests_option_is_rejected(self, tmp_path):
        expr = self._experiment(tmp_path)
        with pytest.raises(NkululukoError, match="DATA.tests is not supported"):
            expr.fill_tests()

    def test_contradicting_targets(self, tmp_path):
        with pytest.raises(NkululukoError, match="contradict"):
            _run(tmp_path, DATA={"target": "gender", "targets": ["emotion", "gender"]})


def test_list_with_one_target_is_a_single_target_run(tmp_path):
    _write_data(tmp_path)
    plain, _ = _run(tmp_path, name="plain", DATA={"target": "emotion"})
    as_list, _ = _run(tmp_path, name="as_list", DATA={"target": ["emotion"]})
    assert plain == as_list

    def files(name):
        found = glob.glob(f"{tmp_path}/{name}/results/**/*.*", recursive=True)
        return {os.path.relpath(f, f"{tmp_path}/{name}") for f in found}

    assert files("plain") == files("as_list")
