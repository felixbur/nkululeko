"""Runs whole experiments with several targets (GH #86), on synthetic data with
imported features, so no audio is needed."""

import configparser
import glob
import os

import audformat
import numpy as np
import pandas as pd
import pytest
import torch

import nkululeko.experiment as exp
from nkululeko import infer, predict
from nkululeko.bundle import export_bundle
from nkululeko.experiment_context import ExperimentContext, use_context
from nkululeko.feat_extract.feats_opensmile import Opensmileset
from nkululeko.models.model_mlp_multi_target import MLPMultiTargetModel, MultiTargetLoss
from nkululeko.models.model_multi_target import MultiTargetModel
from nkululeko.nkululeko import doit
from nkululeko.reporting.multi_target_reporter import MultiTargetReporter
from nkululeko.reporting.reporter import Reporter
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.util import Util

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
        assert set(scores) == {"emotion", "gender"}
        assert min(scores.values()) > 0.7
        # the first target is the one that counts
        assert result == pytest.approx(scores["emotion"], abs=1e-3)

    @pytest.mark.parametrize("model", ["svr", "xgr", "knn_reg", "lin_reg", "tree_reg"])
    def test_regression(self, tmp_path, model):
        _write_data(tmp_path)
        _, scores = _run(
            tmp_path,
            EXP=REGRESSION,
            DATA=VALUES,
            MODEL={"type": model, "measure": "ccc", "C_val": 1},
        )
        assert set(scores) == {"arousal", "valence"}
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

    def test_loss_ignores_missing_labels(self):
        nan = float("nan")
        cross = torch.nn.CrossEntropyLoss()
        loss = MultiTargetLoss([cross, cross], [slice(0, 2), slice(2, 4)], [1, 1], True)
        outputs = torch.randn(3, 4, requires_grad=True)
        value = loss(outputs, torch.tensor([[0, nan], [1, 1], [0, nan]]))
        expected = cross(outputs[:, :2], torch.tensor([0, 1, 0])) + cross(
            outputs[1:2, 2:], torch.tensor([1])
        )
        assert value.item() == pytest.approx(expected.item())
        value.backward()
        assert torch.isfinite(outputs.grad).all()
        assert (outputs.grad[[0, 2], 2:] == 0).all()
        # a batch without any label still gives a loss to call backward() on
        loss(outputs, torch.full((3, 2), nan)).backward()


@pytest.mark.parametrize("model", [{"type": "svm"}, MLP], ids=["svm", "mlp"])
def test_each_test_database_is_evaluated_for_each_target(tmp_path, model):
    _write_data(tmp_path)
    data = {**CLASSES, "dev.split_strategy": "test"}
    _run(tmp_path, splits=("train", "dev", "test"), DATA=data, MODEL=model)
    results = os.listdir(f"{tmp_path}/exp/results/run_0")
    for database in ("dev", "test"):
        for target in CLASSES["target"]:
            assert any(
                f.startswith(f"{target}_") and f.endswith(f"_{database}_test.txt")
                for f in results
            )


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
        assert (predictions["gender"] == expr.df_test["encoded_gender"]).mean() > 0.8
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
    def test_other_targets_are_encoded_in_their_own_column(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA=CLASSES)
        assert set(expr.label_encoders) == {"emotion", "gender"}
        assert expr.label_encoder is expr.label_encoders["emotion"]
        for df in (expr.df_train, expr.df_test):
            codes = df["encoded_gender"].astype(int)
            decoded = expr.label_encoders["gender"].inverse_transform(codes)
            assert (decoded == df["gender"]).all()  # the original is kept
            assert set(df["class_label"]) == set(EMOTIONS)

    def test_labels_list_is_for_the_first_target(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA={**CLASSES, "labels": ["neutral", "anger"]})
        assert set(expr.df_train["class_label"]) == {"anger", "neutral"}
        first = expr.context.for_target("emotion")
        second = expr.context.for_target("gender")
        assert first.labels == ["neutral", "anger"]  # the order is kept
        assert second.labels == ["female", "male"]
        assert "labels" not in second.config["DATA"]

    def test_labels_of_other_targets_are_masked_not_dropped(self, tmp_path):
        _write_data(tmp_path)
        labels = {"emotion": ["neutral", "anger"], "speaker": ["train0", "train1"]}
        data = {"target": ["emotion", "speaker"], "labels": labels}
        expr = _load(tmp_path, DATA=data)
        train = expr.df_train
        assert set(train["class_label"]) == {"anger", "neutral"}
        assert set(train["speaker"]) == {f"train{i}" for i in range(5)}
        has_label = train["encoded_speaker"].notna()
        assert set(train["speaker"][has_label]) == {"train0", "train1"}
        assert list(expr.label_encoders["speaker"].classes_) == ["train0", "train1"]

    def test_selected_labels_must_occur(self, tmp_path):
        _write_data(tmp_path)
        data = {**CLASSES, "labels": {"gender": ["femle", "male"]}}
        with pytest.raises(NkululukoError, match="less than two of the labels"):
            _load(tmp_path, DATA=data)

    @staticmethod
    def _without_some_genders(split, df):
        df.loc[:9, "gender"] = np.nan
        return df

    @pytest.mark.parametrize("model", [{"type": "svm"}, MLP], ids=["svm", "mlp"])
    def test_missing_labels_of_other_targets_cost_no_samples(self, tmp_path, model):
        _write_data(tmp_path, self._without_some_genders)
        _, scores = _run(tmp_path, EXP={"epochs": 4}, DATA=CLASSES, MODEL=model)
        assert min(scores.values()) > 0.7
        expr = _load(tmp_path, name="again", DATA=CLASSES)
        assert (len(expr.df_train), len(expr.df_test)) == (90, 45)
        assert expr.df_test["encoded_gender"].notna().sum() == 35

    def test_missing_labels_in_regression(self, tmp_path):
        def change(split, df):
            df.loc[::2, "valence"] = np.nan
            return df

        _write_data(tmp_path, change)
        model = {**MLP, "type": "mlp_reg", "loss": "1-ccc", "measure": "ccc"}
        exp_options = {**REGRESSION, "epochs": 6}
        _, scores = _run(tmp_path, EXP=exp_options, DATA=VALUES, MODEL=model)
        assert min(scores.values()) > 0.6

    def test_samples_without_the_first_label_are_dropped(self, tmp_path):
        def change(split, df):
            df.loc[:9, "emotion"] = np.nan
            return df

        _write_data(tmp_path, change)
        assert len(_load(tmp_path, DATA=CLASSES).df_train) == 80

    def test_database_without_the_other_target(self, tmp_path):
        _write_data(
            tmp_path, lambda s, df: df.drop(columns="gender") if s == "dev" else df
        )
        data = {**CLASSES, "dev.split_strategy": "train"}
        expr = _load(tmp_path, splits=("train", "dev", "test"), DATA=data)
        assert len(expr.df_train) == 120
        assert expr.df_train["encoded_gender"].notna().sum() == 90

    @pytest.mark.parametrize("model", [{"type": "svm"}, MLP], ids=["svm", "mlp"])
    def test_speakers_unseen_in_training(self, tmp_path, model):
        """With speaker-disjoint splits, a speaker target has no usable label
        in the test split: it is trained on, but not evaluated."""
        _write_data(tmp_path)
        data = {"target": ["emotion", "speaker"]}
        result, scores = _run(tmp_path, EXP={"epochs": 4}, DATA=data, MODEL=model)
        assert set(scores) == {"emotion"}
        assert result > 0.8

    def test_split_cached_without_the_other_target_is_rebuilt(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA={"target": "emotion"})
        cache = f"{expr.util.get_path('store')}traindf.csv"
        pd.read_csv(cache).drop(columns="gender").to_csv(cache, index=False)
        assert _load(tmp_path, DATA=CLASSES).df_train["encoded_gender"].notna().all()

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
            (lambda s, df: df.drop(columns="emotion"), "no column for the target"),
            (lambda s, df: df.drop(columns="gender"), "less than two different labels"),
            (
                lambda s, df: df.assign(gender="male"),
                "less than two different labels for target 'gender'",
            ),
            (
                lambda s, df: df.replace({"anger": "joy"}) if s == "test" else df,
                "not seen in training: \\['joy'\\]",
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


class TestOtherTargetsChangeNothingElse:
    """Cases in which another target used to affect more than its own loss."""

    SPEAKER = {"target": ["emotion", "speaker"]}

    def test_database_without_speakers_stays_in_the_test_split(self, tmp_path):
        """speaker_split uses all of a database without speakers for testing."""
        _write_data(
            tmp_path, lambda s, df: df.drop(columns="speaker") if s == "test" else df
        )
        for name, target in (("one", "emotion"), ("two", ["emotion", "speaker"])):
            data = {"target": target, "test.split_strategy": "speaker_split"}
            expr = _load(tmp_path, name=name, DATA=data)
            assert (len(expr.df_train), len(expr.df_test)) == (90, 45)
        assert expr.df_test["encoded_speaker"].isna().all()

    def test_renamed_missing_speaker_is_not_a_class(self, tmp_path):
        def change(split, df):
            df.loc[:9, "speaker"] = np.nan
            return df

        _write_data(tmp_path, change)
        data = {**self.SPEAKER, "train.rename_speakers": True}
        expr = _load(tmp_path, DATA=data)
        classes = expr.label_encoders["speaker"].classes_
        assert list(classes) == [f"traintrain{i}" for i in range(5)]
        assert expr.df_train["encoded_speaker"].isna().sum() == 10

    @pytest.mark.parametrize("selected", [["1", "2"], [1, 2]], ids=["text", "number"])
    @pytest.mark.parametrize("missing", [False, True])
    def test_numeric_speakers_can_be_selected(self, tmp_path, selected, missing):
        def change(split, df):
            df["speaker"] = df["speaker"].str[-1].astype(int)
            if missing:  # pandas then reads the column as float
                df.loc[:9, "speaker"] = np.nan
            return df

        _write_data(tmp_path, change)
        data = {**self.SPEAKER, "labels": {"speaker": selected}}
        for _ in range(2):  # the second time from the cached split
            expr = _load(tmp_path, DATA=data)
            assert list(expr.label_encoders["speaker"].classes_) == ["1", "2"]

    def test_same_classes_from_the_cached_split(self, tmp_path):
        """'None' and '0011' don't survive a plain pandas.read_csv()."""
        _write_data(tmp_path)
        mapping = {"gender": {"female": "None", "male": "0011"}}
        data = {**CLASSES, "train.mapping": mapping, "test.mapping": mapping}
        data["labels"] = {"gender": ["None", "0011"]}
        codes = []
        for _ in range(2):
            expr = _load(tmp_path, DATA=data)
            assert list(expr.label_encoders["gender"].classes_) == ["0011", "None"]
            codes.append(expr.df_train["encoded_gender"].tolist())
        assert codes[0] == codes[1]

    def test_split_cached_with_labels_of_one_database_only(self, tmp_path):
        _write_data(tmp_path)
        data = {"dev.split_strategy": "train"}
        kwargs = {"splits": ("train", "dev", "test")}
        expr = _load(tmp_path, DATA={**data, "target": "emotion"}, **kwargs)
        cache = f"{expr.util.get_path('store')}traindf.csv"
        df = pd.read_csv(cache)
        df.loc[df["source_db"] == "dev", "gender"] = np.nan
        df.to_csv(cache, index=False)
        expr = _load(tmp_path, DATA={**data, **CLASSES}, **kwargs)
        assert expr.df_train["encoded_gender"].notna().all()

    def test_split_is_reused_if_a_database_has_no_labels(self, tmp_path):
        """Otherwise, random splits would change with every run."""
        _write_data(
            tmp_path, lambda s, df: df.drop(columns="gender") if s == "dev" else df
        )
        data = {**CLASSES, "dev.split_strategy": "random", "dev.test_size": 50}
        kwargs = {"splits": ("train", "dev", "test"), "DATA": data}
        first = _load(tmp_path, **kwargs).df_test.index
        assert first.equals(_load(tmp_path, **kwargs).df_test.index)

    def test_bins_are_for_the_first_target(self, tmp_path):
        _write_data(tmp_path, lambda s, df: df.assign(valence=df["valence"] + 50))
        data = {**VALUES, "bins": [-1000, 0, 1000]}
        expr = _load(tmp_path, EXP=REGRESSION, DATA=data)
        assert "bins" in expr.context.for_target("arousal").config["DATA"]
        assert "bins" not in expr.context.for_target("valence").config["DATA"]

    @pytest.mark.parametrize(
        "model", [{"type": "lin_reg"}, {**MLP, "type": "mlp_reg"}], ids=["lin", "mlp"]
    )
    def test_one_labeled_test_sample(self, tmp_path, model):
        def change(split, df):
            if split == "test":
                df.loc[1:, "valence"] = np.nan
            return df

        _write_data(tmp_path, change)
        sections = {"EXP": {**REGRESSION, "epochs": 2}, "DATA": VALUES}
        _, scores = _run(tmp_path, MODEL={**model, "measure": "ccc"}, **sections)
        assert set(scores) == {"arousal"}

    def test_long_names_do_not_overwrite_each_other(self, tmp_path):
        _write_data(tmp_path)
        expr = _load(tmp_path, DATA=CLASSES)
        reports = {
            t: Reporter([0, 1, 0], [0, 1, 1], 0, 0, context=expr.context.for_target(t))
            for t in CLASSES["target"]
        }
        report = MultiTargetReporter(reports, 0, 0, context=expr.context)
        report.print_results(0, file_name="x" * 300)
        report.plot_confmatrix("x" * 300, 0)
        assert len(glob.glob(f"{tmp_path}/exp/results/**/*x*.txt", recursive=True)) == 3
        assert len(glob.glob(f"{tmp_path}/exp/images/**/*x*.png", recursive=True)) == 2


class TestInference:
    """The predict module, and bundle with infer, on a saved experiment."""

    class _Extractor:
        """Stands in for a feature extractor: looks the features up."""

        def __init__(self, tmp_path):
            feats = pd.read_csv(tmp_path / "feats.csv").set_index("file")
            self.feats = feats[[f"f{i}" for i in range(5)]].astype("float32")

        def extract_sample(self, file, sr):
            return self.feats.loc[[file]].to_numpy()

    def _predict(self, tmp_path, monkeypatch, config_file, df):
        config = configparser.ConfigParser()
        config.read(config_file)
        util = Util("predict", context=ExperimentContext(config=config))
        for file in df.index.get_level_values("file"):
            os.makedirs(os.path.dirname(file), exist_ok=True)
            open(file, "w").close()
        monkeypatch.setattr(
            predict, "_get_feature_extractor", lambda *_: self._Extractor(tmp_path)
        )
        monkeypatch.setattr(predict.audiofile, "read", lambda file, **_: (file, 1))
        return predict._predict_with_model(df, None, util)

    def _infer(self, tmp_path, config_file, df):
        bundle = infer._load_bundle(
            export_bundle(config_file, str(tmp_path / "bundle"))
        )
        context = infer._setup_context(bundle)
        files = df.index.get_level_values("file")
        feats = self._Extractor(tmp_path).feats.loc[files].set_axis(df.index)
        result = infer._predict_from_bundle(
            feats, bundle, Util("infer", context=context)
        )
        return bundle, context, result

    def _test_split(self, tmp_path):
        return audformat.utils.read_csv(tmp_path / "test.csv")

    @pytest.mark.parametrize("model", [{"type": "svm"}, MLP], ids=["svm", "mlp"])
    def test_classification(self, tmp_path, monkeypatch, model):
        _write_data(tmp_path)
        config_file = _write_config(
            tmp_path,
            EXP={"save": True, "epochs": 4},
            DATA=CLASSES,
            FEATS={"scale": "standard"},
            MODEL=model,
        )
        doit(config_file)
        df = self._test_split(tmp_path)
        by_predict = self._predict(tmp_path, monkeypatch, config_file, df)
        bundle, context, by_infer = self._infer(tmp_path, config_file, df)

        columns = {f"emotion_{c}" for c in [*EMOTIONS, "predicted"]}
        columns |= {f"gender_{c}" for c in ["female", "male", "predicted"]}
        for result in (by_predict, by_infer):
            assert set(result.columns) == columns
            for target in ("emotion", "gender"):
                assert (result[f"{target}_predicted"] == df[target]).mean() > 0.8
        assert bundle["manifest"]["targets"] == ["emotion", "gender"]
        assert bundle["manifest"]["target_labels"]["gender"] == ["female", "male"]
        # as in training: the first target's encoder, and a dict with all
        assert list(context.label_encoder.classes_) == sorted(EMOTIONS)
        assert list(context.label_encoders) == ["emotion", "gender"]
        assert context.label_encoders["emotion"] is context.label_encoder

    @pytest.mark.parametrize(
        "model",
        [{"type": "lin_reg"}, {**MLP, "type": "mlp_reg", "loss": "1-ccc"}],
        ids=["lin_reg", "mlp_reg"],
    )
    def test_regression(self, tmp_path, monkeypatch, model):
        _write_data(tmp_path)
        config_file = _write_config(
            tmp_path,
            EXP={**REGRESSION, "save": True, "epochs": 6},
            DATA=VALUES,
            FEATS={"scale": "standard"},
            MODEL={**model, "measure": "ccc"},
        )
        doit(config_file)
        df = self._test_split(tmp_path)
        by_predict = self._predict(tmp_path, monkeypatch, config_file, df)
        _, context, by_infer = self._infer(tmp_path, config_file, df)
        assert list(by_infer.columns) == ["arousal_predicted", "valence_predicted"]
        assert context.label_encoder is None
        assert context.label_encoders is None
        np.testing.assert_allclose(by_predict, by_infer, atol=1e-4)
        for target in ("arousal", "valence"):
            assert df[target].corr(by_infer[f"{target}_predicted"]) > 0.8

    @pytest.mark.parametrize("model", ["svm", "mlp", "lin_reg", "mlp_reg"])
    def test_onnx_bundle_is_rejected(self, tmp_path, model):
        """The manifest of an ONNX bundle describes one target only."""
        for package in ("onnxruntime", "skl2onnx", "onnxmltools"):
            pytest.importorskip(package)
        _write_data(tmp_path)
        is_regression = model.endswith("reg")
        config_file = _write_config(
            tmp_path,
            EXP={**(REGRESSION if is_regression else {}), "save": True},
            DATA=VALUES if is_regression else CLASSES,
            MODEL={**MLP, "type": model} if "mlp" in model else {"type": model},
        )
        doit(config_file)
        bundle = tmp_path / "bundle"
        with pytest.raises(NkululukoError, match="do not support several targets"):
            export_bundle(config_file, str(bundle), "onnx")
        assert not bundle.exists()

    def test_single_target_output_is_unchanged(self, tmp_path, monkeypatch):
        _write_data(tmp_path)
        config_file = _write_config(
            tmp_path, EXP={"save": True}, DATA={"target": "emotion"}
        )
        doit(config_file)
        df = self._test_split(tmp_path)
        by_predict = self._predict(tmp_path, monkeypatch, config_file, df)
        bundle, context, by_infer = self._infer(tmp_path, config_file, df)
        assert set(by_predict.columns) == {*EMOTIONS, "predicted"}
        assert set(by_infer.columns) == {*EMOTIONS, "predicted"}
        assert "targets" not in bundle["manifest"]
        assert context.label_encoder is bundle["label_encoder"]
        assert context.label_encoders is None


def test_opensmile_is_found_by_its_feats_type(tmp_path):
    config = configparser.ConfigParser()
    config.read(_write_config(tmp_path, DATA=CLASSES))
    context = ExperimentContext(config=config)
    with use_context(context):
        extractor = predict._get_feature_extractor("os", Util("x", context=context))
    assert isinstance(extractor, Opensmileset)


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

    @pytest.mark.parametrize("module", ["flags", "optim", "test"])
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
