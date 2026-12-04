"""MLP_Reg_model now shares MLPBlock with MLPModel; its architecture
tests live in test_model_mlp.py, not duplicated here."""

from configparser import ConfigParser

import numpy as np
import pandas as pd
import torch

import nkululeko.models.model_mlp as model_mlp
import nkululeko.models.model_mlp_regression as model_mlp_regression
from nkululeko.experiment_context import ExperimentContext
from nkululeko.models.mlp_layers import MLPBlock


def test_classifier_and_regressor_share_one_mlp_block():
    assert model_mlp.MLPBlock is MLPBlock
    assert model_mlp_regression.MLPBlock is MLPBlock


def test_reset_test_reports_the_held_out_split():
    config = ConfigParser()
    config.read_dict(
        {
            "EXP": {"name": "regression-reset-test", "type": "regression"},
            "DATA": {"target": "score"},
            "MODEL": {
                "type": "mlp_reg",
                "layers": "{'hidden': 4}",
                "batch_size": "2",
                "device": "cpu",
                "n_jobs": "0",
            },
        }
    )
    dev = pd.DataFrame({"score": [1.0, 2.0]}, index=["dev1", "dev2"])
    dev_features = pd.DataFrame({"a": [1.0, 2.0], "b": [0.0, 0.0]}, index=dev.index)
    test = pd.DataFrame({"score": [4.0, 8.0, 16.0]}, index=["test1", "test2", "test3"])
    test_features = pd.DataFrame(
        {"a": [3.0, 7.0, 15.0], "b": [0.0, 0.0, 0.0]}, index=test.index
    )
    context = ExperimentContext(config=config, labels=[], target="score")
    model = model_mlp_regression.MLP_Reg_model(
        dev, dev, dev_features, dev_features, context=context
    )
    model.model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.model.weight.copy_(torch.tensor([[1.0, 0.0]]))

    dev_report = model.predict()
    np.testing.assert_array_equal(dev_report.truths, [1.0, 2.0])
    assert dev_report.result.test == 0.0

    model.reset_test(test, test_features)

    test_report = model.predict()
    np.testing.assert_array_equal(test_report.truths, [4.0, 8.0, 16.0])
    np.testing.assert_array_equal(test_report.preds, [3.0, 7.0, 15.0])
    assert test_report.result.test == 1.0
    assert test_report.result.train == dev_report.result.train
