"""Tests for the arguments that finetuning passes to transformers.

transformers 5 removed TrainingArguments' logging_dir, warmup_ratio and
overwrite_output_dir, and Trainer's tokenizer, which crashed finetuning.
"""

import inspect
import types
from unittest.mock import patch

import pytest
import transformers

from nkululeko.models.model_tuned import TunedModel

KWARGS = {
    "output_dir": "out",
    "logging_dir": "log",
    "warmup_ratio": 0.1,
    "overwrite_output_dir": True,
}


def _signature(*names):
    kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
    return inspect.Signature([inspect.Parameter(name, kind) for name in names])


class TestAdaptTrainingKwargs:
    def test_accepted_by_installed_transformers(self, tmp_path):
        kwargs = {**KWARGS, "output_dir": str(tmp_path)}
        args = transformers.TrainingArguments(
            **TunedModel._adapt_training_kwargs(kwargs)
        )
        assert args.get_warmup_steps(200) == 20

    def test_unchanged_if_supported(self):
        with patch.object(inspect, "signature", return_value=_signature(*KWARGS)):
            assert TunedModel._adapt_training_kwargs(KWARGS) == KWARGS

    def test_transformers_5(self):
        signature = _signature("output_dir", "warmup_steps")
        with patch.object(inspect, "signature", return_value=signature):
            adapted = TunedModel._adapt_training_kwargs(KWARGS)
        assert adapted == {"output_dir": "out", "warmup_steps": 0.1}

    def test_transformers_5_full_warmup_stays_a_ratio(self):
        """warmup_steps = 1 would mean a single step."""
        signature = _signature("output_dir", "warmup_steps")
        with patch.object(inspect, "signature", return_value=signature):
            adapted = TunedModel._adapt_training_kwargs({**KWARGS, "warmup_ratio": 1.0})
        assert 0.999 < adapted["warmup_steps"] < 1


class TestProcessorKey:
    def test_accepted_by_installed_transformers(self):
        params = inspect.signature(transformers.Trainer.__init__).parameters
        assert TunedModel._processor_key() in params

    @pytest.mark.parametrize("name", ["tokenizer", "processing_class"])
    def test_by_signature(self, name):
        with patch.object(inspect, "signature", return_value=_signature("self", name)):
            assert TunedModel._processor_key() == name


def test_tensorboard_logs_to_the_log_folder():
    class Callback:
        logging_dir = None

    util = types.SimpleNamespace(config_val=lambda *args: False)
    fake_self = types.SimpleNamespace(util=util, log_root="my_log")
    with patch("transformers.integrations.TensorBoardCallback", Callback):
        callbacks = TunedModel._build_callbacks(fake_self, 5)
    assert callbacks[0].logging_dir == "my_log"
