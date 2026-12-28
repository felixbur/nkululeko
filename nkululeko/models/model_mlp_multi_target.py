# model_mlp_multi_target.py

import copy

import numpy as np
import pandas as pd
import torch
from audmetric import (
    concordance_cc,
    mean_absolute_error,
    mean_squared_error,
    pearson_cc,
    unweighted_average_recall,
)

from nkululeko.models.model_mlp import MLPModel
from nkululeko.models.model_mlp_regression import get_regression_criterion
from nkululeko.reporting.multi_target_reporter import MultiTargetReporter
from nkululeko.reporting.reporter import Reporter
from nkululeko.utils.targets import (
    get_multi_targets,
    get_target_weights,
    label_column,
    min_labels_to_evaluate,
)

_REGRESSION_METRICS = {
    "mse": mean_squared_error,
    "mae": mean_absolute_error,
    "ccc": concordance_cc,
    "pcc": pearson_cc,
}


class MultiTargetLoss:
    """Weighted sum of one loss per target, each over the samples that have a
    label for that target (the others have NaN).

    `criteria`, `slices` (the network's outputs for that target) and `weights`
    have one entry per target, in the order of the label columns. A target
    with less than `min_samples` labels in the batch is left out.
    """

    def __init__(self, criteria, slices, weights, is_classification, min_samples=1):
        self.criteria = criteria
        self.slices = slices
        self.weights = weights
        self.is_classification = is_classification
        self.min_samples = min_samples

    def __call__(self, outputs, labels):
        # stays connected to the network even if every target is left out
        total = outputs.sum() * 0.0
        for i, (criterion, columns, weight) in enumerate(
            zip(self.criteria, self.slices, self.weights)
        ):
            labeled = ~torch.isnan(labels[:, i])
            if weight == 0 or labeled.sum() < self.min_samples:
                continue
            output, truth = outputs[labeled][:, columns], labels[labeled, i]
            if self.is_classification:
                truth = truth.long()
            else:
                output = output.reshape(-1)
            total = total + weight * criterion(output, truth)
        return total


class NetworkHead:
    """The predictor of one target of a shared network, with the interface of
    a scikit-learn estimator. Can be pickled without the training data."""

    def __init__(self, network, columns, is_classification):
        self.network = network
        self.columns = columns
        self.is_classification = is_classification
        if is_classification:
            self.classes_ = np.arange(columns.stop - columns.start)

    def _outputs(self, features):
        self.network.eval()
        with torch.no_grad():
            features = torch.from_numpy(np.asarray(features, dtype=np.float32))
            return self.network(features)[:, self.columns]

    def predict_proba(self, features):
        if not self.is_classification:
            raise AttributeError("no probabilities for regression")
        return torch.softmax(self._outputs(features), dim=1).numpy()

    def predict(self, features):
        outputs = self._outputs(features)
        if self.is_classification:
            return outputs.argmax(dim=1).numpy()
        return outputs.reshape(-1).numpy()


class MLPMultiTargetModel(MLPModel):
    """MLP with hidden layers shared by all targets and one linear output
    head for each (hard parameter sharing), for `mlp` and `mlp_reg`.

    The first target is the one that counts (see MultiTargetReporter); the
    others make the shared layers learn more than it alone would.

    The heads are the columns of the MLP's last layer: one linear layer with
    the outputs of all targets side by side is the same as separate linear
    layers on the same hidden layer.
    """

    def __init__(self, df_train, df_test, feats_train, feats_test, context=None):
        super().__init__(df_train, df_test, feats_train, feats_test, context=context)
        self.name = "mlp_multi_target"

    def _setup_task(self):
        self.is_classifier = self.util.exp_is_classification()
        self.targets = get_multi_targets(self.context)
        weights = get_target_weights(self.util, self.targets)
        self.contexts = {t: self.context.for_target(t) for t in self.targets}
        loss_name = self.util.config_val("MODEL", "loss", None)
        self.slices, criteria, start = [], [], 0
        for target in self.targets:
            if self.is_classifier:
                self.class_num = len(self.contexts[target].label_encoder.classes_)
                super()._setup_criterion()
                criteria.append(self.criterion)
            else:
                self.class_num = 1
                criteria.append(get_regression_criterion(self.util))
            self.slices.append(slice(start, start + self.class_num))
            start += self.class_num
        self.class_num = start  # the size of the output layer
        self.criterion = MultiTargetLoss(
            criteria,
            self.slices,
            weights,
            self.is_classifier,
            # one value has no correlation
            min_samples=2 if loss_name in ("1-ccc", "1-pcc") else 1,
        )
        self.label_dtype = torch.float32  # also for classes, because of the NaN
        # a batch with equal values has no ccc, see MLP_Reg_model.train_epoch
        self.skip_non_finite = not self.is_classifier
        self.util.debug(
            f"one output head per target: {self.targets}, loss weights: {weights}"
        )

    def _label_columns(self):
        return self.targets[:1] + [label_column(t) for t in self.targets[1:]]

    def evaluate(self, model, loader, device):
        """Predict all samples of `loader`.

        Returns:
            tuple: the score of the first target, the labels (samples x
            targets, NaN = no label), the predictions (same shape) and the raw
            outputs.
        """
        outputs, labels, losses = [], [], []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                output = model(batch[0].to(device))
                truth = batch[1].to(device, dtype=self.label_dtype)
                losses.append(float(self.criterion(output, truth)))
                outputs.append(output.cpu())
                labels.append(truth.cpu())
        self.loss_eval = float(np.mean(losses))
        outputs, labels = torch.cat(outputs), torch.cat(labels)
        if self.is_classifier:
            heads = [outputs[:, s].argmax(dim=1) for s in self.slices]
            metric = unweighted_average_recall
        else:
            heads = [outputs[:, s].reshape(-1) for s in self.slices]
            measure = self.util.config_val("MODEL", "measure", "mse")
            if measure not in _REGRESSION_METRICS:
                self.util.error(f"unknown measure: {measure}")
            metric = _REGRESSION_METRICS[measure]
        predictions = torch.stack(heads, dim=1)
        score = metric(labels[:, 0].numpy(), predictions[:, 0].numpy())
        return float(score), labels, predictions, outputs

    def get_probas(self, logits):
        """The class probabilities of each target, as a dict (None for
        regression)."""
        if not self.is_classifier:
            return dict.fromkeys(self.targets)
        return {
            target: pd.DataFrame(
                torch.softmax(logits[:, columns], dim=1).numpy(),
                index=self.df_test.index,
            )
            for target, columns in zip(self.targets, self.slices)
        }

    def predict(self):
        # the train data first, so that loss_eval is the one of the test data
        train_score, _, _, _ = self.evaluate(
            self.model, self._eval_trainloader(), self.device
        )
        _, truths, predictions, logits = self.evaluate(
            self.model, self.testloader, self.device
        )
        probas = self.get_probas(logits)
        reports = {}
        for i, target in enumerate(self.targets):
            labeled = ~torch.isnan(truths[:, i]).numpy()
            if i > 0 and labeled.sum() < min_labels_to_evaluate(self.is_classifier):
                continue  # e.g. only speakers unseen in training
            reports[target] = Reporter(
                truths[labeled, i].numpy(),
                predictions[labeled, i].numpy(),
                self.run,
                self.epoch,
                probas=None if probas[target] is None else probas[target][labeled],
                context=self.contexts[target],
            )
        report = MultiTargetReporter(
            reports, self.run, self.epoch, context=self.context
        )
        report.result.train = train_score
        report.result.loss_eval = self.loss_eval
        # if the model was loaded from disk the train loss is unknown
        report.result.loss = getattr(self, "loss", report.result.loss)
        return report

    def get_predictions(self):
        """Predict all targets.

        Returns:
            tuple: two dicts with the targets as keys, for the predictions and
            the class probabilities (None for regression) of each.
        """
        _, _, predictions, logits = self.evaluate(
            self.model, self.testloader, self.device
        )
        by_target = {
            target: predictions[:, i].numpy() for i, target in enumerate(self.targets)
        }
        return by_target, self.get_probas(logits)

    def get_estimators(self):
        """A NetworkHead for each target, all with the same network."""
        network = copy.deepcopy(self.model).cpu()
        return {
            target: NetworkHead(network, columns, self.is_classifier)
            for target, columns in zip(self.targets, self.slices)
        }

    def predict_sample(self, features):
        """Predict one sample: a dict with the prediction of each target, in
        the format of MLPModel (scores per class) or MLP_Reg_model (value)."""
        scores = super().predict_sample(features)
        result = {}
        for target, columns in zip(self.targets, self.slices):
            head = [scores[i] for i in range(columns.start, columns.stop)]
            result[target] = dict(enumerate(head)) if self.is_classifier else head[0]
        return result
