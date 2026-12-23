# multi_target_reporter.py
"""Report for experiments with several targets (see nkululeko.utils.targets)."""

import numpy as np

from nkululeko.reporting.defines import Header
from nkululeko.reporting.report_item import ReportItem
from nkululeko.reporting.reporter import Reporter, _safe_path


class MultiTargetReporter(Reporter):
    """One Reporter per target, plus their mean as the overall result.

    ``result.test`` is the unweighted mean of the targets' scores. It is what
    the best epoch and run are selected by, and what the module returns.
    """

    def __init__(self, reports, run, epoch, context=None):
        """Constructor.

        Args:
            reports (dict[str, Reporter]): the report of each target
            run (int): number of run
            epoch (int): number of epoch
            context: the context of the whole experiment, not of one target
        """
        super().__init__([], [], run, epoch, context=context)
        self.reports = reports
        results = [r.result for r in reports.values()]
        for key in ("test", "train", "loss", "loss_eval"):
            setattr(
                self.result, key, float(np.mean([getattr(r, key) for r in results]))
            )
        self.result.metric = f"mean {self.METRIC}"
        scores = ", ".join(f"{t}: {r.result.test:.4f}" for t, r in reports.items())
        self.util.debug(f"{self.METRIC} per target: {scores}")

    def _target_name(self, name, target):
        """`name` for the files of `target`; None keeps the default names,
        which already differ between the targets."""
        if name is None:
            return None
        return f"{name}_{self.util.safe_filename_component(target)}"

    def set_id(self, run, epoch):
        super().set_id(run, epoch)
        for report in self.reports.values():
            report.set_id(run, epoch)

    def set_filename_add(self, my_string):
        super().set_filename_add(my_string)
        for report in self.reports.values():
            report.set_filename_add(my_string)

    def print_probabilities(self, file_name=None):
        for target, report in self.reports.items():
            report.print_probabilities(file_name=self._target_name(file_name, target))

    def plot_confmatrix(self, plot_name, epoch=None):
        for target, report in self.reports.items():
            report.plot_confmatrix(self._target_name(plot_name, target), epoch)

    def print_results(self, epoch=None, file_name=None):
        """Print the results of each target, and a summary with one line per
        target and the mean."""
        if epoch is None:
            epoch = self.epoch
        for target, report in self.reports.items():
            report.print_results(epoch, file_name=self._target_name(file_name, target))
        if file_name is None:
            file_name = f"{self.util.get_exp_name()}_{epoch}"
        lines = [f"{t}: {r.result.test_result_str()}" for t, r in self.reports.items()]
        lines.append(f"mean: {self.METRIC}: {self.result.test:.3f}")
        summary = "\n".join(lines)
        self.util.debug(f"results per target:\n{summary}")
        path = _safe_path(
            self.util.get_path("res_dir"), f"{file_name}{self.filenameadd}", "txt"
        )
        with open(path, "w") as text_file:
            text_file.write(summary)
        self.context.report.add_item(
            ReportItem(
                Header.HEADER_RESULTS,
                f"Results per target {self.util.get_model_description()}",
                summary,
            )
        )
