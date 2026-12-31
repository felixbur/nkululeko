# plots.py
import ast
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
from sklearn.manifold import TSNE

import audeer
from audmetric import concordance_cc as ccc

from nkululeko.experiment_context import ContextAware
from nkululeko.reporting.defines import Header
from nkululeko.reporting.report_item import ReportItem
import nkululeko.utils.stats as su
from nkululeko.utils.util import Util

# Maximum length for plot basename (excluding directory path) to avoid OSError [Errno 36]
PLOT_BASENAME_MAX_LEN = 240


class Plots(ContextAware):
    def __init__(self, context=None):
        """Initializing the util system."""
        self.util = Util("plots", context=context)
        self.context = self.util.context
        self.format = self.util.config_val("PLOT", "format", "png")
        self.target = self.util.config_val("DATA", "target", "emotion")
        self.with_ccc = self.util.config_val_bool("PLOT", "ccc", False)
        self.type_s = "samples"
        self.titles = self.util.config_val_bool("PLOT", "titles", True)
        self.print_stats = self.util.config_val_bool("EXPL", "print_stats", False)

    def _dedupe_speakers_for_distribution(self, df, df_speakers):
        """One row per speaker, except where the target varies within the
        speaker (GH #462).

        Collapsing a speaker to its first sample is only correct if the
        target is constant across that speaker's rows. For a within-speaker
        design (e.g. paired/repeated-measures recordings, every speaker has
        samples of every class), that silently counted every speaker only
        for whichever class happened to sort first. Representing a speaker
        once per class it actually has samples of instead counts it in
        each class it contributed to.

        Args:
            df: the full (non-deduplicated) samples dataframe.
            df_speakers: one row per speaker (first sample), as already
                computed by the caller -- returned unchanged if "class_label"
                isn't present (e.g. unlabeled loading), or the experiment
                isn't a classification task: grouping by a continuous
                value's exact number would put almost every sample in its
                own group, reverting these plots to sample-level weighting
                instead of fixing anything.
        """
        # exp_is_classification() (EXP.type), not is_categorical()'s dtype
        # check (review on #462/#466): a classification target can have
        # numeric-looking labels (e.g. 0/1) when EXP.type=classification is
        # set explicitly -- Dataset._autodetect_experiment_type() respects
        # that -- so a dtype check alone wrongly treats it as regression
        # and reproduces the exact bug #462 fixed, just for numeric-coded
        # classification labels.
        if "class_label" not in df.columns or not self.util.exp_is_classification():
            return df_speakers
        return (
            df.groupby(["speaker", "class_label"], observed=True)
            .head(1)
            .reset_index(drop=True)
        )

    def plot_distributions_speaker(self, df: pd.DataFrame):
        """Plot sample and speaker distributions broken down by speaker identity.

        Produces a pie chart of samples per speaker and, when gender is present,
        stacked bar charts of samples and speakers by gender.

        Args:
            df: DataFrame with speaker, class_label, and optional gender columns.
        """
        title = ""
        if df.empty:
            self.util.warn(
                "plot_distributions_speaker: empty DataFrame, nothing to plot"
            )
            return
        # Dataset.got_speaker (which gates whether this method is even
        # called) only checks column presence, not whether any row
        # actually has a speaker id. A database with no speaker scheme
        # keeps its rows with a NaN speaker instead of being dropped
        # (GH #461), so the column can be entirely missing while still
        # present -- df.speaker == s never matches NaN (unlike .isna()),
        # so the per-speaker loop below would produce a completely empty
        # df_speakers and crash plotting it.
        if "speaker" not in df.columns or df["speaker"].isna().all():
            self.util.warn(
                "plot_distributions_speaker: no speaker ids available, "
                "nothing to plot"
            )
            return
        self.type_s = "speaker"
        df_speakers = pd.DataFrame()
        pd.options.mode.chained_assignment = None  # default='warn'
        for s in df.speaker.unique():
            df_speaker = df[df.speaker == s]
            df_speaker["samplenum"] = df_speaker.shape[0]
            df_speakers = pd.concat([df_speakers, df_speaker.head(1)])
        df_speakers_for_dist = self._dedupe_speakers_for_distribution(df, df_speakers)
        # plot the distribution of samples per speaker
        self.util.debug("plotting samples per speaker")
        if "gender" in df_speakers:
            filename = "samples_value_counts"
            if self.titles:
                title = f"samples per speaker ({df_speakers.shape[0]})"
            ax = (
                df_speakers.groupby("samplenum")["gender"]
                .value_counts()
                .unstack()
                .plot(
                    kind="bar",
                    stacked=True,
                    title=title,
                    rot=0,
                )
            )
            ax.set_ylabel("number of speakers")
            ax.set_xlabel("number of samples")
            self.save_plot(
                ax,
                "Samples per speaker",
                f"Samples per speaker ({df_speakers.shape[0]})",
                filename,
                "speakers",
            )

            # fig.clear()
        else:
            filename = "samples_value_counts"
            if self.titles:
                title = f"samples per speaker ({df_speakers.shape[0]})"
            ax = (
                df_speakers["samplenum"]
                .value_counts()
                .sort_values()
                .plot(
                    kind="bar",
                    stacked=True,
                    title=title,
                    rot=0,
                )
            )
            ax.set_ylabel("number of speakers")
            ax.set_xlabel("number of samples")
            self.save_plot(
                ax,
                "Sample value counts",
                f"Samples per speaker ({df_speakers.shape[0]})",
                filename,
                "speakers",
            )

        self.plot_distributions(df_speakers_for_dist, type_s="speakers")

    def _plot_distribution_of(self, df, column, type_s):
        """Plot the value counts of a single column.

        Args:
            df: DataFrame containing the column.
            column: name of the column.
            type_s: sample selection label used in plot filenames.
        """
        filename = f"{column}_distribution"
        if self.util.is_categorical(df[column]):
            ax = df[column].value_counts().plot(kind="bar")
        else:
            # for continuous variables, also add a discretized version
            binned_data = self.util.continuous_to_categorical(df[column])
            ax = binned_data.value_counts().plot(kind="bar")
            filename_binned = f"{column}_discreet"
            self.save_plot(
                ax,
                "Sample value counts",
                filename_binned,
                filename_binned,
                type_s,
            )
            dist_type = self.util.config_val("EXPL", "dist_type", "hist")
            ax = df[column].plot(kind=dist_type)

        self.save_plot(
            ax,
            "Sample value counts",
            filename,
            filename,
            type_s,
        )

    def plot_distributions(self, df: pd.DataFrame, type_s: str = "samples"):
        """Plot distributions of attributes against the target variable.

        For each attribute in EXPL.value_counts, produces a correlation plot and,
        when one column is categorical and the other is continuous, also runs
        Kruskal-Wallis + pairwise t-tests and saves results to the res folder.
        If the data has no target, single attributes are plotted on their own.

        Args:
            df: DataFrame with class_label and attribute columns.
            type_s: sample selection label used in plot filenames.
        """
        if df.empty:
            self.util.warn("plot_distributions: empty DataFrame, nothing to plot")
            return
        has_target = "class_label" in df.columns
        value_counts_conf = self.util.config_val("EXPL", "value_counts", False)
        if not isinstance(value_counts_conf, str):
            value_counts_conf = str(value_counts_conf)
        attributes = ast.literal_eval(value_counts_conf)
        if has_target:
            # always plot the distribution of the main attribute
            class_label, df = self._check_binning("class_label", df)
            self._plot_distribution_of(df, class_label, type_s)

        res_dir = self.util.get_path("res_dir")
        for att in attributes:
            if len(att) == 1:
                att1 = att[0]
                if att1 == self.target:
                    self.util.debug(f"no need to correlate {att1} with itself")
                    continue
                if att1 not in df:
                    self.util.error(f"unknown feature: {att1}")
                att1, df = self._check_binning(att1, df)
                self.util.debug(f"plotting {att1}")
                if not has_target:
                    self._plot_distribution_of(df, att1, type_s)
                    continue
                filename = f"{self.target}-{att1}"
                if self.util.is_categorical(df[class_label]):
                    if self.util.is_categorical(df[att1]):
                        ax, caption = self._plot2cat(
                            df, class_label, att1, self.target, type_s
                        )
                    else:
                        ax, caption = self.plotcatcont(
                            df, class_label, att1, att1, type_s
                        )
                else:
                    if self.util.is_categorical(df[att1]):
                        ax, caption = self.plotcatcont(
                            df, att1, class_label, att1, type_s
                        )
                    else:
                        ax, caption = self._plot2cont(df, class_label, att1, type_s)
                res_filename = audeer.path(res_dir, f"value_counts_{self.target}_{att[0]}.txt")
                if self.util.is_categorical(df[class_label]) and not self.util.is_categorical(df[att1]):
                    self._save_distribution_stats(df, class_label, att1, res_filename)
                elif not self.util.is_categorical(df[class_label]) and self.util.is_categorical(df[att1]):
                    self._save_distribution_stats(df, att1, class_label, res_filename)
                self.save_plot(
                    ax,
                    caption,
                    f"Correlation of {self.target} and {att[0]}",
                    filename,
                    type_s,
                )
            elif len(att) == 2:
                att1 = att[0]
                att2 = att[1]
                if att1 == self.target or att2 == self.target:
                    self.util.debug(f"no need to correlate {self.target} with itself")
                    continue
                if att1 not in df:
                    self.util.error(f"unknown feature: {att1}")
                if att2 not in df:
                    self.util.error(f"unknown feature: {att2}")
                att1, df = self._check_binning(att1, df)
                att2, df = self._check_binning(att2, df)
                self.util.debug(f"plotting {att}")
                filename = f"{att1}-{att2}"
                if has_target:
                    filename = f"{self.target}-{filename}"
                if not has_target or self.util.is_categorical(df["class_label"]):
                    if self.util.is_categorical(df[att1]):
                        if self.util.is_categorical(df[att2]):
                            # class_label = cat, att1 = cat, att2 = cat
                            ax, caption = self._plot2cat(df, att1, att2, att1, type_s)
                        else:
                            # class_label = cat, att1 = cat, att2 = cont
                            ax, caption = self.plotcatcont(df, att1, att2, att1, type_s)
                    else:
                        if self.util.is_categorical(df[att2]):
                            # class_label = cat, att1 = cont, att2 = cat
                            ax, caption = self.plotcatcont(df, att2, att1, att2, type_s)
                        elif not has_target:
                            ax, caption = self._plot2cont(df, att1, att2, type_s)
                        else:
                            # class_label = cat, att1 = cont, att2 = cont
                            ax, caption = self._plot2cont_cat(
                                df, att1, att2, "class_label", type_s
                            )
                else:  # class_label is continuous
                    if self.util.is_categorical(df[att1]):
                        if self.util.is_categorical(df[att2]):
                            # class_label = cont, att1 = cat, att2 = cat
                            ax, caption = self._plot2cat(df, att1, att2, att1, type_s)
                        else:
                            # class_label = cont, att1 = cat, att2 = cont
                            ax, caption = self._plot2cont_cat(
                                df, att2, "class_label", att1, type_s
                            )
                    else:
                        if self.util.is_categorical(df[att2]):
                            # class_label = cont, att1 = cont, att2 = cat
                            ax, caption = self._plot2cont_cat(
                                df, att1, "class_label", att2, type_s
                            )
                        else:
                            # class_label = cont, att1 = cont, att2 = cont
                            ax, caption = self._plot2cont(df, att1, att2, type_s)

                res_filename = audeer.path(res_dir, f"value_counts_{self.target}_{att[0]}-{att[1]}.txt")
                if self.util.is_categorical(df[att1]) and not self.util.is_categorical(df[att2]):
                    self._save_distribution_stats(df, att1, att2, res_filename)
                elif not self.util.is_categorical(df[att1]) and self.util.is_categorical(df[att2]):
                    self._save_distribution_stats(df, att2, att1, res_filename)
                self.save_plot(
                    ax, caption, f"Correlation of {att1} and {att2}", filename, type_s
                )

            else:
                self.util.error(
                    "plot value counts: the plot distribution descriptor for"
                    f" {att} has more than 2 values. Perhaps you forgot to state a list of lists?"
                )

    def _find_most_significant_difference_safe(self, val_dict, mean_featnum, context):
        """Wrap su.find_most_significant_difference(), skipping instead of
        raising when fewer than 2 usable groups are present (GH #462, #461
        review).

        A speaker-level (or any grouped) statistic can legitimately end up
        with only one group -- e.g. a within-speaker design where every
        speaker has samples of every class collapses to a single group once
        speakers are deduplicated per class -- and that shouldn't abort the
        whole explore run.

        A group can also be present but empty: df_to_categorical_dict()
        (GH #461 review) now drops missing values per category, so a
        category whose every row was missing the attribute being compared
        ends up with an empty list. Counting dict keys alone would miss
        that and pass the empty list on to scipy, which doesn't raise but
        silently returns NaN statistics instead of the warn-and-skip this
        method promises -- so empty groups are filtered out first.
        """
        usable = {k: v for k, v in val_dict.items() if len(v) > 0}
        if len(usable) < len(val_dict):
            # Insertion order, not sorted() (review): a retained-missing
            # categorical value (GH #461) can itself be a NaN key here --
            # df_to_categorical_dict()'s category loop never matches NaN
            # via `==`, so a NaN category always comes back empty -- and
            # sorting a mix of that NaN key with ordinary string keys
            # raises TypeError before this method ever gets to warn.
            empty = [k for k in val_dict if k not in usable]
            self.util.warn(
                f"{context}: group(s) with no usable values after removing "
                f"missing data, excluded from comparison: {empty}"
            )
        if len(usable) < 2:
            self.util.warn(
                f"{context}: need at least 2 usable groups for a "
                f"statistical comparison, got {len(usable)}; skipping this "
                "statistic"
            )
            return None, None
        mean_featnum = sum(len(v) for v in usable.values()) / len(usable)
        return su.find_most_significant_difference(usable, mean_featnum)

    def _save_distribution_stats(self, df, cat_col, cont_col, res_filename):
        """Compute KW + pairwise t-tests and append results to res_filename."""
        val_dict, mean_featnum = self.util.df_to_categorical_dict(df, cat_col, cont_col)
        pairwise_results, overall_results = self._find_most_significant_difference_safe(
            val_dict, mean_featnum, f"{cat_col}/{cont_col}"
        )
        if overall_results is not None:
            self.util.append_to_result_file(res_filename, f"overall: {overall_results['all_results']}")
        if pairwise_results is not None:
            self.util.append_to_result_file(res_filename, f"pairwise: {pairwise_results['all_results']}")

    def save_plot(self, ax, caption, header, filename, type_s):
        """Save a matplotlib axes to the fig_dir and register it in the report.

        Args:
            ax: matplotlib axes (or seaborn FacetGrid) to save.
            caption: short description shown as the report item body.
            header: longer title shown as the report item header.
            filename: base filename without extension or type suffix.
            type_s: sample selection label appended to the filename.
        """
        # one up because of the runs
        fig_dir = audeer.path(self.util.get_path("fig_dir"), "..")
        fig_plots = ax.figure
        # avoid warning
        # plt.tight_layout()
        basename = f"{filename}_{type_s}.{self.format}"
        # Truncate basename to PLOT_BASENAME_MAX_LEN to avoid OSError [Errno 36] on Linux
        if len(basename) > PLOT_BASENAME_MAX_LEN:
            ext = f".{self.format}"
            basename = basename[: PLOT_BASENAME_MAX_LEN - len(ext)] + ext
        img_path = os.path.join(fig_dir, basename)
        plt.savefig(img_path)
        plt.close(fig_plots)
        self.util.debug(f"Saved plot to {img_path}")
        self.context.report.add_item(
            ReportItem(
                Header.HEADER_EXPLORE,
                header,
                caption,
                img_path,
            )
        )

    def _check_binning(self, att, df):
        """Optionally discretize a continuous column into categories.

        Reads EXPL.{att}.bin_reals from config; if True, replaces the column
        with a binned version named ``{att}_binned``.

        Args:
            att: column name to check.
            df: DataFrame containing the column.

        Returns:
            Tuple of (possibly updated column name, possibly updated DataFrame).
        """
        bin_reals_att = self.util.config_val_bool("EXPL", f"{att}.bin_reals", False)
        if bin_reals_att:
            self.util.debug(f"binning continuous variable {att} to categories")
            att_new = f"{att}_binned"
            df[att_new] = self.util.continuous_to_categorical(df[att]).values
            att = att_new
        return att, df

    def _plot2cont_cat(self, df, cont1, cont2, cat, ylab):
        """Plot two continuous columns coloured by a categorical column.

        Args:
            df: DataFrame containing all three columns.
            cont1: name of the x-axis continuous column.
            cont2: name of the y-axis continuous column.
            cat: name of the categorical column used as hue.
            ylab: label used in the plot title.

        Returns:
            Tuple of (matplotlib axes, caption string).
        """
        plot_df = df[[cont1, cont2, cat]].copy()
        if cont2 == "class_label":
            plot_df = plot_df.rename(columns={cont2: self.target})
            cont2 = self.target
        if cont1 == "class_label":
            plot_df = plot_df.rename(columns={cont1: self.target})
            cont1 = self.target
        if cat == "class_label":
            plot_df = plot_df.rename(columns={cat: self.target})
            cat = self.target
        pearson = stats.pearsonr(plot_df[cont1], plot_df[cont2])
        # trunc to three digits
        pearson = int(pearson[0] * 1000) / 1000
        pearson_string = f"PCC: {pearson}"
        ccc_string = ""
        if self.with_ccc:
            ccc_val = ccc(plot_df[cont1], plot_df[cont2])
            ccc_val = int(ccc_val * 1000) / 1000
            ccc_string = f"CCC: {ccc_val}"
        ax = sns.lmplot(data=plot_df, x=cont1, y=cont2, hue=cat)
        caption = f"{ylab} {plot_df.shape[0]}. {pearson_string} {ccc_string}"
        ax.figure.suptitle(caption)
        return ax, caption

    def _plot2cont(self, df, col1, col2, ylab):
        """Plot the relationship between two continuous columns via linear regression.

        Args:
            df: DataFrame containing both columns.
            col1: name of the x-axis column.
            col2: name of the y-axis column.
            ylab: label used in the plot title.

        Returns:
            Tuple of (seaborn FacetGrid, caption string including Pearson r).
        """
        plot_df = df[[col1, col2]].copy()
        # rename "class_label" to the original target
        if col2 == "class_label":
            plot_df = plot_df.rename(columns={col2: self.target})
            col2 = self.target
        if col1 == "class_label":
            plot_df = plot_df.rename(columns={col1: self.target})
            col1 = self.target
        pearson = stats.pearsonr(plot_df[col1], plot_df[col2])
        # trunc to three digits
        pearson = int(pearson[0] * 1000) / 1000
        pearson_string = f"PCC: {pearson}"
        ccc_string = ""
        if self.with_ccc:
            ccc_val = ccc(plot_df[col1], plot_df[col2])
            ccc_val = int(ccc_val * 1000) / 1000
            ccc_string = f"CCC: {ccc_val}"
        ax = sns.lmplot(data=plot_df, x=col1, y=col2)
        caption = f"{ylab} {plot_df.shape[0]}. {pearson_string} {ccc_string}"
        ax.figure.suptitle(caption)
        return ax, caption

    def plotcatcont(self, df, cat_col, cont_col, xlab, ylab):
        """Plot a continuous column grouped by a categorical column (KDE or histogram).

        Uses EXPL.dist_type (default ``kde``) and PLOT.fill_areas to choose the
        plot style. Also computes and logs Cohen's d effect size per category.

        Args:
            df: DataFrame containing both columns.
            cat_col: name of the categorical grouping column.
            cont_col: name of the continuous column.
            xlab: x-axis label.
            ylab: label used in the plot title (typically the sample selection name).

        Returns:
            Tuple of (matplotlib axes or seaborn FacetGrid, caption string).
        """
        # rename "class_label" to the original target
        plot_df = df[[cat_col, cont_col]].copy()
        if cat_col == "class_label":
            plot_df = plot_df.rename(columns={cat_col: self.target})
            cat_col = self.target
        elif cont_col == "class_label":
            plot_df = plot_df.rename(columns={cont_col: self.target})
            cont_col = self.target
        dist_type = self.util.config_val("EXPL", "dist_type", "kde")
        fill_areas = self.util.config_val_bool("PLOT", "fill_areas", False)
        max_cat, cat_str, effect_results = su.get_effect_size(
            plot_df, cat_col, cont_col
        )
        self.util.debug(effect_results)
        self.util.print_results_to_store(
            f"cohens-d_{self.type_s}", str(effect_results) + "\n"
        )
        es = effect_results[max_cat]
        model_type = self.util.get_model_type()
        if dist_type == "hist" and model_type != "tree":
            ax = sns.histplot(plot_df, x=cont_col, hue=cat_col, kde=True)
            caption = f"{ylab} {plot_df.shape[0]}. {cat_str} ({max_cat}): {es}"
            ax.set_title(caption)
            ax.set_xlabel(f"{cont_col}")
            ax.set_ylabel(f"number of {ylab}")
        else:
            ax = sns.displot(
                plot_df,
                x=cont_col,
                hue=cat_col,
                kind="kde",
                fill=fill_areas,
                warn_singular=False,
            )
            ax.set(xlabel=f"{cont_col}")
            caption = f"{ylab} {plot_df.shape[0]}. {cat_str} ({max_cat}): {es}"
            ax.figure.suptitle(caption)
        return ax, caption

    def _plot2cat(self, df, col1, col2, xlab, ylab):
        """Plot the relationship between two categorical columns as a stacked bar chart.

        Uses a chi-squared test to report the association p-value in the caption.

        Args:
            df: DataFrame containing both columns.
            col1: name of the first categorical column (x-axis grouping).
            col2: name of the second categorical column (stacked bars / hue).
            xlab: x-axis label.
            ylab: label used in the plot title.

        Returns:
            Tuple of (matplotlib axes, caption string including chi2 p-value).
        """
        plot_df = df[[col1, col2]].copy()
        # rename "class_label" to the original target
        if col2 == "class_label":
            plot_df = plot_df.rename(columns={col2: self.target})
            col2 = self.target
        elif col1 == "class_label":
            plot_df = plot_df.rename(columns={col1: self.target})
            col1 = self.target
        crosstab = pd.crosstab(index=plot_df[col1], columns=plot_df[col2])
        p_val = float(stats.chi2_contingency(crosstab)[1])
        sig_str = su.p_value_to_string(p_val)
        caption = f"{ylab} {plot_df.shape[0]}. Chi2: {sig_str}"
        ax = (
            plot_df.groupby(col1, observed=False)[col2]
            .value_counts()
            .unstack()
            .plot(kind="bar", stacked=True, title=caption, rot=0)
        )
        ax.set_ylabel(f"number of {ylab}")
        ax.set_xlabel(xlab)
        res_dir = self.util.get_path("res_dir")
        if col1 == self.target:
            res_filename = audeer.path(res_dir, f"value_counts_{col1}_{col2}.txt")
        else:
            res_filename = audeer.path(res_dir, f"value_counts_{self.target}_{col1}-{col2}.txt")
        self.util.append_to_result_file(
            res_filename, f"chi2: {{'p_value': {p_val}, 'significance': '{sig_str}'}}"
        )
        return ax, caption

    def plot_durations(self, df, filename, sample_selection, caption=""):
        """Plot a histogram of audio durations coloured by class label.

        Args:
            df: DataFrame with a ``duration`` column and optionally ``class_label``.
            filename: base filename (without extension) for the saved image.
            sample_selection: label appended to the filename and used in the title.
            caption: optional report item caption; defaults to an empty string.
        """
        if df.empty:
            self.util.debug(f"no samples, skipping the plot of {filename}")
            return
        title = ""
        # one up because of the runs
        fig_dir = os.path.join(self.util.get_path("fig_dir"), "..")
        try:
            ax = sns.histplot(df, x="duration", hue="class_label", kde=True)
        except AttributeError as ae:
            self.util.warn(ae)
            ax = sns.histplot(df, x="duration", kde=True)
        except ValueError as error:
            self.util.warn(error)
            ax = sns.histplot(df, x="duration", kde=True)
        min = self.util.to_3_digits(df.duration.min())
        max = self.util.to_3_digits(df.duration.max())
        if self.titles:
            title = f"Duration distr. for {sample_selection} {df.shape[0]}. min={min}, max={max}"
            ax.set_title(title)
        ax.set_xlabel("duration")
        ax.set_ylabel("number of samples")
        fig = ax.figure
        # plt.tight_layout()
        img_path = os.path.join(fig_dir, f"{filename}_{sample_selection}.{self.format}")
        plt.savefig(img_path)
        plt.close(fig)
        self.util.debug(f"plotted durations to {img_path}")
        self.context.report.add_item(
            ReportItem(
                Header.HEADER_EXPLORE,
                caption,
                title,
                img_path,
            )
        )

    def plot_speakers(self, df, sample_selection):
        """Plot a pie chart of samples per speaker.

        Args:
            df: DataFrame with a ``speaker`` column.
            sample_selection: label appended to the filename and used in the title.
        """
        filename = "speakers"
        caption = "speakers"
        # one up because of the runs
        fig_dir = os.path.join(self.util.get_path("fig_dir"), "..")
        sns.set_style("whitegrid")  # Set style for chart
        ax = df["speaker"].value_counts().plot(kind="pie", autopct="%1.1f%%")
        if self.titles:
            title = f"Speaker distr. for {sample_selection} {df.shape[0]}."
            ax.set_title(title)
        fig = ax.figure
        # plt.tight_layout()
        img_path = os.path.join(fig_dir, f"{filename}_{sample_selection}.{self.format}")
        plt.savefig(img_path)
        plt.close(fig)
        self.util.debug(f"plotted speakers to {img_path}")
        self.context.report.add_item(
            ReportItem(
                Header.HEADER_EXPLORE,
                caption,
                title,
                img_path,
            )
        )

    def describe_df(self, name, df, target, filename):
        """Make a stacked barplot of samples and speakers per sex and target values. speaker, gender and target columns must be present"""
        fig_dir = self.util.get_path("fig_dir")  # + "../"  # one up because of the runs
        sampl_num = df.shape[0]
        sex_col = "gender"
        if target == "gender":
            sex_col = "class_label"
        if self.util.exp_is_classification() and target != "gender":
            target = "class_label"
        if df.is_labeled:
            if df.got_gender and df.got_speaker:
                spkr_num = df.speaker.nunique()
                female_smpl_num = df[df[sex_col] == "female"].shape[0]
                male_smpl_num = df[df[sex_col] == "male"].shape[0]
                self.util.debug(
                    f"plotting {name}: # samples: {sampl_num} (f:"
                    f" {female_smpl_num}, m: "
                    + f"{male_smpl_num}), # speakers: {spkr_num}"
                )
                # fig, axes = plt.subplots(nrows=1, ncols=2)
                fig, axes = plt.subplots(nrows=1, ncols=1)
                # df.groupby(target)['gender'].value_counts().unstack().plot(kind='bar', stacked=True, ax=axes[0], \
                #     title=f'samples ({sampl_num})')
                df.groupby(target)["gender"].value_counts().unstack().plot(
                    kind="bar", stacked=True, title=f"samples ({sampl_num})"
                )
                # df.groupby(target)['speaker'].nunique().plot(kind='bar', ax=axes[1], title=f'speakers ({spkr_num})')
            else:
                self.util.debug(f"plotting {name}: # samples: {sampl_num}")
                fig, axes = plt.subplots(nrows=1, ncols=1)
                df[target].value_counts().plot(
                    kind="bar", ax=axes, title=f"samples ({sampl_num})"
                )
            # plt.tight_layout()
            img_path = os.path.join(fig_dir, f"{filename}.{self.format}")
            plt.savefig(img_path)
            fig.clear()
            plt.close(fig)
            self.context.report.add_item(
                ReportItem(
                    Header.HEADER_EXPLORE,
                    f"Overview on {df.shape[0]} samples",
                    "",
                    img_path,
                )
            )

    def scatter_plot(self, feats, label_df, label, dimred_type):
        """Reduce features to 2-D or 3-D and produce a labelled scatter plot.

        Supports EXPL.scatter.dim = 2 or 3 and dimred_type values ``tsne``,
        ``umap``, and ``pca``.

        Args:
            feats: DataFrame of feature values (samples × features).
            label_df: DataFrame containing the label column.
            label: column name in label_df used as the hue / colour.
            dimred_type: dimensionality reduction method (``tsne``, ``umap``, ``pca``).
        """
        dim_num = int(self.util.config_val("EXPL", "scatter.dim", 2))
        # one up because of the runs (for explore module)
        fig_dir = os.path.join(self.util.get_path("fig_dir"), "..")
        sample_selection = self.util.config_val("EXP", "sample_selection", "all")
        exp_name = self.util.get_name()
        filename = f"{label}_{exp_name}_{self.util.get_feattype_name()}_{sample_selection}_{dimred_type}_{str(dim_num)}d"
        filename = os.path.join(fig_dir, f"{filename}.{self.format}")
        self.util.debug(f"computing {dimred_type}, this might take a while...")
        data = None
        labels = label_df[label]
        if dimred_type == "tsne":
            data = self.getTsne(feats, dim_num)
        else:
            if dimred_type == "umap":
                import umap

                y = umap.UMAP(
                    n_neighbors=10,
                    random_state=0,
                    n_components=dim_num,
                ).fit_transform(feats.values)
            elif dimred_type == "pca":
                from sklearn.decomposition import PCA
                from sklearn.preprocessing import StandardScaler

                scaler = StandardScaler()
                pca = PCA(n_components=dim_num)
                y = pca.fit_transform(scaler.fit_transform(feats.values))
            else:
                self.util.error(
                    f"no such dimensionality reduction function: {dimred_type}"
                )
            if dim_num == 2:
                columns = ["Dim_1", "Dim_2"]
            elif dim_num == 3:
                columns = ["Dim_1", "Dim_2", "Dim_3"]
            else:
                self.util.error(f"wrong dimension number: {dim_num}")
            data = pd.DataFrame(
                y,
                feats.index,
                columns=columns,
            )

        if dim_num == 2:
            plot_data = np.vstack((data.T, labels)).T
            plot_df = pd.DataFrame(data=plot_data, columns=("Dim_1", "Dim_2", "label"))
            # plt.tight_layout()
            ax = (
                sns.FacetGrid(plot_df, hue="label", height=6)
                .map(plt.scatter, "Dim_1", "Dim_2")
                .add_legend()
            )
        elif dim_num == 3:
            from mpl_toolkits.mplot3d import Axes3D
            from sklearn.preprocessing import LabelEncoder

            le = LabelEncoder()

            labels_e = le.fit_transform(labels)
            plot_data = np.vstack((data.T, labels_e)).T
            plot_df = pd.DataFrame(
                data=plot_data, columns=("Dim_1", "Dim_2", "Dim_3", "label")
            )
            # plt.tight_layout()
            # axes instance
            fig = plt.figure(figsize=(6, 6))
            ax = Axes3D(fig, auto_add_to_figure=False)
            fig.add_axes(ax)
            # get colormap from seaborn
            # cmap = ListedColormap(sns.color_palette("hsv", 256).as_hex())
            color_dict = {
                0: "red",
                1: "blue",
                2: "green",
                3: "yellow",
                4: "purple",
                5: "#ff69b4",
                6: "black",
                7: "cyan",
                8: "magenta",
                9: "#faebd7",
                10: "#2e8b57",
                11: "#eeefff",
                12: "#da70d6",
                13: "#ff7f50",
                14: "#cd853f",
                15: "#bc8f8f",
                16: "#5f9ea0",
                17: "#daa520",
            }
            # plot
            # make the numbers bigger so they can be used as distinguishable colors
            labels_ex = [color_dict[xi] for xi in labels_e]
            sc = ax.scatter(
                plot_df.Dim_1,
                plot_df.Dim_2,
                plot_df.Dim_3,
                s=40,
                c=labels_ex,
                marker="o",
                # cmap=cmap,
                alpha=1,
            )
            ax.set_xlabel("Dim_1")
            ax.set_ylabel("Dim_2")
            ax.set_zlabel("Dim_3")
            # legend
            plt.legend(*sc.legend_elements(), bbox_to_anchor=(1.05, 1), loc=2)
        else:
            self.util.error(f"wrong dimension number: {dim_num}")
        fig = ax.figure
        plt.savefig(filename)
        self.util.debug(f"plotted {dimred_type} scatter plot to {filename}")
        fig.clear()
        plt.close(fig)
        self.context.report.add_item(
            ReportItem(
                Header.HEADER_EXPLORE,
                "Scatter plot",
                f"using {dimred_type}",
                filename,
            )
        )

    def getTsne(self, feats, dim_num, perplexity=30, learning_rate=200):
        """Make a TSNE plot to see whether features are useful for classification"""
        model = TSNE(
            n_components=dim_num,
            random_state=0,
            perplexity=perplexity,
            learning_rate=learning_rate,
        )
        tsne_data = model.fit_transform(feats)
        return tsne_data

    def plot_feature(self, title, feature, label, df_labels, df_features):
        """Plot the distribution of a single feature grouped by a label column.

        For categorical labels, produces a violin/box/bar/strip/swarm plot and
        runs Kruskal-Wallis + pairwise t-tests, saving results to the res folder.
        For continuous labels, delegates to _plot2cont.

        Args:
            title: sample selection label used in the filename and plot title.
            feature: feature column name in df_features to plot.
            label: grouping column name in df_labels (typically ``class_label``).
            df_labels: DataFrame containing the label (and optional gender) column.
            df_features: DataFrame containing the feature columns.
        """
        # remove fullstops in the name
        feature_name = str(feature).replace(".", "-")
        # which kind of plot? PLOT.kind only applies to categorical labels;
        # continuous labels always get a scatter/regression plot (_plot2cont)
        if self.util.is_categorical(df_labels[label]):
            kind = self.util.config_val("PLOT", "kind", "violin")
        else:
            kind = "scatter"
        # one up because of the runs
        fig_dir = audeer.path(self.util.get_path("fig_dir"), "..")
        filename = audeer.path(
            fig_dir, f"feat_dist_{title}_{feature_name}_{kind}.{self.format}"
        )
        # a file to store the statistical test results for this feature
        res_dir = self.util.get_path("res_dir")
        res_filename = audeer.path(
            res_dir, f"feat_dist_{title}_{feature_name}.txt"
        )
 
        ignore_gender = self.util.config_val_bool("EXPL", "ignore_gender", False)
        sample_num = df_labels.shape[0]
        if self.util.is_categorical(df_labels[label]):
            cat_num = df_labels[label].nunique()
            if (
                "gender" in df_labels
                and df_labels["gender"].notna().any()
                and not ignore_gender
            ):
                # plot distribution for each gender in parallel violin plots
                df_plot = pd.DataFrame(
                    {
                        label: df_labels[label].values,
                        feature: df_features[feature].values,
                        "gender": df_labels["gender"].values,
                    },
                    index=df_labels.index,
                )
                if kind == "violin":
                    ax = sns.violinplot(
                        data=df_plot, x=label, y=feature, hue="gender", split=True
                    )
                elif kind == "box":
                    ax = sns.boxplot(
                        data=df_plot, x=label, y=feature, hue="gender"
                    )
                elif kind == "bar":
                    ax = sns.barplot(
                        data=df_plot, x=label, y=feature, hue="gender", errorbar=None
                    )
                    # get the mean values of the feature per label
                    mean_values_male = df_plot[df_plot["gender"] == "male"].groupby(label, observed=True)[feature].mean()
                    mean_values_female = df_plot[df_plot["gender"] == "female"].groupby(label, observed=True)[feature].mean()
                    # scale the y axis to 10 % lower and higher than the max and min of the feature for better visualization
                    mean_values = pd.concat([mean_values_male, mean_values_female])
                    min_val = mean_values.min()
                    max_val = mean_values.max()
                    ax.set_ylim(min_val - 0.1 * abs(min_val), max_val + 0.05 * abs(max_val))
                elif kind == "strip":
                    ax = sns.stripplot(
                        data=df_plot, x=label, y=feature, hue="gender"
                    )
                elif kind == "swarm":
                    ax = sns.swarmplot(
                        data=df_plot, x=label, y=feature, hue="gender"
                    )
                else:
                    self.util.error(f"unknown plot kind: {kind}")
            else:
                df_plot = pd.DataFrame(
                    {label: df_labels[label], feature: df_features[feature]}
                )
                if kind == "violin":
                    ax = sns.violinplot(data=df_plot, x=label, y=feature)
                elif kind == "box":
                    ax = sns.boxplot(data=df_plot, x=label, y=feature)
                elif kind == "bar":
                    ax = sns.barplot(data=df_plot, x=label, y=feature, errorbar=None)
                    # scale the y axis to 10 % lower and higher than the max and min of the feature for better visualization
                    # get the mean values of the feature per label
                    mean_values = df_plot.groupby(label, observed=True)[feature].mean()
                    min_val = mean_values.min()
                    max = mean_values.max()
                    ax.set_ylim(min_val - 0.1 * abs(min_val), max + 0.05 * abs(max))
                elif kind == "strip":
                    ax = sns.stripplot(data=df_plot, x=label, y=feature)
                elif kind == "swarm":
                    ax = sns.swarmplot(data=df_plot, x=label, y=feature)
                else:
                    self.util.error(f"unknown plot kind: {kind}")
            val_dict, mean_featnum = self.util.df_to_categorical_dict(
                df_plot, label, feature
            )
            pairwise_results, overall_results = self._find_most_significant_difference_safe(
                val_dict, mean_featnum, f"{label}/{feature}"
            )
            # 'approach', 'combo', test statistic, 'p_value', 'significance','all_results'
            if overall_results is not None:
                self.util.append_to_result_file(
                    res_filename,
                    f"overall: {overall_results['all_results']}",
                )
                if self.print_stats:
                    self.util.debug(
                        f"overall results for {feature_name} from statistical test: {overall_results['all_results']}"
                    )
            if pairwise_results is not None:
                self.util.append_to_result_file(
                    res_filename,
                    f"pairwise: {pairwise_results['all_results']}",
                )
                if self.print_stats:
                    self.util.debug(
                        f"pairwise results from statistical test: {pairwise_results['all_results']}"
                    )
            label = self.util.config_val("DATA", "target", "class_label")
            if self.titles:
                base_title = f"{title} samples ({sample_num})"
                # _find_most_significant_difference_safe() (GH #462/#461
                # review) can legitimately return (None, None), or
                # overall_results alone as None even with pairwise_results
                # present: it only runs Kruskal-Wallis when the *actual*
                # usable group count (after dropping empty groups) is > 2,
                # which can differ from the original cat_num (review) --
                # e.g. 3 categories but one ends up empty still has a
                # valid 2-group pairwise comparison. So the title is
                # chosen from what was actually returned, not from
                # cat_num, and each result is only dereferenced once it's
                # confirmed present.
                if overall_results is not None and pairwise_results is not None:
                    title = (
                        f"{base_title}\n"
                        + f"{overall_results['approach']}: {overall_results['combo']}:"
                        f"{overall_results['significance']})\n"
                        + f"{pairwise_results['approach']}: {pairwise_results['combo']}:"
                        f"{pairwise_results['significance']})"
                    )
                elif pairwise_results is not None:
                    title = (
                        f"{base_title}\n"
                        + f"{pairwise_results['approach']}: {pairwise_results['combo']}:"
                        f"{pairwise_results['significance']})"
                    )
                else:
                    title = base_title

                ax.set(title=title, xlabel=label)
            else:
                ax.set(xlabel=label)
        else:
            plot_df = pd.concat([df_labels, df_features], axis=1)
            ax, caption = self._plot2cont(plot_df, label, feature, feature)
        self.util.append_to_result_file(
            res_filename, title + "\n",
        )
        fig = ax.figure
        plt.tight_layout()
        self.util.debug(f"plotted feature distribution to {filename}")
        plt.savefig(filename)
        fig.clear()
        plt.close(fig)
        caption = f"Feature plot for feature {feature}"
        content = caption
        self.context.report.add_item(
            ReportItem(
                Header.HEADER_EXPLORE,
                caption,
                content,
                filename,
            )
        )

    def plot_feature_speaker(self, title, feature, label, df_labels, df_features):
        """Like plot_feature(), but aggregated by speaker instead of one
        row per sample (GH #459 item 5(c)): one row per (speaker, label)
        for a classification target, or one row per speaker (label and
        feature both averaged) for a regression target -- see the
        exp_is_classification() branch below for why they differ.

        Many segments per speaker make every feature come out "highly
        significant" in the Kruskal-Wallis/pairwise tests regardless of
        real effect size (e.g. 2897 segments across 116 speakers). This
        mirrors the existing value_counts speaker-level precedent
        (plot_distributions_speaker(), which reuses plot_distributions() on
        a deduped df) -- unlike that df, though, a continuous feature's
        first sample doesn't represent the speaker, so this aggregates by
        mean rather than by `.head(1)`.

        The aggregated frame carries no gender column, so the delegated
        plot_feature() call always takes its no-gender branch.
        """
        if "speaker" not in df_labels.columns:
            self.util.warn(
                f"plot_feature_speaker: no speaker ids available for "
                f"{feature}, nothing to plot"
            )
            return
        # Align by index rather than position (review on #468):
        # FEATS.nan_strategy=drop can remove rows from df_features while
        # df_labels is unchanged, so the two can differ in length/order.
        # Passing Series (not .values arrays) lets pd.DataFrame's
        # constructor align them by index -- a row present in df_labels
        # but dropped from df_features becomes NaN in `feature` instead of
        # a length-mismatch crash (or a silent positional misalignment, if
        # lengths just happened to match).
        common_index = df_labels.index.intersection(df_features.index)
        df_plot = pd.DataFrame(
            {
                "speaker": df_labels.loc[common_index, "speaker"],
                label: df_labels.loc[common_index, label],
                feature: df_features.loc[common_index, feature],
            }
        ).dropna(subset=["speaker"])
        if df_plot.empty:
            self.util.warn(
                f"plot_feature_speaker: no usable speaker ids for "
                f"{feature}, nothing to plot"
            )
            return
        if self.util.exp_is_classification():
            # label is a discrete class: group by (speaker, label) so a
            # within-speaker design (a speaker with samples of more than
            # one class) still gets one row per class it contributed to,
            # not collapsed into a single speaker-wide mean.
            grouped = (
                df_plot.groupby(["speaker", label], observed=True)[feature]
                .mean()
                .reset_index()
            )
            # plot_feature() decides categorical-vs-continuous from
            # dtype, not EXP.type (review on #468) -- a numeric-coded
            # classification label (e.g. int 0/1) would otherwise take
            # the regression/scatter path there, the same ambiguity
            # _dedupe_speakers_for_distribution() already resolves via
            # exp_is_classification() for the value_counts speaker plot.
            # Converting to strings preserves the real class values while
            # making plot_feature()'s own dtype check come out right.
            grouped[label] = grouped[label].astype(str)
        else:
            # label is a continuous target: it varies per sample even
            # within one speaker, so grouping by (speaker, label) as
            # above would barely aggregate anything (review on #468 --
            # each distinct label value stays its own group, still
            # effectively segment-level). Average both label and feature
            # per speaker instead.
            grouped = (
                df_plot.groupby("speaker", observed=True)[[label, feature]]
                .mean()
                .reset_index()
            )
            if len(grouped) < 2:
                # _plot2cont()'s stats.pearsonr() needs at least two
                # points (review on #468) -- a dataset with only one
                # usable speaker left after aggregation would otherwise
                # raise instead of just skipping this one plot.
                self.util.warn(
                    f"plot_feature_speaker: only {len(grouped)} usable "
                    f"speaker(s) for {feature}, need at least 2 for a "
                    "regression plot -- skipping"
                )
                return
        self.plot_feature(
            f"{title}_speaker",
            feature,
            label,
            grouped[["speaker", label]],
            grouped[[feature]],
        )

    def regplot(self, reglist, labels, features):
        """Plot a regression (or bubble) scatter plot between two features.

        reglist must have 2 or 3 elements: [feat_x, feat_y] or
        [feat_x, feat_y, cat_var]. When cat_var is categorical a seaborn pairplot
        is used; when continuous, a bubble plot coloured by cat_var.

        Args:
            reglist: list of 2–3 feature/column names from EXPL.regplot config.
            labels: DataFrame containing class_label and speaker columns.
            features: DataFrame of feature values used as x and y axes.
        """
        title = "regplot"
        if len(reglist) > 1 and len(reglist) < 4:
            if len(reglist) == 2:
                cat_var = "class_label"
            else:
                cat_var = reglist[2]
            # remove fullstops in the name
            feat_x = str(reglist[0]).replace(".", "-")
            feat_y = str(reglist[1]).replace(".", "-")
            # one up because of the runs
            fig_dir = audeer.path(self.util.get_path("fig_dir"), "..")
            filename = audeer.path(
                fig_dir, f"{title}_{feat_x}-{feat_y}-{cat_var}.{self.format}"
            )
            try:
                if self.util.is_categorical(labels[cat_var]):
                    plot_df = features[[feat_x, feat_y]]
                    plot_df = pd.concat([plot_df, labels[cat_var]], axis=1)
                    # ax = sns.scatterplot(data=plot_df, x=feat_x, y=feat_y, hue=cat_var)
                    ax = sns.pairplot(
                        data=plot_df,
                        x_vars=feat_x,
                        y_vars=feat_y,
                        hue=cat_var,
                        kind="reg",
                        height=7,
                    )
                else:
                    bubble_sizes = self.util.scale_to_range(
                        labels[cat_var].values, new_min=5, new_max=50
                    )
                    # bubble_sizes = labels[cat_var].values
                    plot_df = features[[feat_x, feat_y]]
                    plot_df = pd.concat([plot_df, labels[cat_var]], axis=1)
                    # Add bubble sizes to DataFrame for seaborn
                    plot_df["bubble_size"] = bubble_sizes
                    # Create scatter plot with seaborn
                    plot_df[cat_var] = plot_df[cat_var].astype(float)
                    ax = sns.scatterplot(
                        data=plot_df,
                        x=feat_x,
                        y=feat_y,
                        size="bubble_size",
                        sizes=(5, 50),  # min and max bubble sizes
                        hue=cat_var,  # color by third variable
                        palette="viridis",
                        alpha=0.6,
                        edgecolor="black",
                        linewidth=0.5,
                    )
                    # Remove size legend, keep only color legend
                    handles, bub_labels = ax.get_legend_handles_labels()
                    # Find where size legend starts (typically after title "bubble_size")
                    if "bubble_size" in bub_labels:
                        idx = bub_labels.index("bubble_size")
                        # Keep only handles/labels before the size legend section
                        ax.legend(handles[:idx], bub_labels[:idx])

                    plt.xlabel(feat_x, fontsize=12)
                    plt.ylabel(feat_y, fontsize=12)
                    # plt.title('Bubble Plot with Seaborn\n(Bubble size represents feature_3)', fontsize=14)
                    plt.grid(True, alpha=0.3)
            except KeyError as ke:
                r = re.compile(f".*{re.escape(ke.args[0])}.*")
                s_list = list(filter(r.match, features.columns))
                self.util.error(
                    f"regplot feature not found: {ke}\nDid you mean {s_list} ?"
                )
            pearson = stats.pearsonr(features[feat_x], features[feat_y])
            # trunc to three digits
            pearson = int(pearson[0] * 1000) / 1000
            pearson_string = f"PCC: {pearson}"

            if self.print_stats:
                import statsmodels.formula.api as smf

                # ... add "emotion" and "speaker" column to MLD feature table
                data_df = features
                data_df[self.target] = labels["class_label"].values
                data_df["speaker"] = labels["speaker"].values
                model = smf.mixedlm(
                    f"{feat_x} ~ {self.target} * {feat_y}",
                    data_df,
                    groups=data_df["speaker"],
                )
                result = model.fit()
                self.util.debug(result.summary())
            if self.titles:
                title = f"{title} samples ({features.shape[0]})\n" + f"{pearson_string}"
                ax.set(title=title)

            fig = ax.figure
            plt.tight_layout()
            plt.savefig(filename)
            self.util.debug(f"saved regplot to {filename}")
            fig.clear()
            plt.close(fig)

    def plot_tree(self, model, features):
        """Plot a sklearn decision-tree diagram and save it to the fig_dir.

        Args:
            model: fitted sklearn DecisionTreeClassifier or DecisionTreeRegressor.
            features: DataFrame whose column names are used as feature labels.
        """
        from sklearn import tree

        ax = plt.gca()
        ax.figure.set_size_inches(100, 60)
        #        tree.plot_tree(model, ax = ax)
        tree.plot_tree(model, feature_names=list(features.columns), ax=ax)
        # plt.tight_layout()
        # print(ax)
        # one up because of the runs
        fig_dir = os.path.join(self.util.get_path("fig_dir"), "..")
        exp_name = self.util.get_exp_name(only_data=True)
        filename = os.path.join(fig_dir, f"{exp_name}EXPL_tree-plot.{self.format}")
        fig = ax.figure
        fig.savefig(filename)
        fig.clear()
        plt.close(fig)
        self.context.report.add_item(
            ReportItem(
                Header.HEADER_EXPLORE,
                "Tree plot",
                "for feature importance",
                filename,
            )
        )
