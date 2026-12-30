# dataset.py
import ast
import os
import os.path
from random import sample

import audformat
import numpy as np
import pandas as pd

from nkululeko.constants import COL_AGE, COL_SEX, COL_SPEAKER
from nkululeko.experiment_context import ContextAware
from nkululeko.filter_data import DataFilter
from nkululeko.plots import Plots
from nkululeko.reporting.report_item import ReportItem
from nkululeko.utils.dataframe import latest_source_csv_mtime, should_reuse_split
from nkululeko.utils.targets import get_multi_targets
from nkululeko.utils.util import Util, parse_bool


class Dataset(ContextAware):
    """Class to represent datasets"""

    name = ""  # An identifier for the dataset
    config = None  # The configuration
    db = None  # The database object
    df = None  # The whole dataframe
    df_train = None  # The training split
    df_test = None  # The evaluation split

    def __init__(self, name, context=None):
        """Constructor setting up name and configuration"""
        self.name = name
        self.util = Util("dataset", context=context)
        self.context = self.util.context
        self.target = self.util.config_val("DATA", "target", None)
        self.plot = Plots(context=self.context)
        self.limit = int(self.util.config_val_data(self.name, "limit", 0))
        self.is_labeled, self.got_speaker, self.got_gender, self.got_age = (
            False,
            False,
            False,
            False,
        )
        self.split3 = self.context.split3
        self.feats = None

    def _get_tables(self):
        tables = []
        targets = self.util.config_val_data(self.name, "target_tables", False)
        if targets:
            target_tables = ast.literal_eval(targets)
            tables += target_tables
        files = self.util.config_val_data(self.name, "files_tables", False)
        if files:
            files_tables = ast.literal_eval(files)
            tables += files_tables
        tests = self.util.config_val_data(self.name, "test_tables", False)
        if tests:
            test_tables = ast.literal_eval(tests)
            tables += test_tables
        trains = self.util.config_val_data(self.name, "train_tables", False)
        if trains:
            train_tables = ast.literal_eval(trains)
            tables += train_tables
        devs = self.util.config_val_data(self.name, "dev_tables", False)
        if devs:
            dev_tables = ast.literal_eval(devs)
            tables += dev_tables
        return tables

    def _load_db(self):
        root = self.util.config_val_data(self.name, "", "")
        self.util.debug(f"{self.name}: loading from {root}")
        try:
            self.db = audformat.Database.load(root)
        except FileNotFoundError:
            self.util.error(f"{self.name}: no audformat database found at {root}")
        return root

    def _check_original_target(self, target):
        rename_cols = self.util.config_val_data(self.name, "colnames", False)
        if rename_cols:
            col_dict = ast.literal_eval(rename_cols)
            if target in col_dict.values():
                for key in col_dict.keys():
                    if col_dict[key] == target:
                        return key
        return target

    def _check_cols(self, df):
        rename_cols = self.util.config_val_data(self.name, "colnames", False)
        if rename_cols:
            col_dict = ast.literal_eval(rename_cols)
            # df = df.rename(columns=col_dict)
            for key in col_dict.keys():
                if key in df.columns:
                    df = df.rename(columns={key: col_dict[key]})
                    self.util.debug(f"renamed data column {key} to {col_dict[key]}")
                else:
                    self.util.warn(
                        f"column {key} not found in {self.name} database, "
                        "not renaming it"
                    )
        return df

    def _drop_or_fill_missing(self, df):
        """Only require the target to be non-null (GH #455, #461).

        A blanket ``dropna()`` silently dropped every row missing *any*
        auto-probed demographic column (age/gender/speaker), which can
        exclude an entire source database with no error or row-count
        logged, if that database simply lacks a demographic scheme.
        Other columns keep their real ``NaN`` values instead -- an
        earlier version of this fix filled them with the literal string
        "na", but that broke on Categorical-dtype scheme columns, changed
        numeric columns to object dtype, and made every missing speaker
        collapse into one fake "na" speaker for speaker-based splitting.
        Real NaN needs no special-casing by any downstream consumer.
        """
        if self.col_label is None or self.col_label not in df.columns:
            # No target to require non-null for (e.g. unlabeled/predict-only
            # loading with no columns at all) -- nothing should be dropped
            # on that basis either. This used to fall back to a blanket
            # dropna(), silently reintroducing the #455 bug for exactly the
            # unlabeled-data paths where it's easiest to miss (GH #461).
            return df

        before = df.shape[0]
        df = df.dropna(subset=[self.col_label]).copy()
        after = df.shape[0]
        if after < before:
            self.util.debug(
                f"{self.name}: dropped {before - after} samples with "
                f"missing target '{self.col_label}' (kept {after})"
            )
        other_cols = [c for c in df.columns if c != self.col_label]
        na_counts = {c: int(n) for c in other_cols if (n := df[c].isna().sum())}
        if na_counts:
            self.util.debug(
                f"{self.name}: missing (NaN) values kept in: {na_counts}"
            )
        return df

    def _get_columns(self, db: audformat.Database):
        columns = self.util.config_val_data(self.name, "columns", False)
        if columns:
            columns = ast.literal_eval(columns)
        else:
            columns = []
        # Probe for standard columns, handling missing schemas gracefully;
        # with several targets, this database may lack any but the first one
        probed = [COL_AGE, COL_SEX, COL_SPEAKER]
        for target in get_multi_targets(self.context)[1:]:
            probed.append(self._check_original_target(target))
        for col in probed:
            if col not in columns:
                try:
                    df = db.get(col)
                    if not df.empty:
                        columns.append(col)
                except (KeyError, audformat.core.errors.BadKeyError):
                    # Column/scheme not defined in this database
                    pass
        self.util.debug(f"{self.name}: loading columns: {columns}")
        return columns

    def _prepare_targets(self, df):
        """With several targets, drop the samples without a label for the
        first one. Does nothing for a single target.

        The others are only there to help with the first one, so they may lack
        labels: for some samples, or for a whole database. In that case the
        column is added after the split (Datasplitter), because the split must
        not depend on the other targets, e.g. on an empty speaker column.
        """
        targets = get_multi_targets(self.context)
        if not targets or df.shape[0] == 0:
            return df
        if self.target not in df.columns:
            self.util.error(
                f"{self.name}: no column for the target '{self.target}', found: "
                f"{list(df.columns)}"
            )
        labeled = df[self.target].notna()
        if not labeled.all():
            self.util.warn(
                f"{self.name}: dropped {(~labeled).sum()} of {df.shape[0]} samples "
                f"without a label for '{self.target}'"
            )
        df = df[labeled].copy()
        for target in targets[1:]:
            if target not in df.columns:
                self.util.warn(f"{self.name}: no labels for target '{target}'")
        return df

    def _report_load(self):
        speaker_num = 0
        if self.got_speaker:
            speaker_num = self.df.speaker.nunique()
        r_string = (
            f"{self.name}: loaded with {self.df.shape[0]} samples: got targets:"
            f" {self.is_labeled}, got speakers:"
            f" {self.got_speaker} ({speaker_num}), got sexes: {self.got_gender}"
        )
        self.util.debug(r_string)
        if self.context.report.initial:
            self.context.report.add_item(ReportItem("Data", "Load report", r_string))
            self.context.report.initial = False

    def _autodetect_experiment_type(self, df):
        """Auto-detect the experiment type from the label column.

        When the labels look numeric and no experiment type is configured
        explicitly, set ``[EXP] type`` to ``regression``. When a non-regression
        type is configured explicitly, respect it and emit a warning naming the
        label column that triggered the detection, instead of silently
        overwriting the user's configuration.
        """
        if not self.util.is_numeric(df[self.col_label]):
            return
        user_type = self.util.config_val("EXP", "type", None)
        if user_type is None:
            self.context.config["EXP"]["type"] = "regression"
        elif user_type != "regression":
            self.util.warn(
                f"{self.name}: Configured [EXP] type={user_type} but label "
                f"column '{self.col_label}' looks like regression. Respecting "
                f"configured type. Verify your data or type configuration if "
                f"this is unintended."
            )

    def load(self):
        """Load the dataframe with files, speakers and task labels"""
        self.root = self._load_db()
        tables = self._get_tables()
        # map the audio file paths
        self.db.map_files(lambda x: os.path.join(self.root, x))
        # The label for the target column
        columns = self._get_columns(self.db)
        self.col_label = self.util.config_val_data(self.name, "label", self.target)
        self.col_label = self._check_original_target(self.col_label)
        if self.col_label is None:
            if columns:
                self.col_label = columns[0]
                self.target = self.col_label
                self.context.config["DATA"]["target"] = self.target
                # Warn about automatic target selection which might pick wrong column
                self.util.warn(
                    f"{self.name}: No target specified, automatically selected '{self.col_label}' "
                    f"from available columns {columns}. To avoid unintended behavior, explicitly "
                    f"set 'DATA.target' or '{self.name}.label' in your configuration."
                )
                df = self.db.get(self.col_label, columns)
                self._autodetect_experiment_type(df)
            else:
                df = pd.DataFrame(index=self.db.files)
        elif len(tables) > 0:
            self.util.debug(f"{self.name}: using tables: {tables}")
            if columns:
                df = self.db.get(self.col_label, columns, tables=tables)
                if df.empty:
                    self.util.error(
                        f"{self.name}: target '{self.col_label}' not found in "
                        f"tables {tables}. Consider setting "
                        f"'{self.name}.target_tables' explicitly."
                    )
            else:
                df = self.db.get(self.col_label, tables=tables)
        else:
            if columns:
                df = self.db.get(self.col_label, columns)
            else:
                df = self.db.get(self.col_label)
        df = self._drop_or_fill_missing(df)
        # check if columns should be renamed
        df = self._check_cols(df)
        self.col_label = self.util.config_val_data(self.name, "label", self.target)
        self.is_labeled = self.target in df
        self.got_gender = COL_SEX in df
        self.got_age = COL_AGE in df
        self.got_speaker = COL_SPEAKER in df
        if df.shape[0] > 0 and self.target is None:
            self.df = df
            return
        if df.shape[0] == 0:
            self.util.error(
                f"{self.name}: no data found in database for tables {tables}"
            )
        if self.is_labeled:
            # remember the target in case they get labelencoded later
            df["class_label"] = df[self.target]

        self.map_continuous_classification(df)
        self.df = df
        self._report_load()

    def prepare(self):
        # ensure segmented index
        self.df = self.util.make_segmented_index(self.df)
        self.df = self._prepare_targets(self.df)
        self.util.copy_flags(self, self.df)
        # check the type of numeric targets
        if not self.util.exp_is_classification():
            self.df[self.target] = self.df[self.target].astype(float)
            for target in get_multi_targets(self.context)[1:]:
                if target not in self.df.columns:
                    continue
                try:
                    self.df[target] = self.df[target].astype(float)
                except ValueError as e:
                    self.util.error(
                        f"{self.name}: target '{target}' is not numeric, but all "
                        f"targets of a regression experiment must be: {e}"
                    )
        # add duration
        if "duration" not in self.df:
            start = self.df.index.get_level_values(1)
            end = self.df.index.get_level_values(2)
            self.df["duration"] = (end - start).total_seconds()
        elif self.df.duration.dtype == "timedelta64[ns]":
            self.df["duration"] = self.df["duration"].map(lambda x: x.total_seconds())

        # All configured datasets, not just this one (review on #468):
        # Datasplitter.fill_train_and_tests() decides whether to rebuild
        # the combined split based on every configured dataset's source
        # file, so checking only self.name here could disagree with it --
        # e.g. dataset B's CSV changed but A's didn't, so A would skip its
        # own required/DataFilter rules here assuming the cache holds,
        # while Datasplitter rebuilds the combined split anyway (because B
        # changed) and silently includes A's unfiltered rows in it.
        all_dataset_names = ast.literal_eval(self.util.config["DATA"]["databases"])
        source_mtime = latest_source_csv_mtime(all_dataset_names, self.util)
        if should_reuse_split(
            self.util,
            self.context.split3,
            source_mtime=source_mtime,
            targets=get_multi_targets(self.context),
        ):
            # A cached train/dev/test split is about to be reused verbatim
            # (see Datasplitter.fill_train_and_tests). Filtering self.df
            # here -- especially limit_samples/limit_speakers, which pick a
            # fresh *random* subsample every call -- would leave self.df
            # reflecting a different sample than the one the cached split
            # was actually computed from, silently breaking the
            # feats/labels alignment done later in extract_feats(). Skip it
            # entirely so self.df stays a superset of whatever was cached.
            self.util.debug(
                f"{self.name}: reusing a cached split -- skipping "
                "per-dataset filters so self.df stays consistent with it"
            )
        else:
            # Perform some filtering if desired
            required = self.util.config_val_data(self.name, "required", False)
            if required:
                pre = self.df.shape[0]
                self.df = self.df[self.df[required].notna()]
                post = self.df.shape[0]
                self.util.debug(
                    f"{self.name}: kept {post} samples with {required} (from {pre},"
                    f" filtered {pre - post})"
                )

            datafilter = DataFilter(self.df, context=self.context)
            self.df = datafilter.all_filters(data_name=self.name)

        if self.got_speaker and self.util.config_val_data(
            self.name, "rename_speakers", False
        ):
            # we might need to append the database name to all speakers in case other databases have the same speaker names
            no_speaker = self.df.speaker.isna()
            # (not with astype(str), which keeps missing values since pandas 3)
            self.df.speaker = self.df.speaker.astype(object).map(
                lambda x: f"{self.name}{x}"
            )
            if COL_SPEAKER in get_multi_targets(self.context):
                # a missing speaker is not a class to be learned
                self.df.loc[no_speaker, COL_SPEAKER] = np.nan

        # check if the target variable should be reversed
        def reverse_array(d, max):
            d = np.array(d)
            res = []
            for n in d:
                res.append(abs(n - max))
            return res

        reverse = parse_bool(self.util.config_val_data(self.name, "reverse", "False"))
        if reverse:
            max = ast.literal_eval(self.util.config_val_data(self.name, "reverse.max", "False"))
            if max:
                max = float(max)
            else:
                max = self.df[self.target].values.max()
            self.util.debug(f"reversing target numbers with max values: {max}")
            self.df[self.target] = reverse_array(self.df[self.target].values, max)

        # check if the target variable should be scaled (z-transformed)
        scale = self.util.config_val_data(self.name, "scale", False)
        if scale:
            from sklearn.preprocessing import StandardScaler

            self.util.debug("scaling target variable to normal distribution")
            scaler = StandardScaler()
            self.df[self.target] = scaler.fit_transform(
                self.df[self.target].values.reshape(-1, 1)
            )

    def split(self):
        """Split the datbase into train and development set"""
        split_strategy = self.util.config_val_data(
            self.name, "split_strategy", "speaker_split"
        )
        self.util.debug(
            f"splitting database {self.name} with strategy {split_strategy}"
        )
        if split_strategy == "database":
            #  use the splits from the database
            testdf = self.db.tables[self.target + ".test"].df
            traindf = self.db.tables[self.target + ".train"].df
            # use only the train and test samples that were not perhaps filtered out by an earlier processing step
            self.df_test = self.df.loc[self.df.index.intersection(testdf.index)]
            self.df_train = self.df.loc[self.df.index.intersection(traindf.index)]
        elif split_strategy == "train":
            self.df_train = self.df
            self.df_test = pd.DataFrame()
        elif split_strategy == "test":
            self.df_test = self.df
            self.df_train = pd.DataFrame()
        elif split_strategy == "specified":
            traindf, testdf = pd.DataFrame(), pd.DataFrame()
            # try to load some dataframes for testing
            entry_test_tables = self.util.config_val_data(
                self.name, "test_tables", False
            )
            if entry_test_tables:
                test_tables = ast.literal_eval(entry_test_tables)
                for test_table in test_tables:
                    testdf = pd.concat([testdf, self.db.tables[test_table].df])
            # Only require the target column to be non-null here (GH #464,
            # consistent with _drop_or_fill_missing() / GH #455): a blanket
            # dropna() silently dropped rows missing any column of the
            # split table, even an unused one, losing them from
            # train/test with no row-count logged.
            if self.target in testdf.columns:
                testdf = testdf.dropna(subset=[self.target])
            entry_train_tables = self.util.config_val_data(
                self.name, "train_tables", False
            )
            if entry_train_tables:
                train_tables = ast.literal_eval(entry_train_tables)
                for train_table in train_tables:
                    traindf = pd.concat([traindf, self.db.tables[train_table].df])
            if self.target in traindf.columns:
                traindf = traindf.dropna(subset=[self.target])
            # use only the train and test samples that were not perhaps filtered out by an earlier processing step
            # testdf.index.map(lambda x: os.path.join(self.root, x))
            #            testdf.index = testdf.index.to_series().apply(lambda x: self.root+x)
            testdf = testdf.set_index(
                audformat.utils.to_segmented_index(testdf.index, allow_nat=False)
            )
            self.map_continuous_classification(testdf)
            traindf = traindf.set_index(
                audformat.utils.to_segmented_index(traindf.index, allow_nat=False)
            )
            self.map_continuous_classification(traindf)
            self.df_test = self.df.loc[self.df.index.intersection(testdf.index)]
            self.df_train = self.df.loc[self.df.index.intersection(traindf.index)]
            # it might be necessary to copy the target values
            try:
                self.df_test[self.target] = testdf[self.target]
            except KeyError:
                pass  # if the dataframe is empty
            try:
                self.df_train[self.target] = traindf[self.target]
            except KeyError:
                pass  # if the dataframe is empty
        elif split_strategy == "balanced":
            self.balanced_split()
        elif split_strategy == "speaker_split":
            self.split_speakers()
        elif split_strategy == "speakers_stated":
            self.speakers_stated()
        elif split_strategy == "random":
            self.random_split()
        elif split_strategy == "column":
            self.split_by_column()
        else:
            try:
                if isinstance(ast.literal_eval(split_strategy), list):
                    # treat this as a list of test speakers
                    self.assign_speakers(ast.literal_eval(split_strategy))
            except ValueError:
                self.util.error(f"unknown split strategy: {split_strategy}")

        # check if train or test set should be ignored
        as_test = parse_bool(self.util.config_val_data(self.name, "as_test", "False"))
        if as_test:
            self.df_train = pd.DataFrame()
        as_train = parse_bool(self.util.config_val_data(self.name, "as_train", "False"))
        if as_train:
            self.df_test = pd.DataFrame()

        if self.df_test.shape[0] > 0:
            self.df_test.is_labeled = self.is_labeled
        if self.df_train.shape[0] > 0:
            self.df_train.is_labeled = self.is_labeled
        self._report_split_size()

    def _report_split_size(self):
        if self.split3:
            self.util.debug(
                f"{self.name}: {self.df_test.shape[0]} samples in test,"
                f" {self.df_dev.shape[0]} samples in dev and"
                f" {self.df_train.shape[0]} samples in train"
            )
        else:
            self.util.debug(
                f"{self.name}: {self.df_test.shape[0]} samples in test and"
                f" {self.df_train.shape[0]} samples in train"
            )

    def split_3(self):
        """Split the database into train, test and dev set."""
        split_strategy = self.util.config_val_data(
            self.name, "split_strategy", "speaker_split"
        )
        self.util.debug(
            f"splitting database {self.name} into train/dev/test with strategy {split_strategy}"
        )
        # 'database' (default), 'speaker_split', 'specified', 'balanced',
        # 'speakers_stated', 'random', or a list of test speakers.
        #
        # Note: reusing a prior train/dev/test split across runs is not a
        # split_strategy value -- it's controlled by DATA.no_reuse at the
        # Datasplitter level (see Datasplitter.fill_train_and_tests()),
        # which caches the combined, post-filter split and, when reused,
        # skips split_3() below entirely.
        if split_strategy == "database":
            #  use the splits from the database
            testdf = self.db.tables[self.target + ".test"].df
            traindf = self.db.tables[self.target + ".train"].df
            devdf = self.db.tables[self.target + ".dev"].df
            # use only the train and test samples that were not perhaps filtered out by an earlier processing step
            self.df_test = self.df.loc[self.df.index.intersection(testdf.index)]
            self.df_train = self.df.loc[self.df.index.intersection(traindf.index)]
            self.df_dev = self.df.loc[self.df.index.intersection(devdf.index)]
        elif split_strategy == "train":
            self.df_train = self.df
            self.df_test = pd.DataFrame()
            self.df_dev = pd.DataFrame()
        elif split_strategy == "test":
            self.df_test = self.df
            self.df_train = pd.DataFrame()
            self.df_dev = pd.DataFrame()
        elif split_strategy == "dev":
            self.df_dev = self.df
            self.df_train = pd.DataFrame()
            self.df_test = pd.DataFrame()
        elif split_strategy == "specified":
            traindf, testdf, devdf = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            # try to load some dataframes for testing
            entry_test_tables = self.util.config_val_data(
                self.name, "test_tables", False
            )
            if entry_test_tables:
                test_tables = ast.literal_eval(entry_test_tables)
                for test_table in test_tables:
                    testdf = pd.concat([testdf, self.db.tables[test_table].df])
            entry_train_tables = self.util.config_val_data(
                self.name, "train_tables", False
            )
            if entry_train_tables:
                train_tables = ast.literal_eval(entry_train_tables)
                for train_table in train_tables:
                    traindf = pd.concat([traindf, self.db.tables[train_table].df])
            entry_dev_tables = self.util.config_val_data(self.name, "dev_tables", False)
            if entry_dev_tables:
                dev_tables = ast.literal_eval(entry_dev_tables)
                for dev_table in dev_tables:
                    devdf = pd.concat([devdf, self.db.tables[dev_table].df])
            testdf = testdf.set_index(
                audformat.utils.to_segmented_index(testdf.index, allow_nat=False)
            )
            traindf = traindf.set_index(
                audformat.utils.to_segmented_index(traindf.index, allow_nat=False)
            )
            devdf = devdf.set_index(
                audformat.utils.to_segmented_index(devdf.index, allow_nat=False)
            )
            self.df_test = self.df.loc[self.df.index.intersection(testdf.index)]
            self.df_train = self.df.loc[self.df.index.intersection(traindf.index)]
            self.df_dev = self.df.loc[self.df.index.intersection(devdf.index)]
            # it might be necessary to copy the target values - but not when
            # DATA.<name>.colnames renamed the target column, since testdf/
            # traindf/devdf are read straight from the raw audformat table
            # and never went through that renaming (self.df did, so df_test/
            # df_train/df_dev already carry correct values via the .loc
            # selection above; this copy is a defensive extra, not required).
            if not self.df_test.empty:
                try:
                    self.df_test[self.target] = testdf[self.target]
                except KeyError:
                    pass
            if not self.df_train.empty:
                try:
                    self.df_train[self.target] = traindf[self.target]
                except KeyError:
                    pass
            if not self.df_dev.empty:
                try:
                    self.df_dev[self.target] = devdf[self.target]
                except KeyError:
                    pass
        elif split_strategy == "balanced":
            self.balanced_split(with_dev=True)
        elif split_strategy == "speaker_split":
            self.split_speakers_3()
        elif split_strategy == "speakers_stated":
            self.speakers_stated_3()
        elif split_strategy == "random":
            self.random_split_3()
        elif split_strategy == "column":
            self.split_by_column_3()
        else:
            try:
                if isinstance(ast.literal_eval(split_strategy), list):
                    # treat this as a list of test speakers
                    self.assign_speakers(ast.literal_eval(split_strategy))
            except ValueError:
                self.util.error(f"unknown split strategy: {split_strategy}")

        # check if train or test set should be ignored
        as_test = parse_bool(self.util.config_val_data(self.name, "as_test", "False"))
        if as_test:
            self.df_train = pd.DataFrame()
            self.df_dev = pd.DataFrame()
        as_train = parse_bool(self.util.config_val_data(self.name, "as_train", "False"))
        if as_train:
            self.df_test = pd.DataFrame()
            self.df_dev = pd.DataFrame()

        self._report_split_size()

    def balanced_split(self, with_dev=False):
        """Split train and eval sets: Generate dataframes for some balancing criterion."""

        from splitutils import (
            binning,
            optimize_traindevtest_split,
            optimize_traintest_split,
        )

        seed = 42
        k = 30
        test_size = int(self.util.config_val_data(self.name, "test_size", 20)) / 100.0
        df = self.df
        # split target
        targets = df[self.target].to_numpy()
        #
        bins = self.util.config_val("DATA", "bins", False)
        if bins and not self.util.exp_is_classification():
            nbins = len(ast.literal_eval(bins))
            binned_targets = binning(targets, nbins=nbins)
        else:
            binned_targets = targets
        # on which variable to split
        speakers = df["speaker"].to_numpy()

        # on which variables (targets, groupings) to stratify
        stratif_vars = self.util.config_val("DATA", "balance", False)
        stratif_vars_array = {}
        if not stratif_vars:
            self.util.error("balanced split needs stratif_vars to stratify the splits")
        else:
            stratif_vars = ast.literal_eval(stratif_vars)
            for stratif_var in stratif_vars.keys():
                if stratif_var == self.target:
                    stratif_vars_array[self.target] = binned_targets
                    continue
                else:
                    data = df[stratif_var].to_numpy()
                    bins = self.util.config_val("DATA", f"{stratif_var}_bins", False)
                    if bins:
                        data = binning(data, nbins=int(bins))
                    stratif_vars_array[stratif_var] = data
        # weights for all stratify_on variables and
        # and for test proportion match. Give target
        # variable EMOTION more weight than groupings.
        size_diff = int(self.util.config_val("DATA", "size_diff_weight", "1"))
        weights = {
            "size_diff": size_diff,
        }
        for key, value in stratif_vars.items():
            weights[key] = value
        # find optimal test indices TEST_I in DF
        # info: dict with goodness of split information

        if with_dev:
            train_i, dev_i, test_i, info = optimize_traindevtest_split(
                X=None,
                y=targets,
                split_on=speakers,
                stratify_on=stratif_vars_array,
                weight=weights,
                test_size=test_size,
                k=k,
                seed=seed,
            )
            self.util.debug(f"stratification info;\n{info}")
            self.df_train = df.iloc[train_i]
            self.df_test = df.iloc[test_i]
            self.df_dev = df.iloc[dev_i]
            msg = (
                f"{self.name} (balanced split): "
                f"[{self.df_train.shape[0]}/{self.df_dev.shape[0]}/{self.df_test.shape[0]}]"
                " samples in train/dev/test"
            )
            self.util.debug(msg)
        else:
            train_i, test_i, info = optimize_traintest_split(
                X=None,
                y=targets,
                split_on=speakers,
                stratify_on=stratif_vars_array,
                weight=weights,
                test_size=test_size,
                k=k,
                seed=seed,
            )
            self.util.debug(f"stratification info;\n{info}")
            self.df_train = df.iloc[train_i]
            self.df_test = df.iloc[test_i]

    def extract_features(self, feats_types):
        if self.feats is None:
            from nkululeko.feature_extractor import FeatureExtractor

            self.feature_extractor = FeatureExtractor(
                self.df, feats_types, self.name, "all", context=self.context
            )
            self.feats = self.feature_extractor.extract()
        return self.feats, self.feature_extractor

    def assign_speakers(self, speakers):
        """One way to split train and eval sets: Specify test speaker names."""
        self.df_test = self.df[self.df.speaker.isin(speakers)]
        if len(self.df_test) == 0:
            self.util.error(f"no speakers found in {speakers}")
        self.df_train = self.df[~self.df.index.isin(self.df_test.index)]

    def speakers_stated(self):
        test_speakers = self.util.config_val_data(self.name, "test", False)
        if test_speakers:
            test_speakers = ast.literal_eval(test_speakers)
            self.df_test = self.df[self.df.speaker.isin(test_speakers)]
        else:
            self.df_test = pd.DataFrame(columns=self.df.columns)
        train_speakers = self.util.config_val_data(self.name, "train", False)
        if not train_speakers:
            self.df_train = self.df[~self.df.index.isin(self.df_test.index)]
            train_speakers = list(self.df_train.speaker.unique())
        else:
            train_speakers = ast.literal_eval(train_speakers)
            self.df_train = self.df[self.df.speaker.isin(train_speakers)]

    def speakers_stated_3(self):
        test_speakers = self.util.config_val_data(self.name, "test", False)
        if test_speakers:
            test_speakers = ast.literal_eval(test_speakers)
            self.df_test = self.df[self.df.speaker.isin(test_speakers)]
        else:
            self.df_test = pd.DataFrame(columns=self.df.columns)
        dev_speakers = self.util.config_val_data(self.name, "dev", False)
        if dev_speakers:
            dev_speakers = ast.literal_eval(dev_speakers)
            self.df_dev = self.df[self.df.speaker.isin(dev_speakers)]
        else:
            self.df_dev = pd.DataFrame(columns=self.df.columns)
        train_speakers = self.util.config_val_data(self.name, "train", False)
        if not train_speakers:
            self.df_train = self.df[~self.df.index.isin(self.df_test.index)]
            self.df_train = self.df_train[~self.df_train.index.isin(self.df_dev.index)]
            train_speakers = list(self.df_train.speaker.unique())
        else:
            train_speakers = ast.literal_eval(train_speakers)
            self.df_train = self.df[self.df.speaker.isin(train_speakers)]

    def split_speakers(self):
        """One way to split train and eval sets: Specify percentage of evaluation speakers"""
        df = self.df
        if "speaker" not in df.columns:
            self.util.warn(
                f"split_strategy is speaker_split but {self.name} has no speaker"
                " column — using all samples as test split"
            )
            self.df_test = df
            self.df_train = pd.DataFrame()
            return
        # Rows with no speaker id (GH #461) can't be speaker-disjoint split
        # at all -- pandas' unique()/isin() treat every NaN as the same
        # value, so a plain sample(df.speaker.unique(), ...) could draw NaN
        # as one "speaker" and lump every unidentified row into one split.
        # Keep them out of the sampling population entirely, in train.
        no_speaker = df.speaker.isna()
        if no_speaker.any():
            self.util.debug(
                f"{self.name}: {no_speaker.sum()} samples have no speaker id; "
                "keeping them in the train split (speaker_split needs a real "
                "speaker id to assign a sample to test)"
            )
        known = df[~no_speaker]
        test_percent = int(self.util.config_val_data(self.name, "test_size", 20))
        s_num = known.speaker.nunique()
        test_num = int(s_num * (test_percent / 100))
        test_spkrs = sample(list(known.speaker.unique()), test_num)
        self.df_test = known[known.speaker.isin(test_spkrs)]
        self.df_train = pd.concat(
            [known[~known.index.isin(self.df_test.index)], df[no_speaker]]
        )

    def split_speakers_3(self):
        """One way to split train, dev and test sets: Specify percentage speakers."""
        test_percent = int(self.util.config_val_data(self.name, "test_size", 20))
        dev_percent = int(self.util.config_val_data(self.name, "dev_size", 20))
        df = self.df
        # See split_speakers() above: rows with no speaker id are excluded
        # from the sampling population and always kept in train (GH #461).
        no_speaker = df.speaker.isna()
        if no_speaker.any():
            self.util.debug(
                f"{self.name}: {no_speaker.sum()} samples have no speaker id; "
                "keeping them in the train split (speaker_split needs a real "
                "speaker id to assign a sample to test/dev)"
            )
        known = df[~no_speaker]
        s_num = known.speaker.nunique()
        test_num = int(s_num * (test_percent / 100))
        dev_num = int(s_num * (dev_percent / 100))
        testdev_spkrs = sample(list(known.speaker.unique()), test_num + dev_num)
        # sample from testdev speakers for test and dev
        test_spkrs = sample(testdev_spkrs, test_num)
        dev_spkrs = [spkr for spkr in testdev_spkrs if spkr not in test_spkrs]
        self.df_test = known[known.speaker.isin(test_spkrs)]
        self.df_dev = known[known.speaker.isin(dev_spkrs)]
        self.df_train = pd.concat(
            [known[~known.speaker.isin(testdev_spkrs)], df[no_speaker]]
        )

    def random_split(self):
        """One way to split train and eval sets: Specify percentage of random samples."""
        test_percent = int(self.util.config_val_data(self.name, "test_size", 20))
        df = self.df
        s_num = len(df)
        test_num = int(s_num * (test_percent / 100))
        test_smpls = sample(list(df.index), test_num)
        self.df_test = df[df.index.isin(test_smpls)]
        self.df_train = df[~df.index.isin(self.df_test.index)]

    def random_split_3(self):
        """One way to split train, dev and test sets: Specify random samples."""
        test_percent = int(self.util.config_val_data(self.name, "test_size", 20))
        dev_percent = int(self.util.config_val_data(self.name, "dev_size", 20))
        df = self.df
        s_num = len(df)
        test_num = int(s_num * (test_percent / 100))
        dev_num = int(s_num * (dev_percent / 100))
        testdev_smpls = sample(list(df.index), test_num + dev_num)
        test_smpls = sample(testdev_smpls, test_num)
        dev_smpls = [spkr for spkr in testdev_smpls if spkr not in test_smpls]
        self.df_test = df[df.speaker.isin(test_smpls)]
        self.df_dev = df[df.speaker.isin(dev_smpls)]
        self.df_train = df[~df.speaker.isin(testdev_smpls)]

    def _column_split_column(self):
        """Resolve and validate DATA.<name>.split_column for
        split_strategy="column" (issue #423)."""
        column = self.util.config_val_data(self.name, "split_column", False)
        if not column:
            self.util.error(
                f"{self.name}: split_strategy=column requires"
                f" DATA.{self.name}.split_column"
            )
        if column not in self.df.columns:
            self.util.error(
                f"{self.name}: split_column '{column}' not found in the data"
                f" (available columns: {list(self.df.columns)}; it may need"
                f" to be added to DATA.{self.name}.columns)"
            )
        return column

    def _column_split_values(self, split_name):
        """Resolve one split's configured value list: DATA.<name>.
        <split_name>_vals (e.g. train_vals/test_vals/dev_vals), also
        accepting the "_values" spelling -- issue #423."""
        vals = self.util.config_val_data(self.name, f"{split_name}_vals", False)
        if not vals:
            vals = self.util.config_val_data(self.name, f"{split_name}_values", False)
        return ast.literal_eval(vals) if vals else []

    def _check_column_split_disjoint(self, split_vals):
        """Error out if the same value appears in more than one split's
        list. Reviewer follow-up to issue #423: independent isin() filters
        would otherwise silently put the same rows in multiple splits,
        leaking train/test data.

        Args:
            split_vals: dict mapping split name ("train"/"test"/"dev") to
                its configured list of column values.
        """
        seen = {}
        for split_name, vals in split_vals.items():
            for val in vals:
                if val in seen and seen[val] != split_name:
                    self.util.error(
                        f"{self.name}: split_strategy=column value '{val}'"
                        f" appears in both {seen[val]}_vals and"
                        f" {split_name}_vals -- these lists must be pairwise"
                        " disjoint, each value belongs to exactly one split"
                    )
                seen[val] = split_name

    def split_by_column(self):
        """Split train/test by the values of an arbitrary column (issue #423).

        DATA.<name>.split_column names the column, and DATA.<name>.train_vals
        / DATA.<name>.test_vals (or train_values/test_values) list which of
        that column's values go to train / test, e.g.::

            db.split_strategy = column
            db.split_column = location
            db.train_vals = ['tokyo', 'berlin']
            db.test_vals = ['paris']

        The two lists must be pairwise disjoint -- a value listed in both
        would otherwise put the same rows in both splits.
        """
        column = self._column_split_column()
        split_vals = {
            "train": self._column_split_values("train"),
            "test": self._column_split_values("test"),
        }
        self._check_column_split_disjoint(split_vals)
        self.df_train = self.df[self.df[column].isin(split_vals["train"])]
        self.df_test = self.df[self.df[column].isin(split_vals["test"])]

    def split_by_column_3(self):
        """Split train/dev/test by the values of an arbitrary column
        (issue #423). Like split_by_column(), plus DATA.<name>.dev_vals;
        all three value lists must be pairwise disjoint."""
        column = self._column_split_column()
        split_vals = {
            "train": self._column_split_values("train"),
            "test": self._column_split_values("test"),
            "dev": self._column_split_values("dev"),
        }
        self._check_column_split_disjoint(split_vals)
        self.df_train = self.df[self.df[column].isin(split_vals["train"])]
        self.df_test = self.df[self.df[column].isin(split_vals["test"])]
        self.df_dev = self.df[self.df[column].isin(split_vals["dev"])]

    def _add_labels(self, df):
        df.is_labeled = self.is_labeled
        df.got_gender = self.got_gender
        df.got_age = self.got_age
        df.got_speaker = self.got_speaker
        return df

    def prepare_labels(self):
        # strategy = self.util.config_val("DATA", "strategy", "train_test")
        only_tests = ast.literal_eval(self.util.config_val("DATA", "tests", "False"))
        module = self.context.module
        if only_tests and module == "test":
            self.df_test = self.map_labels(self.df_test)
            self.df_test = self._add_labels(self.df_test)
            if self.util.config_val_data(self.name, "value_counts", False):
                if not self.got_gender or not self.got_speaker:
                    self.util.error(
                        "can't plot value counts if no speaker or gender is given"
                    )
                else:
                    self.plot.describe_df(
                        self.name, self.df_test, self.target, f"{self.name}_distplot"
                    )
            return
        self.df_train = self.map_labels(self.df_train)
        self.df_test = self.map_labels(self.df_test)
        self.df_train = self._add_labels(self.df_train)
        self.df_test = self._add_labels(self.df_test)
        if self.split3:
            self.df_dev = self.map_labels(self.df_dev)
            self.df_dev = self._add_labels(self.df_dev)
        if self.util.config_val_data(self.name, "value_counts", False):
            if not self.got_gender or not self.got_speaker:
                self.util.error(
                    "can't plot value counts if no speaker or gender is given"
                )
            else:
                self.plot.describe_df(
                    self.name,
                    self.df_train,
                    self.target,
                    f"{self.name}_train_distplot",
                )
                self.plot.describe_df(
                    self.name,
                    self.df_test,
                    self.target,
                    f"{self.name}_test_distplot",
                )
                if self.split3:
                    self.plot.describe_df(
                        self.name,
                        self.df_dev,
                        self.target,
                        f"{self.name}_dev_distplot",
                    )
        self._report_split_size()

    def map_labels(self, df):
        pd.options.mode.chained_assignment = None
        if (
            df.shape[0] == 0
            or not self.util.exp_is_classification()
            or self.check_continuous_classification()
        ):
            return df
        """Rename the labels and remove the ones that are not needed."""
        target = self.context.config["DATA"]["target"]
        if target not in df.columns:
            return df
        # see if a special mapping should be used
        mappings = self.util.config_val_data(self.name, "mapping", False)
        if mappings:
            mapping = ast.literal_eval(mappings)
            if self.util.is_dict_with_string_values(mapping):
                df = self.util.map_labels(df, target, mapping)
                # remove any exiting nan values after mapping
                if get_multi_targets(self.context):
                    df = df.dropna(subset=[target])
                else:
                    df = df.dropna()
                self.util.debug(f"{self.name}: mapped {mapping}")
            else:
                # mappings should be a dictionary of dictionaries (with mappings)
                for key in mapping.keys():
                    mapping_tar = mapping[key]
                    df = self.util.map_labels(df, key, mapping_tar)
                    if key == target and get_multi_targets(self.context):
                        df = df.dropna(subset=[target])
                    self.util.debug(
                        f"{self.name}: for column {key} mapped {mapping_tar}"
                    )

        # remove labels that are not in the labels list
        labels = self.util.config_val("DATA", "labels", False)
        if labels:
            labels = ast.literal_eval(labels)
            df = df[df[target].isin(labels)]
        else:
            labels = list(df[target].unique())
        if df.shape[0] == 0:
            self.util.warn(f"no match in data values for {labels}")
        elif len(labels) > 1 and df[target].nunique() < 2:
            remaining = sorted(str(v) for v in df[target].unique())
            self.util.error(
                f"{self.name}: after applying DATA.labels {labels} (and any"
                f" DATA.{self.name}.filter), only one class remains in the"
                f" '{target}' column: {remaining}. Check DATA.labels and"
                f" DATA.{self.name}.filter for a mismatch."
            )
        df["class_label"] = df[target]
        return df

    def check_continuous_classification(self):
        datatype = self.util.config_val("DATA", "type", False)
        if self.util.exp_is_classification() and datatype == "continuous":
            return True
        return False

    def map_continuous_classification(self, df):
        """Map labels to bins for continuous data that should be classified"""
        if df.empty:
            return
        if self.check_continuous_classification():
            self.util.debug(f"{self.name}: binning continuous variable to categories")
            cat_vals = self.util.continuous_to_categorical(df[self.target])
            df[self.target] = cat_vals.values
            labels = ast.literal_eval(self.context.config["DATA"]["labels"])
            df["class_label"] = df[self.target]
            for i, label in enumerate(labels):
                df["class_label"] = df["class_label"].replace(i, str(label))
