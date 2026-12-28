# dataframe.py - mixin for DataFrame, label, and numeric helpers
import ast
import json
import os

import audformat
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


class DataFrameMixin:
    """Mixin providing DataFrame manipulation and label encoding methods for Util."""

    def is_categorical(self, pd_series):
        """Check if a dataframe column is categorical."""
        return (
            pd_series.dtype.name == "object"
            or pd_series.dtype.name == "bool"
            or pd_series.dtype.name == "string"
            or isinstance(pd_series.dtype, pd.CategoricalDtype)
            or isinstance(pd_series.dtype, pd.BooleanDtype)
            or isinstance(pd_series.dtype, pd.StringDtype)
        )

    def is_numeric(self, pd_series):
        """Check if a dataframe column is numeric.

        Uses pandas.api.types.is_numeric_dtype to properly handle all numeric dtypes
        including int32, float32, int64, float64, and nullable integer/float types.
        """
        return is_numeric_dtype(pd_series)

    def make_segmented_index(self, df):
        if len(df) == 0:
            return df
        if not isinstance(df.index, pd.MultiIndex):
            self.debug("converting to segmented index, this might take a while...")
            df.index = audformat.utils.to_segmented_index(df.index, allow_nat=False)
        return df

    def copy_flags(self, df_source, df_target):
        for flag in (
            "is_labeled",
            "is_test",
            "is_train",
            "is_val",
            "got_gender",
            "got_age",
            "got_speaker",
        ):
            if hasattr(df_source, flag):
                setattr(df_target, flag, getattr(df_source, flag))

    def get_labels(self):
        return ast.literal_eval(self.config["DATA"]["labels"])

    def continuous_to_categorical(self, series):
        """Discretize a continuous variable.

        Uses the labels and bins from the ini if present.

        Missing (NaN) values are preserved as missing in the output,
        rather than being silently assigned a bin: with the default,
        data-derived bins, a plain np.quantile() on a series containing
        NaN returns NaN cut points, which would corrupt the whole
        column's bin assignment, not just the missing rows (GH #461,
        now that an attribute column can legitimately contain NaN
        instead of every row with a missing value being dropped).

        :param series: a pandas series
        :return a pandas series with discretized values as categories
        """
        try:
            bins = ast.literal_eval(self.config["DATA"]["bins"])
            labels = ast.literal_eval(self.config["DATA"]["labels"])
        except KeyError:
            b1 = np.nanquantile(series, 0.33)
            b2 = np.nanquantile(series, 0.66)
            bins = [-1000000, b1, b2, 1000000]
            labels = ["0_low", "1_middle", "2_high"]
        is_missing = pd.isna(series)
        result = np.digitize(series, bins) - 1
        result = pd.Series(result, index=getattr(series, "index", None)).astype(
            "object"
        )
        for i, lab in enumerate(labels):
            result = result.replace(i, str(lab))
        result[is_missing] = np.nan
        return result.astype("category")

    def _bin_distributions(self, truths, preds):
        try:
            bins = ast.literal_eval(self.config["DATA"]["bins"])
        except KeyError:
            b1 = np.quantile(truths, 0.33)
            b2 = np.quantile(truths, 0.66)
            bins = [-1000000, b1, b2, 1000000]
        truths = np.digitize(truths, bins) - 1
        preds = np.digitize(preds, bins) - 1
        return truths, preds

    def df_to_cont_dict(self, df, column1, column2):
        """Convert a DataFrame with two continuous columns into a dictionary.

        Args:
            df (pd.DataFrame): Input DataFrame
            column1 (str): Name of the first continuous column
            column2 (str): Name of the second continuous column

        Returns:
            dict: {column1: [...], column2: [...]}

        Example:
        --------
        >>> util = Util()
        >>> df = pd.DataFrame({'x': [1.0, 2.0], 'y': [3.0, 4.0]})
        >>> util.df_to_cont_dict(df, 'x', 'y')
        {'x': [1.0, 2.0], 'y': [3.0, 4.0]}
        """
        if column1 not in df.columns:
            self.error(f"Column '{column1}' not found in DataFrame")
        if column2 not in df.columns:
            self.error(f"Column '{column2}' not found in DataFrame")
        return {column1: df[column1].tolist(), column2: df[column2].tolist()}

    def df_to_categorical_dict(self, df, categorical_column, value_column):
        """Convert a DataFrame with a categorical and real-valued column to a dict.

        Args:
            df (pd.DataFrame): Input DataFrame
            categorical_column (str): Name of the categorical column (used as keys)
            value_column (str): Name of the real-valued column (used as values)

        Returns:
            tuple: (dict, float) where dict has categories as keys and value lists,
                   and float is the mean number of values per category

        Examples:
        --------
        >>> util = Util()
        >>> df = pd.DataFrame({
        ...     'emotion': ['happy', 'sad', 'happy', 'angry', 'sad'],
        ...     'intensity': [0.8, 0.6, 0.9, 0.7, 0.5]
        ... })
        >>> result_dict, mean_count = util.df_to_categorical_dict(
        ...     df, 'emotion', 'intensity')
        """
        if categorical_column not in df.columns:
            self.error(f"Column '{categorical_column}' not found in DataFrame")
        if value_column not in df.columns:
            self.error(f"Column '{value_column}' not found in DataFrame")

        result = {}
        for category in df[categorical_column].unique():
            mask = df[categorical_column] == category
            # Drop missing values (GH #461: value_column can now legitimately
            # contain NaN instead of every such row being dropped earlier) --
            # check_na() (utils/stats.py), used downstream by the
            # significance tests this dict feeds, calls a.size and does
            # boolean-array assignment, neither of which a plain Python list
            # (what .tolist() returns) supports, so a NaN reaching it as a
            # list element crashed with AttributeError rather than being
            # handled. Excluding missing values here is also the
            # statistically correct choice for a distribution comparison,
            # rather than silently coercing them to 0.
            result[category] = df.loc[mask, value_column].dropna().tolist()

        mean_values_per_category = (
            sum(len(v) for v in result.values()) / len(result) if result else 0.0
        )
        return result, mean_values_per_category

    def is_dict_with_string_values(self, test_dict):
        try:
            return isinstance(test_dict, dict) and all(
                isinstance(v, str) for v in test_dict.values()
            )
        except (ValueError, SyntaxError):
            return False

    def map_labels(self, df, target, mapping):
        # mapping should be a dictionary; keys may encode comma-separated lists.
        keys = list(mapping.keys())
        for key in keys:
            if "," in key:
                key_list = [k.strip() for k in key.split(",")]
                for k in key_list:
                    mapping[k] = mapping[key]
                del mapping[key]
        df[target] = df[target].astype("string")
        df[target] = df[target].map(mapping)
        return df

    def scale_to_range(self, values, new_min=0, new_max=1):
        """Scale a list of numbers to a new min and max value.

        Args:
            values: List or array of numeric values to scale
            new_min: Target minimum value (default: 0)
            new_max: Target maximum value (default: 1)

        Returns:
            numpy.ndarray: Scaled values in the range [new_min, new_max]

        Examples:
        --------
        >>> util = Util()
        >>> values = [1, 2, 3, 4, 5]
        >>> scaled = util.scale_to_range(values, 0, 10)
        >>> # Returns: [0.0, 2.5, 5.0, 7.5, 10.0]
        """
        values = np.array(values, dtype=float)
        if len(values) == 0:
            return values
        old_min, old_max = np.min(values), np.max(values)
        if old_min == old_max:
            return np.full_like(values, (new_min + new_max) / 2)
        return (values - old_min) / (old_max - old_min) * (new_max - new_min) + new_min


def read_cached_df(storage, target, text_columns=()):
    """Read a DataFrame previously written via `.to_csv()`, e.g. a cached
    train/test/dev split, handling the `audformat.utils.read_csv` edge
    cases: an empty split raises `ValueError` (-> empty DataFrame), and
    single-column/no-column data comes back as a bare Series/Index rather
    than a DataFrame.

    Sets `is_labeled` (True if `target` is a column) on the returned
    DataFrame as an ad-hoc attribute -- ad-hoc attributes like this never
    survive a CSV round-trip on their own, so callers that read
    `df.is_labeled` right after loading need it set here.

    `text_columns` are read as they are in the file: otherwise, pandas makes
    a number of the label "0011" and a missing value of the label "None".
    """
    try:
        df = audformat.utils.read_csv(storage)
    except ValueError:
        return pd.DataFrame()
    if isinstance(df, pd.Series):
        df = df.to_frame()
    elif isinstance(df, pd.Index):
        df = pd.DataFrame(index=df)
    if text_columns:
        text = pd.read_csv(
            storage,
            usecols=lambda c: c in text_columns,
            dtype=str,
            keep_default_na=False,
            na_values=[""],
        )
        for column in text:
            df[column] = text[column].to_numpy()
    df.is_labeled = target in df
    return df


def split_cache_paths(store, split3):
    """Paths for the whole-pipeline train/test/dev split cache written by
    Datasplitter.fill_train_and_tests(): the exact final, post-filter
    selection, cached so it can be reused verbatim on a later run
    regardless of the filter config then in place."""
    paths = {
        "train": os.path.join(store, "traindf.csv"),
        "test": os.path.join(store, "testdf.csv"),
    }
    if split3:
        paths["dev"] = os.path.join(store, "devdf.csv")
    return paths


def cache_has_source_db(path):
    """False if the cached CSV at `path` has rows but no `source_db` column,
    i.e. it was written before pooled rows were tagged with their originating
    database. That information cannot be recovered after pooling, so such a
    cache has to be rebuilt. An empty (header-only) cache is fine as is.
    """
    try:
        head = pd.read_csv(path, nrows=1)
    except (pd.errors.EmptyDataError, ValueError):
        return True
    return head.empty or "source_db" in head.columns


def _split_targets_path(store):
    """File next to the cached split with the targets it was made for. Only
    exists if there are several."""
    return os.path.join(store, "split_targets.json")


def write_split_targets(store, targets):
    """Remember the targets of the split that is cached in `store` ([] for a
    single target)."""
    path = _split_targets_path(store)
    if targets:
        with open(path, "w") as f:
            json.dump(list(targets), f)
    elif os.path.isfile(path):
        os.remove(path)


def cache_has_targets(store, cache_paths, targets):
    """True if the cached split can be used for all of `targets`: it was made
    for them, or it happens to have their labels.

    The latter is checked for each database, because a run with other targets
    may have loaded a column for some of the databases only.
    """
    try:
        with open(_split_targets_path(store)) as f:
            if json.load(f) == list(targets):
                return True
    except (OSError, ValueError):
        pass
    parts = []
    for path in cache_paths.values():
        try:
            parts.append(pd.read_csv(path, low_memory=False))
        except (pd.errors.EmptyDataError, ValueError):
            continue
    parts = [df for df in parts if not df.empty]
    if not parts:
        return True
    if not all(set(targets) <= set(df.columns) for df in parts):
        return False
    df = pd.concat(parts)
    labeled = df[list(targets)].notna()
    return bool(
        labeled[targets[0]].all()
        and labeled.groupby(df["source_db"].to_numpy()).any().all(axis=None)
    )


def latest_source_csv_mtime(dataset_names, util):
    """Latest modification time across every CSV-backed dataset's source
    file, or None if none are CSV-backed.

    Only `Dataset_CSV`-type datasets have a single local file to watch
    (`DATA.<name>` points straight at it); audb-managed databases aren't
    backed by one local file, so they're silently skipped here rather than
    treated as "no signal" for the whole check (see should_reuse_split).
    """
    mtimes = [
        os.path.getmtime(data_file)
        for name in dataset_names
        if os.path.isfile(data_file := util.config_val_data(name, "", ""))
    ]
    return max(mtimes) if mtimes else None


def should_reuse_split(util, split3, source_mtime=None, targets=()):
    """True if a previously cached train/dev/test split (see
    split_cache_paths) will be reused instead of computing a fresh one --
    i.e. DATA.no_reuse is not set, the cache files all already exist, and
    (when source_mtime is given) the data source is not newer than the
    cache.

    Anything that touches the raw per-dataset data before the split is
    combined and cached (e.g. a random sample-limiting filter applied at
    dataset-load time) must check this and skip itself on a cache hit, or
    the raw data can silently drift out of sync with what the cached split
    was actually computed from -- picture a fresh, differently-random
    sample landing in `self.df` on this run while the cached split still
    reflects a past run's different random sample.

    Args:
        source_mtime: latest modification time of the data source(s) this
            split would be built from (see latest_source_csv_mtime), or
            None to skip this check entirely (e.g. no CSV-backed dataset
            to compare against). When given and newer than the cache, the
            cache is stale -- e.g. a column was added to the data CSV
            after the split was last computed -- and must not be reused
            (GH #459): reusing it anyway silently hides the new column
            from everything downstream until `store/` is deleted by hand.
        targets: all targets of a multi-target experiment. A cached split
            that lacks labels for some of them is not reused.
    """
    if util.config_val_bool("DATA", "no_reuse", False):
        return False
    store = util.get_path("store")
    cache_paths = split_cache_paths(store, split3)
    if not all(
        os.path.isfile(p) and cache_has_source_db(p) for p in cache_paths.values()
    ):
        return False
    if targets and not cache_has_targets(store, cache_paths, targets):
        util.warn(
            f"the cached train/test split has no labels for some of {targets} "
            "-- rebuilding it"
        )
        return False
    if source_mtime is not None:
        cache_mtime = min(os.path.getmtime(p) for p in cache_paths.values())
        if source_mtime > cache_mtime:
            util.warn(
                "DATA source file(s) changed since the cached train/test "
                "split was written -- rebuilding instead of reusing the "
                "stale cache (set DATA.no_reuse=True to always force this)"
            )
            return False
    return True


def should_reuse_file(util, section, storage, force_key=None):
    """True if a previously computed artifact at `storage` should be reused
    as-is instead of recomputed.

    General single-file counterpart to should_reuse_split (same `no_reuse`
    convention, same polarity), for the many places across the codebase that
    cache one file's worth of work (extracted features, a denoised audio
    file, ...) keyed by `<section>.no_reuse`.

    Reuse happens only if all of the following hold:
    - `storage` already exists on disk.
    - `<section>.no_reuse` is not set.
    - `force_key` is not given, or `<section>.<force_key>` is not set either
      (e.g. FEATS.needs_feature_extraction, an explicit one-off override).
    """
    if not os.path.isfile(storage):
        return False
    if util.config_val_bool(section, "no_reuse", False):
        return False
    if force_key and util.config_val_bool(section, force_key, False):
        return False
    return True


def remap_augmented_index(df, index_map):
    """Return a copy of `df` with its 'file' index level (level 0) remapped
    through `index_map`, keeping the 'start'/'end' levels unchanged.

    Used by augmenters that read each original file (index level 0) and
    write a transformed copy to a new path recorded in `index_map`, keyed
    by the original path -- e.g. AugmenterAudiomentations, AugmenterAuglib,
    AugmenterSilero.
    """
    df_ret = df.copy()
    file_index = df_ret.index.to_series().map(lambda x: index_map[x[0]]).values
    # workaround because i just couldn't get this easier...
    arrays = [
        file_index,
        list(df_ret.index.get_level_values(1)),
        list(df_ret.index.get_level_values(2)),
    ]
    new_index = pd.MultiIndex.from_arrays(arrays, names=("file", "start", "end"))
    return df_ret.set_index(new_index)


def tag_source_db(df, name, keep_existing, util=None):
    """Tag every row of `df` with its originating DATA section `name`, for
    MODEL.domain_balanced_sampling/DANN's per-domain grouping.

    `keep_existing` must be True only for a dataset the caller knows already
    carries its own correct per-row `source_db` (currently: an aug_train.py
    CSV, marked via `DATA.<name>.is_augmented = True` -- its rows are copies
    of already-pooled train rows and already say which real database each
    one came from; see Experiment.augment()/remap_augmented_index() and
    GH #482). Any row still missing a value (e.g. a partially tagged CSV) is
    backfilled with `name` so every row ends up in a real domain. For every
    other dataset this overwrites source_db with `name` unconditionally, as
    before #482/#486 -- a dataset's own unrelated `source_db` column (e.g.
    a CSV exported from an earlier nkululeko run and reused as fresh input)
    is not a signal to keep, only the explicit marker is.

    Tags a copy (assign): depending on split_strategy, `df` can be the same
    object the caller holds elsewhere, which must not gain the column as a
    side effect.
    """
    if keep_existing and "source_db" in df.columns:
        if util is not None and df["source_db"].isna().any():
            util.debug(f"{name}: filling rows with missing source_db")
        return df.assign(source_db=df["source_db"].fillna(name))
    return df.assign(source_db=name)


def segment_silence(
    df: pd.DataFrame,
    with_borders: bool = True,
    remove_speaker_id: bool = False,
    file_durations: dict = None,
) -> pd.DataFrame:
    """Take an already segmented (based on VAD) DataFrame and return the silence segments.

    Finds the gaps between speech segments within each file. Optionally includes
    the silence before the first and after the last speech segment.

    Args:
        df: A DataFrame with a segmented audformat index (file, start, end).
        with_borders: If True, include the region from t=0 to the first speech
            segment start as an additional silence segment per file, and the
            region from the last speech segment end to the end of the file if
            its duration is given.
        remove_speaker_id: If True, set the speaker column to "silence" for all silence segments.
        file_durations: duration in seconds of each file, only used if
            with_borders is True.

    Returns:
        A new DataFrame with one row per silence gap, All data columns are copied from the first segment entry per file.
    """
    if len(df) == 0:
        return df.iloc[0:0]

    silence_entries = []
    silence_data = []

    for file, file_df in df.groupby(level="file"):
        file_df = file_df.sort_index(level="start")
        starts = file_df.index.get_level_values("start")
        ends = file_df.index.get_level_values("end")
        first_row = file_df.iloc[0].to_dict()

        if with_borders and starts[0] > pd.Timedelta(0):
            silence_entries.append((file, pd.Timedelta(0), starts[0]))
            silence_data.append(first_row)

        speech_end = ends[0]
        for start, end in zip(starts[1:], ends[1:]):
            if start > speech_end:
                silence_entries.append((file, speech_end, start))
                silence_data.append(first_row)
            # segments can overlap, so the last one doesn't always end last
            speech_end = max(speech_end, end)

        if with_borders and file_durations and file in file_durations:
            file_end = pd.Timedelta(seconds=file_durations[file])
            # ignore rounding differences
            if file_end - speech_end > pd.Timedelta(milliseconds=1):
                silence_entries.append((file, speech_end, file_end))
                silence_data.append(first_row)

    if not silence_entries:
        return df.iloc[0:0]

    new_index = pd.MultiIndex.from_tuples(
        silence_entries, names=["file", "start", "end"]
    )
    res_df = pd.DataFrame(silence_data, index=new_index)
    if remove_speaker_id and "speaker" in df.columns:
        res_df["speaker"] = "silence"
    return res_df
