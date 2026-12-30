# featureset.py
import ast
import hashlib

import audeer
import audformat
import numpy as np
import pandas as pd

from nkululeko.experiment_context import ContextAware
from nkululeko.utils.dataframe import should_reuse_file
from nkululeko.utils.util import Util

# Exceptions expected from per-file feature extraction (bad/corrupt audio,
# unsupported sample rate, missing files, etc). Anything outside this set
# (e.g. KeyboardInterrupt, SystemExit) is allowed to propagate.
EXTRACTION_ERRORS = (IOError, OSError, RuntimeError, ValueError, AssertionError)


class Featureset(ContextAware):
    # True for feature sets that can output frame sequences
    # (FEATS.level = frame, see nkululeko.utils.sequences)
    supports_frames = False
    name = ""  # designation
    df = None  # pandas dataframe to store the features
    # (and indexed with the data from the sets)
    data_df = None  # dataframe to get audio paths
    # names of the values extract_sample() returned, None if they have no names
    sample_columns = None

    def __init__(self, name, data_df, feats_type, context=None):
        """Constructor.

        Args:
        name (str): The name of the feature set.
        data_df (pd.DataFrame): The dataframe containing the data to extract features from.
        feats_type (str): The type of features to extract.
        """
        self.name = name
        self.data_df = data_df
        self.util = Util("featureset", context=context)
        self.context = self.util.context
        self.feats_type = feats_type
        self.n_jobs = int(self.util.config_val("MODEL", "n_jobs", "8"))

    def wants_frames(self):
        """True if FEATS.level asks for frame sequences and this feature
        set can produce them; otherwise one vector per sample."""
        if getattr(self, "_wants_frames", None) is None:
            from nkululeko.utils.sequences import is_frame_level

            level = self.util.config_val("FEATS", "level", "functionals")
            self._wants_frames = is_frame_level(level)
            if self._wants_frames and not self.supports_frames:
                self.util.warn(
                    f"FEATS.level = {level}: {self.feats_type} has no "
                    "frame-level output, using one vector per sample"
                )
                self._wants_frames = False
        return self._wants_frames

    def _needs_extraction(self, storage):
        """Check whether features need to be (re-)extracted.

        Args:
            storage: Path to the stored features file.

        Returns:
            bool: True if extraction is needed.
        """
        return not should_reuse_file(
            self.util, "FEATS", storage, force_key="needs_feature_extraction"
        )

    def extract(self):
        """Extract features for all samples in ``self.data_df``.

        The base implementation does nothing; every feature set subclass
        overrides it and is expected to store the resulting feature
        DataFrame in ``self.df``. For vector-level extraction this is
        typically one row per sample, while frame-level extraction stores
        one row per frame (for feature sets that support frames). Callers
        should read ``self.df``: the base returns None, some overrides also
        return the DataFrame.
        """
        pass

    def _get_fail_threshold(self, default=0.5):
        """Read FEATS.fail_threshold from config, validated and clamped to [0.0, 1.0].

        Falls back to `default` (with a warning) if the config value is not a
        valid number, so a malformed config entry can't crash extraction
        before it starts.
        """
        raw = self.util.config_val("FEATS", "fail_threshold", str(default))
        try:
            threshold = float(raw)
        except (TypeError, ValueError):
            self.util.warn(
                f"invalid FEATS.fail_threshold {raw!r}, using default {default}"
            )
            return default
        if not 0.0 <= threshold <= 1.0:
            self.util.warn(
                f"FEATS.fail_threshold {threshold} out of range [0.0, 1.0],"
                f" clamping"
            )
            threshold = min(max(threshold, 0.0), 1.0)
        return threshold

    def _fill_nan(self, df, allow_drop=True):
        """Replace missing feature values, with a warning.

        For feature types that fill them with the mean of the column, unless
        [FEATS] nan_strategy is set.

        Args:
            df (pd.DataFrame): The extracted features.
            allow_drop (bool): Whether the strategy ``drop`` may remove rows.

        Returns:
            pd.DataFrame: The features without missing values.
        """
        return self.util.handle_nan(
            df.astype(float),
            context=f"{self.feats_type} features",
            strategy=self.util.config_val("FEATS", "nan_strategy", "mean"),
            allow_drop=allow_drop,
        )

    def _extract_embeddings_with_error_handling(self, extract_fn, frame_step=None):
        """Process each file with extract_fn, skip failures, return filtered DataFrame.

        Args:
            extract_fn: callable(file, start, end) -> embedding array
            frame_step: None if extract_fn returns one vector per sample;
                otherwise it returns a (frames, dims) array and this is the
                time between frames in seconds, and the result has one row
                per frame (see nkululeko.utils.sequences)

        Returns:
            pd.DataFrame of embeddings with filtered index.
        """
        emb_series = pd.Series(index=self.data_df.index, dtype=object)
        iterable = self.data_df.index.to_list()
        total = len(iterable)
        failed = 0
        fail_threshold = self._get_fail_threshold()
        try:
            # Use tqdm for a progress bar if available, but don't require it.
            from tqdm import tqdm  # type: ignore[import-not-found]

            iterable = tqdm(iterable)
        except ImportError:
            # Fall back to plain iteration without a progress bar.
            pass

        for idx, (file, start, end) in enumerate(iterable):
            try:
                emb = extract_fn(file, start, end)
                emb_series.iloc[idx] = emb
            except EXTRACTION_ERRORS as e:
                self.util.warn(f"skipping {file}: {e}")
                failed += 1

        if failed > 0:
            self.util.warn(
                f"Feature extraction: {failed}/{total} files failed"
                f" ({100 * failed / total:.1f}%)"
            )
            if total > 0 and failed / total > fail_threshold:
                self.util.error(
                    f"Extraction failure rate {failed / total:.0%} exceeds"
                    f" threshold {fail_threshold:.0%}"
                )

        valid = emb_series.notna()
        if not valid.all():
            emb_series = emb_series[valid]
        if frame_step is not None:
            return self._frames_df(emb_series, frame_step)
        return pd.DataFrame(emb_series.values.tolist(), index=emb_series.index)

    @staticmethod
    def _frames_df(emb_series, frame_step):
        """One row per frame from a series of (frames, dims) arrays, index
        (file, start, end, frame), float32 to save memory."""
        from nkululeko.utils.sequences import sequence_index

        arrays = [np.asarray(emb, dtype=np.float32) for emb in emb_series.values]
        indexes = [
            sequence_index(segment, np.arange(len(arr)) * frame_step)
            for segment, arr in zip(emb_series.index, arrays)
        ]
        index = indexes[0].append(indexes[1:]) if indexes else None
        values = np.concatenate(arrays) if arrays else np.zeros((0, 0))
        return pd.DataFrame(values, index=index)

    def _ssl_frame_step(self):
        """Time between the frames of a wav2vec2-style model in seconds:
        the product of its convolution strides at 16 kHz (20 ms)."""
        return float(np.prod(self.model.config.conv_stride)) / 16000

    def _sample_cache_path(self, cache_dir, index_tuple, suffix=""):
        """Build a collision-safe per-sample feature cache path (issue #429).

        Used by feature sets that cache one CSV per (file, start, end)
        sample (e.g. Audwav2vec2Set, AudmodelSet). Keyed by a hash of the
        *full* file path, not just its basename: two different files that
        happen to share a basename and segment duration (e.g. the same
        utterance filename recorded under two different conditions/
        speakers/directories) must not collide and silently return each
        other's cached features -- the basename alone is not unique.

        Args:
            cache_dir: directory to place the cache file in.
            index_tuple: (file, start, end) as found in data_df.index.
            suffix: extra string appended before the extension (e.g. a
                model-layer tag), to keep otherwise-identical samples
                extracted under different settings from colliding too.
        """
        file, start, end = index_tuple[0], index_tuple[1], index_tuple[2]
        start_s = start.total_seconds() if not pd.isna(start) else 0
        end_s = end.total_seconds() if not pd.isna(end) else -1
        path_hash = hashlib.md5(str(file).encode("utf-8")).hexdigest()
        cache_name = (
            f"{audeer.basename_wo_ext(str(file))}_{path_hash}_{start_s}_{end_s}{suffix}"
        )
        return audeer.path(cache_dir, cache_name + ".csv")

    def _read_sample_cache(self, cache_path):
        """Read a per-sample feature cache CSV at the path returned by
        _sample_cache_path(), normalizing column labels back to integers
        when no real names were ever given (issue #429).

        CSV headers are always strings. A feature set that never names its
        columns (e.g. Audwav2vec2Set) writes a plain integer RangeIndex, so
        the CSV round-trips it as digit strings "0", "1", .... Without
        converting those back to integers, pd.concat() of a cached row
        (string column labels) with a freshly-extracted row (integer
        column labels) would treat them as different columns entirely,
        silently doubling the column count and filling half of it with
        NaN. A feature set that *does* give its columns real names (e.g.
        AudmodelSet's output-head labels, issue #459) keeps them as-is --
        those aren't the digit-string artifact this guards against.

        Also normalizes the same `audformat.utils.read_csv` edge case
        `read_cached_df` (nkululeko/utils/dataframe.py) already guards
        against: a single-data-column CSV (a one-dimensional feature, e.g.
        AudmodelSet with a scalar embedding) comes back as a bare
        pd.Series rather than a DataFrame, which has no `.columns` to
        reset at all.
        """
        df_part = audformat.utils.read_csv(cache_path)
        if isinstance(df_part, pd.Series):
            df_part = df_part.to_frame()
        elif isinstance(df_part, pd.Index):
            df_part = pd.DataFrame(index=df_part)
        if list(df_part.columns) == [str(i) for i in range(len(df_part.columns))]:
            df_part.columns = range(len(df_part.columns))
        return df_part

    def filter(self):
        """Restrict ``self.df`` to the relevant samples and chosen features.

        Keeps only the rows that are present in ``self.data_df`` and, if
        ``[FEATS] features`` lists feature names, only those columns (names
        that do not exist are skipped with a warning). ``os.features`` and
        ``praat.features`` do the same for one feature type and take precedence
        over ``features``. If no option is set, or none of the listed features
        exist, all columns are kept.
        Modifies ``self.df`` in place; returns nothing.
        """
        # use only the features that are indexed in the target dataframes
        self.df = self.util.filter_filepath(self.data_df, self.df)
        try:
            # use only some features
            feats_config = self.context.config["FEATS"]
            option = "features"
            # not for all types: sptk.features lists the transforms to compute
            if self.feats_type in ("os", "praat"):
                own_option = f"{self.feats_type}.features"
                if own_option in feats_config:
                    option = own_option
            selected_features = ast.literal_eval(feats_config[option])
            self.util.debug(f"selecting features: {selected_features}")
            sel_feats_df = pd.DataFrame()
            hit = False
            for feat in selected_features:
                try:
                    sel_feats_df[feat] = self.df[feat]
                    hit = True
                except KeyError:
                    self.util.warn(f"non existent feature in {self.feats_type}: {feat}")
                    pass
            if hit:
                self.df = sel_feats_df
                self.util.debug(
                    f"new feats shape after selecting features for {self.feats_type}: {self.df.shape}"
                )
        except KeyError:
            pass
