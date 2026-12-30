# test_dataframe.py - unit tests for nkululeko/utils/dataframe.py
import configparser
import math
import os
import tempfile
import unittest
from datetime import timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

import nkululeko.glob_conf as glob_conf
from nkululeko.utils.dataframe import (
    cache_has_source_db,
    latest_source_csv_mtime,
    remap_augmented_index,
    should_reuse_file,
    should_reuse_split,
    split_cache_paths,
    tag_source_db,
)
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.util import Util


def make_util(bins_labels=""):
    c = configparser.ConfigParser()
    c.read_string(f"""
[EXP]
name = test
root = /tmp
[DATA]
databases = ["emodb"]
target = emotion
{bins_labels}
[MODEL]
type = svm
[FEATS]
type = os
""")
    glob_conf.config = c
    return Util("test")


class TestDataFrameMixin(unittest.TestCase):
    # --- is_categorical ---

    def test_is_categorical_object(self):
        u = make_util()
        s = pd.Series(["a", "b", "c"])
        self.assertTrue(u.is_categorical(s))

    def test_is_categorical_string_dtype(self):
        u = make_util()
        s = pd.Series(["a", "b"], dtype="string")
        self.assertTrue(u.is_categorical(s))

    def test_is_categorical_category(self):
        u = make_util()
        s = pd.Series(["a", "b"], dtype="category")
        self.assertTrue(u.is_categorical(s))

    def test_is_categorical_numeric_is_false(self):
        u = make_util()
        s = pd.Series([1.0, 2.0, 3.0])
        self.assertFalse(u.is_categorical(s))

    # --- scale_to_range ---

    def test_scale_to_range_basic(self):
        u = make_util()
        result = u.scale_to_range([1, 2, 3, 4, 5], 0, 1)
        self.assertAlmostEqual(result[0], 0.0)
        self.assertAlmostEqual(result[-1], 1.0)

    def test_scale_to_range_custom_bounds(self):
        u = make_util()
        result = u.scale_to_range([0, 10], -1, 1)
        self.assertAlmostEqual(result[0], -1.0)
        self.assertAlmostEqual(result[-1], 1.0)

    def test_scale_to_range_constant_values(self):
        u = make_util()
        result = u.scale_to_range([5, 5, 5], 0, 1)
        # all values become midpoint
        self.assertTrue(all(math.isclose(v, 0.5) for v in result))

    def test_scale_to_range_empty(self):
        u = make_util()
        result = u.scale_to_range([])
        self.assertEqual(len(result), 0)

    # --- continuous_to_categorical ---

    def test_continuous_to_categorical_default_bins(self):
        u = make_util()
        series = pd.Series(np.linspace(0, 1, 100))
        result = u.continuous_to_categorical(series)
        self.assertEqual(str(result.dtype), "category")
        unique_vals = set(result.unique())
        self.assertEqual(unique_vals, {"0_low", "1_middle", "2_high"})

    def test_continuous_to_categorical_custom_bins(self):
        u = make_util(
            bins_labels='bins = [-1000000, 0.5, 1000000]\nlabels = ["low", "high"]'
        )
        series = pd.Series([0.0, 0.3, 0.7, 1.0])
        result = u.continuous_to_categorical(series)
        self.assertIn("low", result.values)
        self.assertIn("high", result.values)

    def test_continuous_to_categorical_nan_does_not_corrupt_other_rows(self):
        """Review on #466: a retained NaN (GH #461 -- an attribute column
        can legitimately have missing values now, instead of every row
        with a missing value being dropped) must not corrupt the bin
        assignment for the rest of the column. A plain np.quantile() on a
        series containing NaN returns NaN cut points, so every row -- not
        just the missing one -- used to land in the same bogus bin."""
        u = make_util()
        series = pd.Series([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = u.continuous_to_categorical(series)
        non_missing_labels = set(result[series.notna()].unique())
        self.assertEqual(non_missing_labels, {"0_low", "1_middle", "2_high"})

    def test_continuous_to_categorical_preserves_missing_as_nan(self):
        u = make_util()
        series = pd.Series([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = u.continuous_to_categorical(series)
        self.assertTrue(pd.isna(result.iloc[3]))

    # --- _bin_distributions ---

    def test_bin_distributions_default(self):
        u = make_util()
        truths = np.linspace(0, 1, 100)
        preds = np.linspace(0, 1, 100)
        t_binned, p_binned = u._bin_distributions(truths, preds)
        # 3 bins → values 0, 1, 2
        self.assertEqual(set(np.unique(t_binned)), {0, 1, 2})

    def test_bin_distributions_custom(self):
        u = make_util(bins_labels="bins = [-1000000, 0.5, 1000000]")
        truths = np.array([0.1, 0.9])
        preds = np.array([0.2, 0.8])
        t_binned, p_binned = u._bin_distributions(truths, preds)
        self.assertEqual(t_binned[0], 0)
        self.assertEqual(t_binned[1], 1)

    # --- copy_flags ---

    def test_copy_flags(self):
        u = make_util()
        src = pd.DataFrame()
        src.is_train = True
        src.is_test = False
        dst = pd.DataFrame()
        u.copy_flags(src, dst)
        self.assertTrue(dst.is_train)
        self.assertFalse(dst.is_test)

    def test_copy_flags_missing_attr_ignored(self):
        u = make_util()
        src = pd.DataFrame()  # no flags set
        dst = pd.DataFrame()
        u.copy_flags(src, dst)  # should not raise
        self.assertFalse(hasattr(dst, "is_train"))

    # --- df_to_cont_dict ---

    def test_df_to_cont_dict(self):
        u = make_util()
        df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        result = u.df_to_cont_dict(df, "x", "y")
        self.assertEqual(result["x"], [1.0, 2.0])
        self.assertEqual(result["y"], [3.0, 4.0])

    # --- df_to_categorical_dict ---

    def test_df_to_categorical_dict(self):
        u = make_util()
        df = pd.DataFrame(
            {
                "emotion": ["happy", "sad", "happy"],
                "score": [0.8, 0.6, 0.9],
            }
        )
        result, mean_count = u.df_to_categorical_dict(df, "emotion", "score")
        self.assertIn("happy", result)
        self.assertEqual(len(result["happy"]), 2)
        self.assertAlmostEqual(mean_count, 1.5)

    def test_df_to_categorical_dict_drops_missing_values(self):
        """Review on #466: value_column can now legitimately contain NaN
        (GH #461 -- an attribute column's missing rows are no longer
        dropped). The downstream significance tests' check_na()
        (utils/stats.py) crashes with AttributeError on a plain Python
        list containing NaN (it calls a.size and does boolean-array
        assignment, neither of which a list supports), so missing values
        must be excluded here rather than passed through."""
        u = make_util()
        df = pd.DataFrame(
            {
                "emotion": ["happy", "sad", "happy", "happy"],
                "score": [0.8, 0.6, np.nan, 0.9],
            }
        )
        result, mean_count = u.df_to_categorical_dict(df, "emotion", "score")
        self.assertEqual(result["happy"], [0.8, 0.9])
        self.assertNotIn(np.nan, result["happy"])

    # --- is_dict_with_string_values ---

    def test_is_dict_with_string_values_true(self):
        u = make_util()
        self.assertTrue(u.is_dict_with_string_values({"a": "x", "b": "y"}))

    def test_is_dict_with_string_values_false(self):
        u = make_util()
        self.assertFalse(u.is_dict_with_string_values({"a": 1, "b": "y"}))

    def test_is_dict_with_string_values_not_dict(self):
        u = make_util()
        self.assertFalse(u.is_dict_with_string_values("not a dict"))

    # --- map_labels ---

    def test_map_labels_basic(self):
        u = make_util()
        df = pd.DataFrame({"emotion": ["happy", "sad", "angry"]})
        mapping = {"happy": "pos", "sad": "neg", "angry": "neg"}
        result = u.map_labels(df, "emotion", mapping)
        self.assertEqual(list(result["emotion"]), ["pos", "neg", "neg"])

    def test_map_labels_comma_key(self):
        u = make_util()
        df = pd.DataFrame({"emotion": ["happy", "excited"]})
        mapping = {"happy, excited": "pos"}
        result = u.map_labels(df, "emotion", mapping)
        self.assertEqual(list(result["emotion"]), ["pos", "pos"])

    # --- Additional tests for uncovered lines ---

    def test_is_numeric(self):
        u = make_util()
        s = pd.Series([1.0, 2.0, 3.0])
        self.assertTrue(u.is_numeric(s))

        s_str = pd.Series(["a", "b", "c"])
        self.assertFalse(u.is_numeric(s_str))

    def test_make_segmented_index_empty(self):
        u = make_util()
        df = pd.DataFrame()
        result = u.make_segmented_index(df)
        self.assertTrue(result.empty)

    def test_get_labels(self):
        c = configparser.ConfigParser()
        c.read_string("""
[EXP]
name = test
root = /tmp
[DATA]
databases = ["emodb"]
target = emotion
labels = ["happy", "sad"]
[MODEL]
type = svm
[FEATS]
type = os
""")
        glob_conf.config = c
        u = Util("test")
        result = u.get_labels()
        self.assertEqual(result, ["happy", "sad"])

    def test_df_to_cont_dict_missing_column1(self):
        u = make_util()
        df = pd.DataFrame({"y": [3.0, 4.0]})
        with self.assertRaises(NkululukoError):
            u.df_to_cont_dict(df, "x", "y")

    def test_df_to_cont_dict_missing_column2(self):
        u = make_util()
        df = pd.DataFrame({"x": [1.0, 2.0]})
        with self.assertRaises(NkululukoError):
            u.df_to_cont_dict(df, "x", "y")

    def test_df_to_categorical_dict_missing_categorical_column(self):
        u = make_util()
        df = pd.DataFrame({"score": [0.8, 0.6]})
        with self.assertRaises(NkululukoError):
            u.df_to_categorical_dict(df, "emotion", "score")

    def test_df_to_categorical_dict_missing_value_column(self):
        u = make_util()
        df = pd.DataFrame({"emotion": ["happy", "sad"]})
        with self.assertRaises(NkululukoError):
            u.df_to_categorical_dict(df, "emotion", "score")

    def test_is_dict_with_string_values_exception(self):
        u = make_util()
        # Create a dict that might trigger exception in all() check
        # This tests the exception handling
        result = u.is_dict_with_string_values({"a": object()})
        self.assertFalse(result)


class TestSegmentSilence(unittest.TestCase):
    """Unit tests for segment_silence() in nkululeko/utils/dataframe.py."""

    @classmethod
    def setUpClass(cls):
        from nkululeko.utils.dataframe import segment_silence

        cls.segment_silence = staticmethod(segment_silence)

    def _make_seg_df(self, entries, columns=None):
        """Build a segmented-index DataFrame from (file, start_sec, end_sec) tuples."""
        idx = pd.MultiIndex.from_tuples(
            [(f, timedelta(seconds=s), timedelta(seconds=e)) for f, s, e in entries],
            names=["file", "start", "end"],
        )
        data = {col: [None] * len(entries) for col in (columns or [])}
        return pd.DataFrame(data, index=idx)

    def test_segment_silence_basic_gap(self):
        """Two speech segments separated by a gap yield exactly one silence row."""
        df = self._make_seg_df([("f.wav", 1.0, 3.0), ("f.wav", 5.0, 7.0)])
        result = self.segment_silence(df, with_borders=False)
        self.assertEqual(len(result), 1)
        self.assertEqual(
            result.index[0], ("f.wav", timedelta(seconds=3), timedelta(seconds=5))
        )

    def test_segment_silence_multiple_files(self):
        """Each file's gaps are computed independently."""
        df = self._make_seg_df(
            [
                ("a.wav", 0.0, 2.0),
                ("a.wav", 4.0, 6.0),
                ("b.wav", 1.0, 3.0),
                ("b.wav", 7.0, 9.0),
            ]
        )
        result = self.segment_silence(df, with_borders=False)
        self.assertEqual(len(result), 2)
        files = result.index.get_level_values("file").tolist()
        self.assertIn("a.wav", files)
        self.assertIn("b.wav", files)
        # a.wav gap: 2→4, b.wav gap: 3→7
        a_row = result[result.index.get_level_values("file") == "a.wav"]
        self.assertEqual(a_row.index[0][1], timedelta(seconds=2))
        self.assertEqual(a_row.index[0][2], timedelta(seconds=4))
        b_row = result[result.index.get_level_values("file") == "b.wav"]
        self.assertEqual(b_row.index[0][1], timedelta(seconds=3))
        self.assertEqual(b_row.index[0][2], timedelta(seconds=7))

    def test_segment_silence_with_borders_leading(self):
        """with_borders=True adds a leading silence when first segment starts after t=0."""
        df = self._make_seg_df([("f.wav", 2.0, 4.0), ("f.wav", 6.0, 8.0)])
        result = self.segment_silence(df, with_borders=True)
        # Should have: leading silence (0→2) + gap (4→6)
        self.assertEqual(len(result), 2)
        starts = result.index.get_level_values("start").tolist()
        self.assertIn(timedelta(0), starts)

    def test_segment_silence_with_borders_no_leading(self):
        """with_borders=True does NOT add a leading silence when first segment starts at t=0."""
        df = self._make_seg_df([("f.wav", 0.0, 2.0), ("f.wav", 4.0, 6.0)])
        result = self.segment_silence(df, with_borders=True)
        # Only the gap (2→4), no leading silence
        self.assertEqual(len(result), 1)
        self.assertNotIn(timedelta(0), result.index.get_level_values("start").tolist())

    def test_segment_silence_adjacent_segments(self):
        """Adjacent segments (end == next start) produce no silence row."""
        df = self._make_seg_df([("f.wav", 0.0, 3.0), ("f.wav", 3.0, 6.0)])
        result = self.segment_silence(df, with_borders=False)
        self.assertEqual(len(result), 0)

    def test_segment_silence_overlapping_segments(self):
        """Overlapping segments produce no silence row."""
        # Second interval starts before the first one ends (true overlap).
        df = self._make_seg_df([("f.wav", 0.0, 5.0), ("f.wav", 3.0, 7.0)])
        result = self.segment_silence(df, with_borders=False)
        self.assertEqual(len(result), 0)

    def test_segment_silence_segment_within_another(self):
        """The gap starts after the latest end, not after the last segment."""
        df = self._make_seg_df(
            [("f.wav", 0.0, 3.0), ("f.wav", 1.0, 2.0), ("f.wav", 4.0, 5.0)]
        )
        result = self.segment_silence(df, with_borders=False)
        self.assertEqual(
            list(result.index), [("f.wav", timedelta(seconds=3), timedelta(seconds=4))]
        )

    def test_segment_silence_with_borders_overlap_at_the_end(self):
        df = self._make_seg_df([("f.wav", 0.0, 3.0), ("f.wav", 1.0, 2.0)])
        result = self.segment_silence(df, with_borders=True)
        self.assertEqual(len(result), 0)

    def test_segment_silence_until_the_end_of_the_file(self):
        """With borders, the silence after the last speech is included."""
        df = self._make_seg_df(
            [("f.wav", 1.0, 5.0), ("f.wav", 2.0, 3.0), ("g.wav", 0.0, 2.0)]
        )
        # the difference for g.wav is only a rounding error
        durations = {"f.wav": 8.0, "g.wav": 2.0004}
        result = self.segment_silence(df, with_borders=True, file_durations=durations)
        self.assertEqual(
            list(result.index),
            [
                ("f.wav", timedelta(0), timedelta(seconds=1)),
                ("f.wav", timedelta(seconds=5), timedelta(seconds=8)),
            ],
        )
        result = self.segment_silence(df, with_borders=False, file_durations=durations)
        self.assertEqual(len(result), 0)

    def test_segment_silence_empty(self):
        """An empty input DataFrame returns an empty DataFrame."""
        df = self._make_seg_df([])
        result = self.segment_silence(df, with_borders=False)
        self.assertEqual(len(result), 0)

    def test_segment_silence_empty_with_borders(self):
        """Empty input with borders enabled still returns an empty DataFrame."""
        df = self._make_seg_df([])
        result = self.segment_silence(df, with_borders=True)
        self.assertEqual(len(result), 0)

    def test_segment_silence_single_segment(self):
        """A single segment per file with no gaps yields no silence rows."""
        df = self._make_seg_df([("f.wav", 1.0, 3.0)])
        result = self.segment_silence(df, with_borders=False)
        self.assertEqual(len(result), 0)

    def test_segment_silence_remove_speaker_id(self):
        """remove_speaker_id=True sets the speaker column to 'silence'."""
        df = self._make_seg_df(
            [("f.wav", 0.0, 2.0), ("f.wav", 4.0, 6.0)],
            columns=["speaker"],
        )
        df["speaker"] = "spk1"
        result = self.segment_silence(df, with_borders=False, remove_speaker_id=True)
        self.assertEqual(len(result), 1)
        self.assertEqual(result["speaker"].iloc[0], "silence")


class TestSplitCachePaths(unittest.TestCase):
    def test_split3_false_has_train_and_test_only(self):
        paths = split_cache_paths("/some/store/", False)
        self.assertEqual(set(paths.keys()), {"train", "test"})

    def test_split3_true_adds_dev(self):
        paths = split_cache_paths("/some/store/", True)
        self.assertEqual(set(paths.keys()), {"train", "test", "dev"})

    def test_paths_are_under_store(self):
        paths = split_cache_paths("/some/store/", False)
        self.assertEqual(paths["train"], os.path.join("/some/store/", "traindf.csv"))
        self.assertEqual(paths["test"], os.path.join("/some/store/", "testdf.csv"))


class TestShouldReuseSplit(unittest.TestCase):
    """Direct unit tests for should_reuse_split -- previously only ever
    exercised indirectly (through Datasplitter.fill_train_and_tests) or
    monkeypatched out entirely (in test_dataset_prepare.py), so the real
    predicate itself had no direct coverage."""

    def _make_util(self, store, no_reuse=False):
        util = MagicMock()
        util.config_val_bool.return_value = no_reuse
        util.get_path.return_value = store
        return util

    def test_true_when_no_reuse_false_and_all_files_exist(self):
        with tempfile.TemporaryDirectory() as store:
            store = store + os.sep
            for fname in ("traindf.csv", "testdf.csv"):
                open(os.path.join(store, fname), "w").close()
            util = self._make_util(store, no_reuse=False)

            self.assertTrue(should_reuse_split(util, split3=False))

    def test_false_when_no_reuse_true_even_if_files_exist(self):
        with tempfile.TemporaryDirectory() as store:
            store = store + os.sep
            for fname in ("traindf.csv", "testdf.csv"):
                open(os.path.join(store, fname), "w").close()
            util = self._make_util(store, no_reuse=True)

            self.assertFalse(should_reuse_split(util, split3=False))
            # no_reuse must short-circuit before even resolving the store
            # path -- file presence shouldn't matter once it's True.
            util.get_path.assert_not_called()

    def test_false_when_a_required_file_is_missing(self):
        with tempfile.TemporaryDirectory() as store:
            store = store + os.sep
            open(os.path.join(store, "traindf.csv"), "w").close()
            # testdf.csv intentionally missing.
            util = self._make_util(store, no_reuse=False)

            self.assertFalse(should_reuse_split(util, split3=False))

    def test_split3_requires_devdf_too(self):
        with tempfile.TemporaryDirectory() as store:
            store = store + os.sep
            for fname in ("traindf.csv", "testdf.csv"):
                open(os.path.join(store, fname), "w").close()
            util = self._make_util(store, no_reuse=False)

            self.assertFalse(should_reuse_split(util, split3=True))

            open(os.path.join(store, "devdf.csv"), "w").close()
            self.assertTrue(should_reuse_split(util, split3=True))

    def test_split3_false_does_not_require_devdf(self):
        with tempfile.TemporaryDirectory() as store:
            store = store + os.sep
            for fname in ("traindf.csv", "testdf.csv"):
                open(os.path.join(store, fname), "w").close()
            util = self._make_util(store, no_reuse=False)

            self.assertTrue(should_reuse_split(util, split3=False))

    def test_missing_store_directory_returns_false(self):
        util = self._make_util("/no/such/store/dir/", no_reuse=False)

        self.assertFalse(should_reuse_split(util, split3=False))

    def test_source_mtime_none_skips_the_staleness_check(self):
        """Default behavior: no dataset is CSV-backed (or the caller
        didn't ask), so should_reuse_split falls back to the pre-#459
        file-existence-only check."""
        with tempfile.TemporaryDirectory() as store:
            store = store + os.sep
            for fname in ("traindf.csv", "testdf.csv"):
                open(os.path.join(store, fname), "w").close()
            util = self._make_util(store, no_reuse=False)

            self.assertTrue(should_reuse_split(util, split3=False, source_mtime=None))

    def test_true_when_source_is_older_than_cache(self):
        with tempfile.TemporaryDirectory() as store:
            store = store + os.sep
            for fname in ("traindf.csv", "testdf.csv"):
                open(os.path.join(store, fname), "w").close()
            util = self._make_util(store, no_reuse=False)
            cache_mtime = min(
                os.path.getmtime(os.path.join(store, f))
                for f in ("traindf.csv", "testdf.csv")
            )

            self.assertTrue(
                should_reuse_split(util, split3=False, source_mtime=cache_mtime - 10)
            )

    def test_false_and_warns_when_source_is_newer_than_cache(self):
        """GH #459: a column added to the data CSV after the split was
        cached must not be silently hidden behind a reused stale split."""
        with tempfile.TemporaryDirectory() as store:
            store = store + os.sep
            for fname in ("traindf.csv", "testdf.csv"):
                open(os.path.join(store, fname), "w").close()
            util = self._make_util(store, no_reuse=False)
            cache_mtime = max(
                os.path.getmtime(os.path.join(store, f))
                for f in ("traindf.csv", "testdf.csv")
            )

            self.assertFalse(
                should_reuse_split(util, split3=False, source_mtime=cache_mtime + 10)
            )
            self.assertTrue(util.warn.called)


class TestLatestSourceCsvMtime(unittest.TestCase):
    """Direct unit tests for latest_source_csv_mtime (GH #459 item 5(b))."""

    def _util(self, data_files):
        util = MagicMock()
        util.config_val_data.side_effect = lambda name, key, default: data_files.get(
            name, default
        )
        return util

    def test_none_when_no_dataset_is_csv_backed(self):
        # audb-managed datasets: DATA.<name> isn't a local file path at all.
        util = self._util({"mydb": "mydb"})

        self.assertIsNone(latest_source_csv_mtime(["mydb"], util))

    def test_returns_mtime_of_the_one_csv_backed_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "data.csv")
            open(csv_path, "w").close()
            util = self._util({"mydb": csv_path})

            result = latest_source_csv_mtime(["mydb"], util)

            self.assertEqual(result, os.path.getmtime(csv_path))

    def test_returns_max_across_multiple_csv_backed_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            older = os.path.join(tmp, "older.csv")
            newer = os.path.join(tmp, "newer.csv")
            open(older, "w").close()
            open(newer, "w").close()
            os.utime(older, (1, 1))
            util = self._util({"a": older, "b": newer})

            result = latest_source_csv_mtime(["a", "b"], util)

            self.assertEqual(result, os.path.getmtime(newer))

    def test_skips_datasets_whose_source_file_does_not_exist(self):
        util = self._util({"audb_db": "audb_db", "missing": "/no/such/file.csv"})

        self.assertIsNone(latest_source_csv_mtime(["audb_db", "missing"], util))


class TestShouldReuseFile(unittest.TestCase):
    """Direct unit tests for should_reuse_file -- the general single-file
    counterpart to should_reuse_split, shared by Featureset._needs_extraction
    (feature caches) and AugmenterSilero (denoised-audio cache), replacing
    several independent, differently-buggy copies of the same no_reuse +
    os.path.isfile check."""

    def _make_util(self, bool_values):
        """bool_values: {(section, key): return_value} for config_val_bool."""
        util = MagicMock()
        util.config_val_bool.side_effect = (
            lambda section, key, default=False: bool_values.get((section, key), default)
        )
        return util

    def test_false_when_storage_missing(self):
        util = self._make_util({})
        self.assertFalse(should_reuse_file(util, "FEATS", "/no/such/file.pkl"))

    def test_true_when_storage_exists_and_no_reuse_false(self):
        with tempfile.NamedTemporaryFile() as f:
            util = self._make_util({("FEATS", "no_reuse"): False})
            self.assertTrue(should_reuse_file(util, "FEATS", f.name))

    def test_false_when_no_reuse_true_even_if_storage_exists(self):
        with tempfile.NamedTemporaryFile() as f:
            util = self._make_util({("FEATS", "no_reuse"): True})
            self.assertFalse(should_reuse_file(util, "FEATS", f.name))

    def test_force_key_set_forces_recompute(self):
        with tempfile.NamedTemporaryFile() as f:
            util = self._make_util(
                {
                    ("FEATS", "no_reuse"): False,
                    ("FEATS", "needs_feature_extraction"): True,
                }
            )
            self.assertFalse(
                should_reuse_file(
                    util, "FEATS", f.name, force_key="needs_feature_extraction"
                )
            )

    def test_force_key_not_set_reuses_normally(self):
        with tempfile.NamedTemporaryFile() as f:
            util = self._make_util(
                {
                    ("FEATS", "no_reuse"): False,
                    ("FEATS", "needs_feature_extraction"): False,
                }
            )
            self.assertTrue(
                should_reuse_file(
                    util, "FEATS", f.name, force_key="needs_feature_extraction"
                )
            )

    def test_force_key_none_ignores_that_check_entirely(self):
        """Callers with no force flag (e.g. AugmenterSilero, DATA section)
        must not be affected by an unrelated force_key being absent."""
        with tempfile.NamedTemporaryFile() as f:
            util = self._make_util({("DATA", "no_reuse"): False})
            self.assertTrue(should_reuse_file(util, "DATA", f.name))


class TestRemapAugmentedIndex(unittest.TestCase):
    """Direct unit tests for the file-index remap shared by the augmenters
    (AugmenterAudiomentations, AugmenterAuglib, AugmenterSilero) -- extracted
    from three copies of the same ~10-line block so a future fix only needs
    to be applied once."""

    def _make_df(self, files, labels=None):
        starts = [pd.Timedelta(0)] * len(files)
        ends = [pd.Timedelta(seconds=1)] * len(files)
        idx = pd.MultiIndex.from_arrays(
            [files, starts, ends], names=["file", "start", "end"]
        )
        labels = labels if labels is not None else list(range(len(files)))
        return pd.DataFrame({"label": labels}, index=idx)

    def test_file_level_remapped(self):
        df = self._make_df(["a.wav", "b.wav"])
        index_map = {"a.wav": "new_a.wav", "b.wav": "new_b.wav"}

        df_ret = remap_augmented_index(df, index_map)

        self.assertEqual(
            list(df_ret.index.get_level_values(0)), ["new_a.wav", "new_b.wav"]
        )

    def test_start_end_levels_preserved(self):
        df = self._make_df(["a.wav"])
        df.index = pd.MultiIndex.from_arrays(
            [["a.wav"], [pd.Timedelta(seconds=3)], [pd.Timedelta(seconds=5)]],
            names=["file", "start", "end"],
        )
        index_map = {"a.wav": "new_a.wav"}

        df_ret = remap_augmented_index(df, index_map)

        self.assertEqual(df_ret.index.get_level_values(1)[0], pd.Timedelta(seconds=3))
        self.assertEqual(df_ret.index.get_level_values(2)[0], pd.Timedelta(seconds=5))

    def test_other_columns_preserved(self):
        df = self._make_df(["a.wav"], labels=["happy"])
        index_map = {"a.wav": "new_a.wav"}

        df_ret = remap_augmented_index(df, index_map)

        self.assertEqual(list(df_ret["label"]), ["happy"])

    def test_repeated_file_across_segments_all_remapped(self):
        """A segmented dataframe can list the same file for multiple rows;
        every row must be remapped, not just the first."""
        idx = pd.MultiIndex.from_arrays(
            [
                ["a.wav", "a.wav"],
                [pd.Timedelta(0), pd.Timedelta(seconds=1)],
                [pd.Timedelta(seconds=1), pd.Timedelta(seconds=2)],
            ],
            names=["file", "start", "end"],
        )
        df = pd.DataFrame({"label": [0, 1]}, index=idx)
        index_map = {"a.wav": "new_a.wav"}

        df_ret = remap_augmented_index(df, index_map)

        self.assertEqual(list(df_ret.index.get_level_values(0)), ["new_a.wav"] * 2)

    def test_original_df_not_mutated(self):
        df = self._make_df(["a.wav"])
        index_map = {"a.wav": "new_a.wav"}

        remap_augmented_index(df, index_map)

        self.assertEqual(df.index.get_level_values(0)[0], "a.wav")


class TestCacheHasSourceDb(unittest.TestCase):
    """Caches written before pooled rows were tagged with source_db must be
    treated as stale, because the origin cannot be recovered after pooling."""

    def _write(self, store, name, df):
        path = os.path.join(store, name)
        df.to_csv(path, index=False)
        return path

    def test_true_when_column_present(self):
        with tempfile.TemporaryDirectory() as store:
            path = self._write(
                store, "a.csv", pd.DataFrame({"file": ["x"], "source_db": ["db"]})
            )
            self.assertTrue(cache_has_source_db(path))

    def test_false_when_rows_but_no_column(self):
        with tempfile.TemporaryDirectory() as store:
            path = self._write(store, "a.csv", pd.DataFrame({"file": ["x"]}))
            self.assertFalse(cache_has_source_db(path))

    def test_true_for_empty_cache(self):
        with tempfile.TemporaryDirectory() as store:
            path = self._write(store, "a.csv", pd.DataFrame({"file": []}))
            self.assertTrue(cache_has_source_db(path))
            empty = os.path.join(store, "zero.csv")
            open(empty, "w").close()
            self.assertTrue(cache_has_source_db(empty))

    def test_should_reuse_split_false_for_old_cache(self):
        with tempfile.TemporaryDirectory() as store:
            util = MagicMock()
            util.config_val_bool.return_value = False
            util.get_path.return_value = store + os.sep
            for name in ("traindf.csv", "testdf.csv"):
                self._write(store, name, pd.DataFrame({"file": ["x"]}))
            self.assertFalse(should_reuse_split(util, split3=False))
            for name in ("traindf.csv", "testdf.csv"):
                self._write(
                    store,
                    name,
                    pd.DataFrame({"file": ["x"], "source_db": ["db"]}),
                )
            self.assertTrue(should_reuse_split(util, split3=False))


class TestTagSourceDb(unittest.TestCase):
    """GH #482/#486: pooled rows must end up tagged with the real database
    they came from, whether that's the DATA section name (the normal case)
    or an already-correct per-row value an aug_train.py CSV carries in."""

    def test_overwrites_when_not_marked_augmented(self):
        df = pd.DataFrame({"x": [1, 2]})
        out = tag_source_db(df, "a", keep_existing=False)
        self.assertEqual(list(out["source_db"]), ["a", "a"])

    def test_overwrites_preexisting_column_when_not_marked_augmented(self):
        """A dataset's own unrelated source_db column (e.g. a train.csv
        exported from an earlier nkululeko run) is not, by itself, a signal
        to keep -- only the explicit is_augmented marker is (see
        Datasplitter.fill_train_and_tests())."""
        df = pd.DataFrame({"source_db": ["stale_x", "stale_y"]})
        out = tag_source_db(df, "a", keep_existing=False)
        self.assertEqual(list(out["source_db"]), ["a", "a"])

    def test_keeps_preexisting_column_when_marked_augmented(self):
        df = pd.DataFrame({"source_db": ["a", "b"]})
        out = tag_source_db(df, "aug_traditional", keep_existing=True)
        self.assertEqual(list(out["source_db"]), ["a", "b"])

    def test_assigns_when_marked_augmented_but_column_absent(self):
        """keep_existing only applies when there is something to keep."""
        df = pd.DataFrame({"x": [1]})
        out = tag_source_db(df, "aug_traditional", keep_existing=True)
        self.assertEqual(list(out["source_db"]), ["aug_traditional"])

    def test_backfills_missing_values_when_marked_augmented(self):
        df = pd.DataFrame({"source_db": ["a", None, float("nan")]})
        out = tag_source_db(df, "aug_traditional", keep_existing=True)
        self.assertEqual(
            list(out["source_db"]), ["a", "aug_traditional", "aug_traditional"]
        )

    def test_does_not_mutate_the_input_dataframe(self):
        df = pd.DataFrame({"x": [1, 2]})
        tag_source_db(df, "a", keep_existing=False)
        self.assertNotIn("source_db", df.columns)

    def test_logs_a_debug_message_when_backfilling(self):
        df = pd.DataFrame({"source_db": ["a", None]})
        util = MagicMock()
        tag_source_db(df, "aug_traditional", keep_existing=True, util=util)
        util.debug.assert_called_once()


if __name__ == "__main__":
    unittest.main()
