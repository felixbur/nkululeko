"""Unified nkululeko prediction module.

Replaces the previous ``nkululeko.demo``, ``nkululeko.feature_demo`` and
``nkululeko.testing`` modules. Predicts labels from audio in four input modes
and two prediction sources.

Input (mutually exclusive):
    --file FILE [FILE ...]   one or more audio files. Writes per-file
                             ``<name>_result.txt`` next to each input file.
    --folder FOLDER          recursively scan a folder for audio files.
                             Writes a single CSV (see --outfile).
    --list CSV               a CSV containing audio paths. Existing columns
                             and index are preserved. Writes a single CSV.
    --mic                    record from the microphone in a loop and print
                             predictions to stdout.

For --folder/--list/--config (with --type model or --type feats), rows are
written to --outfile incrementally, right after each is predicted -- not
just once at the end. If a run is interrupted (crash, kill, Ctrl-C),
re-running the same command resumes from --outfile: rows that already have a
prediction are skipped and only the remaining rows are (re)computed, also those
of files that failed before. Pass --restart
to ignore an existing --outfile and recompute everything. (Autopredict
targets and --file/--mic are unaffected -- they don't support resume.)

Prediction source:
    --type feats (default)   use a feature extractor or autopredict target
                             named via --model. Autopredict targets are
                             age, gender, emotion, mos, snr, pesq, sdr, stoi,
                             arousal, valence, dominance, speaker, text,
                             textclassification, translation.
    --type model             load the experiment from --config and use its
                             best trained model.

Examples:
    python -m nkululeko.predict --file test.mp3 test2.wav --model emotion
    python -m nkululeko.predict --list testdata.csv --config config.ini --type model
    python -m nkululeko.predict --mic --config config.ini
"""

import argparse
import ast
import atexit
import configparser
import os
import shutil
import sys
import tempfile
from tracemalloc import start

import audformat
import audiofile
import numpy as np
import pandas as pd
from tqdm import tqdm

from nkululeko.constants import PREDICTED_LABEL_KEY, VERSION, SAMPLING_RATE
from nkululeko.experiment_context import ExperimentContext, set_context
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.files import find_files
from nkululeko.utils.targets import get_multi_targets
from nkululeko.utils.util import Util


AUTOPREDICT_TARGETS = {
    "speaker",
    "gender",
    "age",
    "snr",
    "mos",
    "pesq",
    "sdr",
    "stoi",
    "text",
    "textclassification",
    "translation",
    "arousal",
    "valence",
    "dominance",
    "emotion",
    "audmodel_pred",
}

AUDIO_EXTS = ["aac", "au", "flac", "m4a", "mp3", "ogg", "wav"]

DEFAULT_OUTFILE = "./prediction_result.csv"
MIC_DURATION_S = 5
MIC_SAMPLE_RATE = SAMPLING_RATE


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m nkululeko.predict",
        description=(
            "Unified nkululeko prediction. Predicts from a feature extractor, "
            "an autopredict target (age, gender, emotion, mos, ...), or a "
            "trained model (--type model)."
        ),
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--file",
        nargs="+",
        metavar="AUDIO",
        help=(
            "One or more audio files. Also accepts a single space-separated "
            "string, e.g. --file 'a.wav b.wav'. Writes per-file "
            "<name>_result.txt."
        ),
    )
    src.add_argument(
        "--folder",
        help="Folder to scan recursively for audio files.",
    )
    src.add_argument(
        "--list",
        dest="list_path",
        metavar="CSV",
        help=(
            "CSV file listing audio paths. Existing columns and index are "
            "preserved in the output."
        ),
    )
    src.add_argument(
        "--mic",
        action="store_true",
        help="Record from microphone and print predictions to stdout (loop).",
    )

    parser.add_argument(
        "--no_playback",
        action="store_true",
        help="Suppress playback of the recording in --mic mode.",
    )
    parser.add_argument(
        "--language",
        help=(
            "Language for the text/translation autopredict targets. "
            "For --model text it sets the Whisper source language "
            "(EXP.language). For --model translation it sets the Google "
            "Translate target language (PREDICT.target_language). "
            "ISO 639-1 code, e.g. 'en', 'de', 'pl'."
        ),
    )
    parser.add_argument(
        "--outfile",
        default=DEFAULT_OUTFILE,
        help=(
            f"Output CSV path for --list/--folder/--config (default: "
            f"{DEFAULT_OUTFILE}). Written incrementally, row by row; if it "
            "already has predictions from an earlier, interrupted run they "
            "are skipped and only the remaining rows are (re)computed. Use "
            "--restart to ignore it and start over."
        ),
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help=(
            "Ignore any existing --outfile content and recompute every row "
            "from scratch, instead of resuming from it."
        ),
    )
    parser.add_argument(
        "--model",
        help=(
            "Predictor name. Autopredict targets: "
            + ", ".join(sorted(AUTOPREDICT_TARGETS))
            + ". Or a feature-extractor name (wav2vec2, opensmile, audmodel, "
            "emotion2vec, ...)."
        ),
    )
    parser.add_argument(
        "--type",
        dest="ptype",
        default="feats",
        choices=["feats", "model"],
        help=(
            "feats (default): use --model as autopredict target or feature "
            "extractor. model: load best model from experiment defined by "
            "--config."
        ),
    )
    parser.add_argument(
        "config_positional",
        nargs="?",
        default=None,
        metavar="CONFIG",
        help="ini configuration file (positional alternative to --config).",
    )
    parser.add_argument("--config", help="ini configuration file.")
    return parser


def main():
    args = _build_parser().parse_args()
    args.config = args.config_positional or args.config

    try:
        # accept --file "a.mp3 b.wav" as a single space-separated argument
        if args.file and len(args.file) == 1 and " " in args.file[0].strip():
            args.file = args.file[0].split()

        module_name = "predict"
        config = _load_config(args)
        if args.language:
            _apply_language_override(config, args.language)
        context = ExperimentContext(config=config, module=module_name)
        set_context(context)
        util = Util(module_name, has_config=True, context=context)
        util.debug(f"nkululeko {VERSION}: {module_name}")
        if args.language:
            util.debug(
                f"language override: EXP.language=PREDICT.target_language={args.language}"
            )

        if args.ptype == "model" and not args.config:
            util.error("--type model requires --config CONFIG.ini")

        if args.ptype == "feats" and not args.model:
            feats_type = util.config_val("FEATS", "type", None)
            if feats_type is None:
                util.error("--type feats requires --model or FEATS.type in --config")
            args.model = _first_extractor(feats_type)

        if args.mic:
            _run_mic(args, util)
        elif args.file:
            _run_files(args.file, args, util)
        elif args.folder:
            _run_folder(args.folder, args, util)
        elif args.list_path:
            _run_list(args.list_path, args, util)
        elif args.config:
            # No explicit input — use the dataframe defined by the experiment
            # config. EXP.sample_selection (default "all") picks train / test /
            # all from the loaded dataset(s).
            _run_from_config(args, util)
        else:
            util.error(
                "no input given: provide one of --file, --folder, --list, --mic, "
                "or --config (loads the dataframe defined by the experiment's "
                "[DATA] section, selection via EXP.sample_selection)"
            )
    except NkululukoError as e:
        print(str(e))
        sys.exit(1)


# ---------------------------------------------------------------------------
# Backwards-compatible API (for nkululeko.flags)
# ---------------------------------------------------------------------------


def do_test(config_file, outfile):
    """Run the trained model on the test split and store predictions.

    Kept for compatibility with ``nkululeko.flags`` which used to import
    ``do_it`` from the (now removed) ``nkululeko.testing`` module.
    """
    if not os.path.isfile(config_file):
        print(f"ERROR: no such file: {config_file}")
        sys.exit(1)

    config = configparser.ConfigParser()
    config.read(config_file)

    from nkululeko.experiment import Experiment

    expr = Experiment(config)
    expr.set_module("test")
    util = Util("test", has_config=True, context=expr.context)
    util.debug(f"running {expr.name} from config {config_file}, nkululeko {VERSION}")

    expr.load(f"{util.get_save_name()}")
    expr.fill_train_and_tests()
    expr.extract_feats()
    result = expr.predict_test_and_save(outfile)
    util.debug("DONE")
    return result, 0


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _load_config(args):
    """Load --config or fall back to a minimal in-memory config."""
    if args.config:
        if not os.path.isfile(args.config):
            print(f"ERROR: no such config file: {args.config}", file=sys.stderr)
            sys.exit(1)
        config = configparser.ConfigParser()
        config.read(args.config)
        for section in ("EXP", "DATA", "FEATS", "MODEL"):
            if section not in config:
                config.add_section(section)
        if "root" not in config["EXP"]:
            config["EXP"]["root"] = "./"
        if "name" not in config["EXP"]:
            config["EXP"]["name"] = "predict"
        if "databases" not in config["DATA"]:
            config["DATA"]["databases"] = "['adhoc']"
        return config

    config = configparser.ConfigParser()
    tmp_root = tempfile.mkdtemp(prefix="nkulu_predict_")
    # Clean up the temp root when the process exits — survives normal
    # return, util.error() -> sys.exit(), KeyboardInterrupt, etc.
    atexit.register(_cleanup_path, tmp_root)
    config["EXP"] = {"root": tmp_root, "name": "predict"}
    config["DATA"] = {"databases": "['adhoc']", "target": "predicted"}
    config["FEATS"] = {"no_reuse": "True", "needs_feature_extraction": "True"}
    config["MODEL"] = {}
    return config


def _cleanup_path(path):
    """Best-effort recursive removal of `path`. Safe to call multiple times
    and safe if the path no longer exists. Suitable for atexit registration."""
    if not path:
        return
    try:
        shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def _first_extractor(value):
    """Pick the first extractor name from a FEATS.type config value."""
    if isinstance(value, list):
        return value[0] if value else None
    s = str(value).strip()
    if not s:
        return None
    try:
        lit = ast.literal_eval(s)
        if isinstance(lit, list):
            return str(lit[0]) if lit else None
        return str(lit)
    except (ValueError, SyntaxError):
        if "," in s:
            return s.split(",", 1)[0].strip()
        return s


def _apply_language_override(config, language):
    """Write a CLI `--language` override into the config.

    Sets both ``EXP.language`` (consumed by ``--model text`` as the Whisper
    source language) and ``PREDICT.target_language`` (consumed by
    ``--model translation`` as the Google Translate target language). The
    same value is written to both because the two autopredict targets are
    mutually exclusive in a single invocation.
    """
    for section in ("EXP", "PREDICT"):
        if section not in config:
            config.add_section(section)
    config["EXP"]["language"] = language
    config["PREDICT"]["target_language"] = language


def _build_segmented_df(files):
    """Build an empty audformat-segmented DataFrame over the given files.

    NaT ends are resolved to actual file durations: downstream feature
    extractors (via ``audinterface``) emit indices with explicit end times,
    and ``Featureset.filter()`` matches by index equality.
    """
    files = [os.path.abspath(f) for f in files]
    idx = audformat.segmented_index(
        files=files,
        starts=[pd.Timedelta(0)] * len(files),
        ends=[pd.NaT] * len(files),
    )
    return pd.DataFrame(index=_resolve_nat_ends(idx))


def _resolve_nat_ends(idx):
    """Replace NaT ends with actual durations (audinterface will do the same)."""
    return audformat.utils.to_segmented_index(idx, allow_nat=False)


# ---------------------------------------------------------------------------
# Input-mode dispatchers
# ---------------------------------------------------------------------------


def _run_files(files, args, util):
    """Predict for one or more files and write per-file <name>_result.txt."""
    valid_files = []
    for f in files:
        if not os.path.isfile(f):
            util.warn(f"file not found, skipping: {f}")
            continue
        valid_files.append(f)
    if not valid_files:
        util.error("no valid input files")

    seg_df = _build_segmented_df(valid_files)
    preds = _predict_df(seg_df, args, util)

    abs_files = [os.path.abspath(f) for f in valid_files]
    for orig, absp in zip(valid_files, abs_files):
        rows = preds[preds.index.get_level_values("file") == absp]
        out_path = f"{os.path.splitext(orig)[0]}_result.txt"
        with open(out_path, "w") as fh:
            if rows.empty:
                fh.write("ERROR: no prediction produced\n")
                print(f"{orig}\tERROR: no prediction produced")
            else:
                for col in rows.columns:
                    val = rows.iloc[0][col]
                    line = f"{col}: {val}"
                    fh.write(line + "\n")
                    print(f"{orig}\t{line}")
        util.debug(f"wrote {out_path}")


def _run_folder(folder, args, util):
    if not os.path.isdir(folder):
        util.error(f"not a folder: {folder}")
    files = find_files(folder, ext=AUDIO_EXTS)
    if not files:
        util.error(f"no audio files found in folder {folder!r}")
    util.debug(f"found {len(files)} audio files in {folder}")

    seg_df = _build_segmented_df(files)
    preds = _predict_df(
        seg_df,
        args,
        util,
        out_path=args.outfile,
        restart=getattr(args, "restart", False),
    )
    out_df = seg_df.join(preds, how="left")
    _atomic_to_csv(out_df, args.outfile)
    util.debug(f"wrote {args.outfile}")


def _run_list(csv_path, args, util):
    """Predict for the audio paths in a CSV, preserving columns and index."""
    if not os.path.isfile(csv_path):
        util.error(f"list file not found: {csv_path}")

    # Try audformat first (handles segmented or filewise indices).
    in_df = None
    is_audformat = False
    try:
        in_df = audformat.utils.read_csv(csv_path)
        is_audformat = True
    except Exception:
        in_df = pd.read_csv(csv_path)

    if is_audformat:
        # For single-column inputs audformat returns an Index/Series rather
        # than a DataFrame. Normalize to an empty-column DataFrame.
        if isinstance(in_df, pd.Index):
            in_df = pd.DataFrame(index=in_df)
        elif isinstance(in_df, pd.Series):
            in_df = in_df.to_frame()

        # in_df has audformat index (segmented or filewise). Ensure segmented.
        if audformat.is_segmented_index(in_df.index):
            seg_index = in_df.index
        else:
            files = list(in_df.index)
            seg_index = audformat.segmented_index(
                files=files,
                starts=[pd.Timedelta(0)] * len(files),
                ends=[pd.NaT] * len(files),
            )
        seg_index = _resolve_nat_ends(seg_index)
        seg_df = in_df.copy()
        seg_df.index = seg_index
    else:
        # plain CSV: first column is the audio path
        if in_df.empty or len(in_df.columns) == 0:
            util.error(f"empty CSV: {csv_path}")
        # Skip a leading Unnamed index column that pandas writes by default.          
        first_col = in_df.columns[0]                                                
        if first_col == "Unnamed: 0" or first_col.startswith("Unnamed:"):             
            in_df = in_df.set_index(first_col)                                        
            path_col = in_df.columns[0]                                               
        else:                                                                         
            path_col = first_col  
        files = in_df[path_col].astype(str).tolist()
        seg_index = audformat.segmented_index(
            files=[os.path.abspath(f) for f in files],
            starts=[pd.Timedelta(0)] * len(files),
            ends=[pd.NaT] * len(files),
        )
        seg_index = _resolve_nat_ends(seg_index)
        seg_df = in_df.drop(columns=[path_col]).copy()
        seg_df.index = seg_index

    out_path = args.outfile or DEFAULT_OUTFILE
    preds = _predict_df(
        seg_df,
        args,
        util,
        out_path=out_path,
        restart=getattr(args, "restart", False),
    )
    # Add prediction columns to seg_df, preserving original columns + index.
    out_df = seg_df.copy()
    for col in preds.columns:
        out_df[col] = preds[col]

    _atomic_to_csv(out_df, out_path)
    util.debug(f"wrote {out_path}")


def _run_mic(args, util):
    """Record from the microphone in a loop and print predictions to stdout."""
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError as e:
        util.error(f"microphone support requires sounddevice / soundfile: {e}")

    util.debug(
        f"microphone loop: {MIC_DURATION_S}s @ {MIC_SAMPLE_RATE}Hz. "
        "Press Enter to record, q+Enter to quit."
    )
    while True:
        ans = input("[Enter]=record, q=quit: ").strip().lower()
        if ans == "q":
            break
        print(f"Recording for {MIC_DURATION_S}s...", flush=True)
        recording = sd.rec(
            int(MIC_DURATION_S * MIC_SAMPLE_RATE),
            samplerate=MIC_SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        print("Recording finished.", flush=True)

        if not getattr(args, "no_playback", False):
            print("Playing back recording...", flush=True)
            try:
                sd.play(recording, MIC_SAMPLE_RATE)
                sd.wait()
            except Exception as e:
                util.warn(f"playback failed: {e}")

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        sf.write(tmp.name, recording, MIC_SAMPLE_RATE)
        try:
            seg_df = _build_segmented_df([tmp.name])
            preds = _predict_df(seg_df, args, util)
            if preds.empty:
                print("(no prediction produced)")
            else:
                row = preds.iloc[0]
                for col, val in row.items():
                    print(f"  {col}: {val}")
        finally:
            try:
                os.remove(tmp.name)
            except OSError:
                pass


def _run_from_config(args, util):
    """Predict over the dataframe defined by the experiment's [DATA] section.

    Triggered when none of --file/--folder/--list/--mic is provided but
    --config is. ``EXP.sample_selection`` (default ``"all"``) selects
    train / test / all from the loaded dataset(s).
    """
    from nkululeko.experiment import Experiment

    expr = Experiment(util.context.config)
    expr.set_module("predict")
    util.debug(f"loading dataframe from config {args.config!r}")
    expr.load_datasets()
    expr.fill_train_and_tests()

    sample_selection = util.config_val("EXP", "sample_selection", "all")
    if sample_selection == "all":
        seg_df = pd.concat([expr.df_train, expr.df_test])
    elif sample_selection == "train":
        seg_df = expr.df_train
    elif sample_selection == "test":
        seg_df = expr.df_test
    else:
        util.error(
            f"unknown EXP.sample_selection {sample_selection!r}; "
            "expected one of: all, train, test"
        )
    util.debug(
        f"running over EXP.sample_selection={sample_selection}: {len(seg_df)} rows"
    )

    if len(seg_df) == 0:
        util.error("selected dataframe is empty; nothing to predict")

    out_path = args.outfile or DEFAULT_OUTFILE
    preds = _predict_df(
        seg_df,
        args,
        util,
        out_path=out_path,
        restart=getattr(args, "restart", False),
    )

    out_df = seg_df.copy()
    for col in preds.columns:
        out_df[col] = preds[col]

    _atomic_to_csv(out_df, out_path)
    util.debug(f"wrote {out_path}")


# ---------------------------------------------------------------------------
# Prediction backends
# ---------------------------------------------------------------------------


def _predict_df(seg_df, args, util, out_path=None, restart=False):
    """Dispatch prediction over a segmented-index df. Returns prediction columns.

    out_path/restart enable incremental writes + resume (see
    _load_resumable_rows/_append_row_to_csv); only the --type model and
    --type feats backends support them -- autopredict targets delegate the
    whole batch to third-party predictor classes with no per-row loop to
    checkpoint against.
    """
    if args.ptype == "model":
        return _predict_with_model(
            seg_df, args, util, out_path=out_path, restart=restart
        )

    model_name = args.model or ""
    if model_name.lower() in AUTOPREDICT_TARGETS:
        return _predict_with_autopredict(seg_df, model_name.lower(), util)

    return _predict_with_features(
        seg_df, model_name, util, out_path=out_path, restart=restart
    )


def _predict_with_autopredict(seg_df, target, util):
    """Use an nkululeko.autopredict.* predictor for one of the known targets."""
    util.debug(f"autopredict target: {target}")
    # ensure DATA.databases is parseable by the predictors
    if "databases" not in util.context.config["DATA"]:
        util.context.config["DATA"]["databases"] = "['adhoc']"

    df_in = seg_df.copy()
    pred_df = _dispatch_autopredict(target, df_in)
    # return only the newly added prediction column(s) (those not in seg_df)
    new_cols = [c for c in pred_df.columns if c not in seg_df.columns]
    if not new_cols:
        return pd.DataFrame(index=seg_df.index)
    return pred_df[new_cols]


def _dispatch_autopredict(target, df):
    """Construct and run the matching autopredict.* predictor."""
    if target == "speaker":
        from nkululeko.autopredict.ap_sid import SIDPredictor as P
    elif target == "gender":
        from nkululeko.autopredict.ap_gender import GenderPredictor as P
    elif target == "age":
        from nkululeko.autopredict.ap_age import AgePredictor as P
    elif target == "snr":
        from nkululeko.autopredict.ap_snr import SNRPredictor as P
    elif target == "mos":
        from nkululeko.autopredict.ap_mos import MOSPredictor as P
    elif target == "pesq":
        from nkululeko.autopredict.ap_pesq import PESQPredictor as P
    elif target == "sdr":
        from nkululeko.autopredict.ap_sdr import SDRPredictor as P
    elif target == "stoi":
        from nkululeko.autopredict.ap_stoi import STOIPredictor as P
    elif target == "text":
        from nkululeko.autopredict.ap_text import TextPredictor as P

        return P(df, Util("predict")).predict("all")
    elif target == "textclassification":
        from nkululeko.autopredict.ap_textclassifier import (
            TextClassificationPredictor as P,
        )

        return P(df, Util("predict")).predict("all")
    elif target == "translation":
        from nkululeko.autopredict.ap_translate import TextTranslator as P

        return P(df, Util("predict")).predict("all")
    elif target == "arousal":
        from nkululeko.autopredict.ap_arousal import ArousalPredictor as P
    elif target == "valence":
        from nkululeko.autopredict.ap_valence import ValencePredictor as P
    elif target == "dominance":
        from nkululeko.autopredict.ap_dominance import DominancePredictor as P
    elif target == "emotion":
        from nkululeko.autopredict.ap_emotion import EmotionPredictor as P
    elif target == "audmodel_pred":
        # Not "audmodel" (review on #468): that name is already a
        # recognized generic feature-extractor name below (model_lower
        # branch further down in this file, and documented in
        # predict.md), extracting raw audmodel features (feat_0, feat_1,
        # ...). AUTOPREDICT_TARGETS is checked before the feature-extractor
        # fallback, so reusing "audmodel" here would have silently broken
        # that pre-existing, documented `--model audmodel` usage.
        from nkululeko.autopredict.ap_audmodel import AudmodelPredictor as P
    else:
        raise ValueError(f"unknown autopredict target: {target}")
    return P(df).predict("all")

def _unpack_index(idx):                      
    """Return (file, offset_s, duration_s_or_None) from a segmented index     
entry."""                                                                     
    if isinstance(idx, tuple):
        file, start, end = idx
        offset = (
            start.total_seconds()
            if hasattr(start, "total_seconds")
            else float(start)
        )
        duration = None
        if end is not pd.NaT and end is not None and not pd.isna(end):
            duration = (
                (end - start).total_seconds()
                if hasattr(end - start, "total_seconds")
                else None
            )
            if duration is not None and duration <= 0:
                duration = None
    else:
        file = idx
        offset = 0
        duration = None
    return file, offset, duration


def _load_resumable_rows(out_path, seg_df, restart, util):
    """Check for already-completed rows in a previous, interrupted run.

    Returns (done_df, remaining_seg_df):
      - done_df: the subset of an existing out_path CSV whose index overlaps
        seg_df, or None if there's nothing to resume (out_path missing/
        unreadable, no overlap, or restart=True).
      - remaining_seg_df: seg_df with any already-done rows dropped.
    """
    if restart:
        if out_path and os.path.isfile(out_path):
            try:
                os.remove(out_path)
            except OSError as e:
                util.warn(
                    f"--restart: could not remove stale {out_path}: {e}; "
                    "freshly computed rows may get appended after old ones"
                )
        return None, seg_df
    if not out_path or not os.path.isfile(out_path):
        return None, seg_df
    try:
        existing = audformat.utils.read_csv(out_path)
    except Exception:
        return None, seg_df
    if isinstance(existing, pd.Index):
        # No data columns at all -- nothing usable to resume from.
        return None, seg_df
    if isinstance(existing, pd.Series):
        # audformat.utils.read_csv returns a bare Series for single-column
        # data (e.g. a lone "predicted" column) rather than a DataFrame.
        existing = existing.to_frame()

    # Files that failed before have a row without a prediction, try them again
    pred_cols = [c for c in existing.columns if c not in seg_df.columns]
    existing = existing[existing[pred_cols].notna().any(axis=1)]

    done_idx = existing.index.intersection(seg_df.index)
    if len(done_idx) == 0:
        return None, seg_df

    util.debug(
        f"resuming: {len(done_idx)} of {len(seg_df)} rows already in "
        f"{out_path}, skipping them"
    )
    remaining = seg_df.drop(index=done_idx)
    return existing.loc[done_idx], remaining


def _warn_if_model_is_newer(util, out_path):
    """Warn if out_path may have predictions of an older model."""
    exp_path = util.get_save_name()
    if (
        os.path.isfile(exp_path)
        and os.path.isfile(out_path)
        and os.path.getmtime(exp_path) > os.path.getmtime(out_path)
    ):
        util.warn(
            f"The experiment was saved after {out_path} was written, so the"
            " rows in this file may be from an older model. Use --restart to"
            " predict all files again."
        )


def _append_row_to_csv(out_path, idx, row, seg_df, header_needed):
    """Append one prediction row to out_path right after it's computed.

    Combines seg_df.loc[idx]'s original columns with the new `row` values,
    preserving seg_df's own index shape (segmented or filewise). Returns
    False so callers can flip header_needed off after the first write.
    """
    one_row_df = seg_df.loc[[idx]].copy()
    for col, val in row.items():
        one_row_df[col] = val
    one_row_df.to_csv(out_path, mode="a", header=header_needed)
    return False


def _atomic_to_csv(df, path):
    """Write df to path atomically: build the full file at a temp path
    first, then os.replace() it into place. A crash mid-write (out of disk,
    killed process) can then never leave a truncated/corrupt file at path --
    either the old file is untouched, or the new one is fully there."""
    tmp_path = f"{path}.tmp"
    try:
        df.to_csv(tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _predict_with_features(
    seg_df, model_name, util, out_path=None, restart=False
):
    """Extract features for each segment and return them as a DataFrame."""
    if not model_name:
        util.error("--type feats requires --model FEATURE_EXTRACTOR")
    util.debug(f"feature extraction: {model_name}")
    extractor = _get_feature_extractor(model_name, util)

    done_df, remaining_seg_df = (
        _load_resumable_rows(out_path, seg_df, restart, util)
        if out_path
        else (None, seg_df)
    )

    rows = []
    index_keep = []
    feat_cols = None
    if done_df is not None:
        feat_cols = [c for c in done_df.columns if c not in seg_df.columns]
        for idx in done_df.index:
            rows.append(done_df.loc[idx, feat_cols].to_numpy())
            index_keep.append(idx)

    header_needed = not out_path or not os.path.isfile(out_path)

    for i, idx in enumerate(
        tqdm(
            remaining_seg_df.index.to_list(),
            desc="extracting features",
            unit="file",
        )
    ):
        file, offset, duration = _unpack_index(idx)
        if not os.path.isfile(file):
            util.warn(f"file not found, skipping: {file}")
            continue

        try:
            signal, sr = audiofile.read(
                file, offset=offset, duration=duration, always_2d=True
            )
            feats = extractor.extract_sample(signal, sr)
            feats = _flatten_features(feats)
        except Exception as e:
            util.warn(f"failed extracting features for {file}: {e}")
            continue

        if feat_cols is None:
            feat_cols = [f"feat_{j}" for j in range(len(feats))]
        rows.append(feats)
        index_keep.append(idx)

        if out_path:
            header_needed = _append_row_to_csv(
                out_path, idx, dict(zip(feat_cols, feats)), seg_df, header_needed
            )

    if not rows:
        util.error(
            f"feature extraction failed for all {len(seg_df)} rows; "
            "see warnings above for the underlying error(s)"
        )

    feats_arr = np.array(rows)
    cols = (
        feat_cols
        if feat_cols is not None
        else [f"feat_{j}" for j in range(feats_arr.shape[1])]
    )
    out = pd.DataFrame(
        feats_arr,
        index=pd.MultiIndex.from_tuples(index_keep, names=seg_df.index.names),
        columns=cols,
    )
    # reindex to match seg_df.index (missing rows -> NaN)
    return out.reindex(seg_df.index)


def _flatten_features(features):
    if isinstance(features, (int, float)):
        return np.array([features])
    if isinstance(features, tuple):
        return np.array(features)
    if isinstance(features, np.ndarray):
        return features.flatten()
    if isinstance(features, pd.Series):
        return features.values
    if isinstance(features, pd.DataFrame):
        return features.values.flatten()
    return np.array(features).flatten()


def _decode_sample_result(result, is_classification, lab_enc):
    """Convert what a model's predict_sample() returns for one target to
    output columns: a probability per class (classification only) and
    "predicted"."""
    if not is_classification:
        # Flatten to a plain scalar: TunedModel.predict_sample() returns
        # a 1-element array (e.g. array([0.42])) rather than the bare
        # scalar other model types' predict_sample() returns.
        return {"predicted": float(np.asarray(result).reshape(-1)[0])}

    row = {}
    # Some classifiers' predict_sample() (see model.py) carry the
    # actual predicted label under this sentinel key, since for
    # calibrated classifiers like SVC(probability=True) it can
    # genuinely disagree with argmax(predict_proba) (GH #440);
    # must be popped out before the probability columns below are
    # built from the rest of the dict.
    predicted_label = result.pop(PREDICTED_LABEL_KEY, None)
    if lab_enc is not None:
        for k, v in result.items():
            try:
                label = lab_enc.inverse_transform(np.array(int(k)).reshape(1))[0]
            except Exception:
                label = str(k)
            row[label] = f"{v:.3f}"
        if predicted_label is not None:
            try:
                row["predicted"] = lab_enc.inverse_transform(
                    np.array(int(predicted_label)).reshape(1)
                )[0]
            except Exception:
                row["predicted"] = str(predicted_label)
        elif row:
            row["predicted"] = max(row, key=lambda c: float(row[c]))
    else:
        for k, v in result.items():
            row[str(k)] = v
        if predicted_label is not None:
            row["predicted"] = str(predicted_label)
    return row


def _get_fitted_scaler(expr):
    """The scaler that was fitted on the training data, or None if there is
    none that fits new samples (per speaker, or binned)."""
    scaler_feats = getattr(expr, "scaler_feats", None)
    if getattr(scaler_feats, "scaler_type", None) in (None, "speaker", "bins"):
        return None
    return scaler_feats.scaler


def _select_trained_features(features, columns, trained_columns):
    """Keep the features the model was trained on, in the same order.

    They are fewer than the extracted ones if FEATS.features selects some.

    Args:
        features (numpy.ndarray): The extracted features of one sample.
        columns (list): The names of these features, None if they have none.
        trained_columns (list): The names of the features used in training.

    Raises:
        ValueError: If features used in training were not extracted.
    """
    if not columns or not trained_columns or columns == trained_columns:
        return features
    missing = [name for name in trained_columns if name not in columns]
    if missing:
        raise ValueError(
            f"{len(missing)} of the {len(trained_columns)} features used in "
            f"training were not extracted, e.g. {missing[0]}"
        )
    positions = [columns.index(name) for name in trained_columns]
    return np.asarray(features)[..., positions]


def _scale_sample(features, scaler):
    """Scale the features of one sample, keeping their shape and dtype."""
    features = np.asarray(features)
    scaled = scaler.transform(features.reshape(1, -1))
    return scaled.astype(features.dtype).reshape(features.shape)


def _predict_with_model(seg_df, args, util, out_path=None, restart=False):
    """Load the experiment from --config and run its best model on each file."""
    from nkululeko.experiment import Experiment

    config = util.context.config
    expr = Experiment(config)
    expr.set_module("predict")
    expr.load(f"{util.get_save_name()}")

    model = expr.runmgr.get_best_model()
    lab_enc = getattr(expr, "label_encoder", None)
    # with several targets, each has its own encoder and output columns
    targets = get_multi_targets(expr.context)
    lab_encs = getattr(expr, "label_encoders", None) or {}

    # Finetuned (transformer) models do their own feature extraction inside
    # predict_sample() and consume the raw audio signal directly - their
    # configs conventionally set FEATS.type = [] (no separate feature
    # extractor), which would otherwise resolve to no extractor at all and
    # crash below before predict_sample() is ever reached.
    model_type = util.config_val("MODEL", "type", None)
    is_finetuned = model_type == "finetune"

    feature_extractor = None
    if not is_finetuned:
        # Build a fresh feature extractor from FEATS.type. The pickled
        # extractor inside the experiment is unreliable: experiment.save()
        # strips the inner model/model_interface attributes (to make the
        # object picklable) but leaves `model_loaded=True` behind, so
        # `extract_sample()` would skip the reload and then AttributeError.
        feats_type = util.config_val("FEATS", "type", None)
        if feats_type is None:
            util.error("--type model requires FEATS.type in --config")
        extractor_name = _first_extractor(feats_type)
        feature_extractor = _get_feature_extractor(extractor_name, util)

    feats_train = getattr(expr, "feats_train", None)
    trained_columns = [] if feats_train is None else list(feats_train.columns)

    is_classification = util.exp_is_classification()
    scale_feats = util.config_val("FEATS", "scale", False)
    scaler = _get_fitted_scaler(expr) if scale_feats else None
    if scale_feats and scaler is None and not is_finetuned:
        util.warn(
            f"FEATS.scale = {scale_feats}: the experiment has no fitted scaler "
            "that can be applied to new samples, so each sample is scaled by "
            "its own mean and standard deviation. The predictions may be "
            "unreliable."
        )

    done_df, remaining_seg_df = (
        _load_resumable_rows(out_path, seg_df, restart, util)
        if out_path
        else (None, seg_df)
    )
    if done_df is not None:
        _warn_if_model_is_newer(util, out_path)

    pred_rows = []
    index_keep = []
    failures = []
    if done_df is not None:
        new_cols = [c for c in done_df.columns if c not in seg_df.columns]
        for idx, row in zip(done_df.index, done_df[new_cols].to_dict("records")):
            pred_rows.append(row)
            index_keep.append(idx)

    header_needed = not out_path or not os.path.isfile(out_path)

    for idx in tqdm(
        remaining_seg_df.index.to_list(), desc="predicting", unit="file"
    ):
        file, offset, duration = _unpack_index(idx)
        if not os.path.isfile(file):
            util.warn(f"file not found, skipping: {file}")
            continue

        try:
            signal, sr = audiofile.read(
                file, offset=offset, duration=duration, always_2d=True
            )
            if is_finetuned:
                result_dict = model.predict_sample(signal)
            else:
                features = feature_extractor.extract_sample(signal, sr)
                columns = getattr(feature_extractor, "sample_columns", None)
                features = _select_trained_features(features, columns, trained_columns)
                if scaler is not None:
                    features = _scale_sample(features, scaler)
                elif scale_feats:
                    features = (features - features.mean()) / features.std()
                features = np.nan_to_num(features)
                result_dict = model.predict_sample(features)
        except Exception as e:
            util.warn(f"prediction failed for {file}: {e}")
            if not failures:
                failures.append(str(e))
            continue

        if targets:
            row = {}
            for target in targets:
                columns = _decode_sample_result(
                    result_dict[target], is_classification, lab_encs.get(target)
                )
                row.update({f"{target}_{col}": v for col, v in columns.items()})
        else:
            row = _decode_sample_result(result_dict, is_classification, lab_enc)

        pred_rows.append(row)
        index_keep.append(idx)

        if out_path:
            header_needed = _append_row_to_csv(
                out_path, idx, row, seg_df, header_needed
            )

    if not pred_rows:
        sample = failures[0] if failures else "no files found"
        util.error(
            f"prediction failed for all {len(seg_df)} rows; e.g. {sample}"
        )

    out = pd.DataFrame(
        pred_rows,
        index=pd.MultiIndex.from_tuples(index_keep, names=seg_df.index.names),
    )
    return out.reindex(seg_df.index)


# ---------------------------------------------------------------------------
# Feature extractor factory (formerly in feature_demo.py)
# ---------------------------------------------------------------------------


def _get_feature_extractor(model_name, util):
    model_lower = model_name.lower()

    # NB: order matters. Match the more specific aud* extractors first so
    # they're not swallowed by the generic "wav2vec2 in name" substring check
    # below (e.g. "audwav2vec2" contains "wav2vec2").
    if "audwav2vec2" in model_lower:
        from nkululeko.feat_extract.feats_audwav2vec2 import Audwav2vec2Set

        ext = Audwav2vec2Set(model_name, None, model_name)
        ext._load_model()
        return ext
    if "auddim" in model_lower:
        from nkululeko.feat_extract.feats_auddim import AuddimSet

        ext = AuddimSet(model_name, None, model_name)
        ext._load_model()
        return ext

    if "wav2vec2" in model_lower or "wav2vec" in model_lower:
        from nkululeko.feat_extract.feats_wav2vec2 import Wav2vec2

        ext = Wav2vec2(model_name, None, model_name)
        ext.init_model()
        return ext
    if "hubert" in model_lower:
        from nkululeko.feat_extract.feats_hubert import Hubert

        ext = Hubert(model_name, None, model_name)
        ext.init_model()
        return ext
    if "wavlm" in model_lower:
        from nkululeko.feat_extract.feats_wavlm import Wavlm

        ext = Wavlm(model_name, None, model_name)
        ext.init_model()
        return ext
    if "whisper" in model_lower:
        from nkululeko.feat_extract.feats_whisper import Whisper

        ext = Whisper(model_name, None, model_name)
        ext.init_model()
        return ext
    if "ast" in model_lower:
        from nkululeko.feat_extract.feats_ast import Ast

        ext = Ast(model_name, None, model_name)
        ext.init_model()
        return ext
    if "emotion2vec" in model_lower:
        from nkululeko.feat_extract.feats_emotion2vec import Emotion2vec

        ext = Emotion2vec(model_name, None, model_name)
        ext.init_model()
        return ext
    if (
        model_lower == "os"  # the name in FEATS.type
        or "opensmile" in model_lower
        or "gemaps" in model_lower
        or "compare" in model_lower
    ):
        from nkululeko.feat_extract.feats_opensmile import Opensmileset

        return Opensmileset(model_name, None, model_name)
    if "clap" in model_lower:
        from nkululeko.feat_extract.feats_clap import ClapSet

        ext = ClapSet(model_name, None, model_name)
        ext._load_model()
        return ext
    if "spkrec" in model_lower or "xvect" in model_lower or "ecapa" in model_lower:
        from nkululeko.feat_extract.feats_spkrec import Spkrec

        ext = Spkrec(model_name, None, model_name)
        ext.init_model()
        return ext
    if "trill" in model_lower:
        from nkululeko.feat_extract.feats_trill import TRILLset

        ext = TRILLset(model_name, None, model_name)
        ext._load_model()
        return ext
    if "praat" in model_lower:
        from nkululeko.feat_extract.feats_praat import PraatSet

        return PraatSet(model_name, None, model_name)
    if "voicesauce" in model_lower:
        from nkululeko.feat_extract.feats_voicesauce import VoicesauceSet

        return VoicesauceSet(model_name, None, model_name)
    if "audmodel" in model_lower:
        from nkululeko.feat_extract.feats_audmodel import AudmodelSet

        ext = AudmodelSet(model_name, None, model_name)
        ext._load_model()
        return ext
    if "agender" in model_lower:
        from nkululeko.feat_extract.feats_agender_agender import (
            Agender_agenderSet,
        )

        ext = Agender_agenderSet(model_name, None, model_name)
        ext._load_model()
        return ext
    if "squim" in model_lower or "pesq" in model_lower or "sdr" in model_lower:
        from nkululeko.feat_extract.feats_squim import SquimSet

        ext = SquimSet(model_name, None, model_name)
        ext.init_model()
        return ext
    if "mos" in model_lower:
        from nkululeko.feat_extract.feats_mos import MosSet

        ext = MosSet(model_name, None, model_name)
        ext.init_model()
        return ext
    if "snr" in model_lower:
        from nkululeko.feat_extract.feats_snr import SnrSet

        return SnrSet(model_name, None, model_name)
    if "sptk" in model_lower:
        from nkululeko.feat_extract.feats_sptk import SptkSet

        return SptkSet(model_name, None, model_name)
    if "lfcc" in model_lower:
        from nkululeko.feat_extract.feats_lfcc import LfccSet

        return LfccSet(model_name, None, model_name)
    if "cqcc" in model_lower:
        from nkululeko.feat_extract.feats_cqcc import CqccSet

        return CqccSet(model_name, None, model_name)

    util.error(f"unknown feature extractor: {model_name}")


if __name__ == "__main__":
    main()
