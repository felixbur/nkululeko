"""Resample audio files or INI files (train, test, all) to change the sampling rate.

This script provides a command-line interface to resample audio files or INI files
containing train, test, and all data. It supports resampling a single file, a
directory of files, or all files specified in an INI configuration file.

The script uses the `Resampler` class from the `nkululeko.augmenting.resampler`
module to perform the resampling operation. It can optionally replace the original
audio files with the resampled versions.

The script supports the following command-line arguments:
- `--config`: The base configuration file (INI format) to use for resampling.
- `--file`: The input audio file to resample.
- `--folder`: The input directory containing audio files and subdirectories to resample.
- `--replace`: Whether to replace the original audio files with the resampled versions.

The script also supports loading configuration from an INI file, which can be used
to specify the sample selection (all, train, or test) and whether to replace the
original files.
"""

# resample.py
# change the sampling rate for audio file or INI file (train, test, all)

import argparse
import configparser
import os
import sys

import pandas as pd

import audformat

from nkululeko.augmenting.resampler import Resampler
from nkululeko.constants import VERSION
from nkululeko.experiment import Experiment
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.files import find_files
from nkululeko.utils.util import Util


def _select_samples(expr, util, sample_selection):
    """Return the samples of the experiment that should be resampled."""
    if sample_selection == "all" and expr.target in (None, "none"):
        # without a target there are no labels to prepare, and no need to split
        return pd.concat([d.df for d in expr.datasets.values()])

    # Split into train and test (and dev, if EXP.traindevtest is set)
    expr.fill_train_and_tests()
    has_dev = expr.df_dev is not None and not expr.df_dev.empty
    dev_shape_msg = f", dev shape: {expr.df_dev.shape}" if has_dev else ""
    util.debug(
        f"train shape : {expr.df_train.shape}, test shape:"
        f" {expr.df_test.shape}{dev_shape_msg}"
    )

    if sample_selection == "all":
        dfs = [expr.df_train, expr.df_test]
        if has_dev:
            dfs.append(expr.df_dev)
        return pd.concat(dfs)
    elif sample_selection == "train":
        return expr.df_train
    elif sample_selection == "test":
        return expr.df_test
    elif sample_selection == "dev":
        if not has_dev:
            util.error(
                "no dev split available (requires EXP.traindevtest = True"
                " and a database with split_strategy = dev)"
            )
        return expr.df_dev
    else:
        util.error(
            f"unknown selection specifier {sample_selection}, should be [all |"
            " train | test | dev]"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Call the nkululeko RESAMPLE framework."
    )
    parser.add_argument("--config", default="exp.ini", help="The base configuration")
    parser.add_argument("--file", default=None, help="The input audio file to resample")
    parser.add_argument(
        "--folder",
        default=None,
        help="The input directory containing audio files and subdirectories to resample",
    )
    parser.add_argument(
        "--replace", action="store_true", help="Replace the original audio file"
    )

    args = parser.parse_args()

    try:
        if args.file is not None:
            # Load the audio file into a DataFrame
            files = pd.Series([args.file])
            df_sample = pd.DataFrame(index=files)
            df_sample.index = audformat.utils.to_segmented_index(
                df_sample.index, allow_nat=False
            )

            # Resample the audio file
            util = Util("resampler", has_config=False)
            util.debug(f"Resampling audio file: {args.file}")
            rs = Resampler(df_sample, not_testing=True, replace=args.replace)
            rs.resample()
        elif args.folder is not None:
            # Load all audio files in the directory and its subdirectories into a DataFrame
            files = find_files(args.folder, relative=True, ext=["wav"])
            files = pd.Series(files)
            df_sample = pd.DataFrame(index=files)
            df_sample.index = audformat.utils.to_segmented_index(
                df_sample.index, allow_nat=False
            )

            # Resample the audio files
            util = Util("resampler", has_config=False)
            util.debug(f"Resampling audio files in directory: {args.folder}")
            rs = Resampler(df_sample, not_testing=True, replace=args.replace)
            rs.resample()
        else:
            # Existing code for handling INI file
            config_file = args.config

            # Test if the configuration file exists
            if not os.path.isfile(config_file):
                print(f"ERROR: no such file: {config_file}")
                sys.exit(1)

            # Load one configuration per experiment
            config = configparser.ConfigParser()
            config.read(config_file)
            if not config.has_section("EXP"):
                config["EXP"] = {"root": "./", "name": "resample"}
            # Create a new experiment
            expr = Experiment(config)
            module = "resample"
            expr.set_module(module)
            util = Util(module)
            util.debug(
                f"running {expr.name} from config {config_file}, nkululeko version"
                f" {VERSION}"
            )

            if util.config_val("EXP", "no_warnings", False):
                import warnings

                warnings.filterwarnings("ignore")

            # Load the data
            expr.load_datasets()

            sample_selection = util.config_val("EXP", "sample_selection", "all")
            df = _select_samples(expr, util, sample_selection)
            util.debug(f"resampling {sample_selection}: {df.shape[0]} samples")
            replace = util.config_val("RESAMPLE", "replace", "False")
            rs = Resampler(df, replace=replace, not_testing=False)
            rs.resample()
    except NkululukoError as e:
        print(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
