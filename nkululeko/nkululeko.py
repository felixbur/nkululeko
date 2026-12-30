#!/usr/bin/env python3

# nkululeko.py: Entry script to do a Nkululeko experiment

import argparse
import ast
import configparser
import os
import sys
from pathlib import Path

import numpy as np

import nkululeko.experiment as exp
from nkululeko.constants import VERSION
from nkululeko.data.datasplitter import encode_labels
from nkululeko.utils.errors import NkululukoError
from nkululeko.utils.util import Util


def doit(config_file):
    # test if the configuration file exists
    if not Path(config_file).is_file():
        print(f"ERROR: no such file: {config_file}")
        exit()

    # load one configuration per experiment
    config = configparser.ConfigParser()
    config.read(config_file)

    # create a new experiment
    expr = exp.Experiment(config)
    module = "nkululeko"
    expr.set_module(module)
    util = Util(module, context=expr.context)
    util.debug(
        f"running {expr.name} from config {config_file}, nkululeko version {VERSION}"
    )

    if util.config_val("EXP", "no_warnings", False):
        import warnings

        warnings.filterwarnings("ignore")

    # When DATA.tests is provided and a saved experiment already exists, skip
    # training and evaluate the stored best model on the new test set instead.
    has_tests = util.config_val("DATA", "tests", False)
    save_name = has_tests and util.get_save_name()
    if save_name and os.path.isfile(save_name):
        util.debug(
            f"DATA.tests is set and saved experiment found at {save_name}"
            " — loading best model, skipping training"
        )
        expr.load(save_name)
        # Restore the label encoder for reports generated from the saved model.
        expr.context.label_encoder = expr.label_encoder

        # Load test data with original string labels (no encoding).
        expr.fill_tests(encode=False)
        expr.extract_test_feats()

        best_model = expr.runmgr.get_best_model()

        # Integer-encode the target column only if the test set has labels.
        has_labels = expr.target in expr.df_test.columns
        if has_labels:
            encode_labels(expr.df_test, expr.target, expr.label_encoder, "Test", util)
        else:
            # Unlabeled test set: add a dummy column so model.predict() can run.
            expr.df_test[expr.target] = 0
        best_model.reset_test(expr.df_test, expr.feats_test)
        report = best_model.predict()
        report.set_id(best_model.run, best_model.epoch)

        # Print classification report and save confusion matrix plot.
        test_dbs_str = "-".join(ast.literal_eval(has_tests))
        plot_name = (
            util.get_exp_name()
            + f"_{test_dbs_str}_{best_model.run}_{best_model.epoch:03d}_cnf"
        )
        if has_labels:
            report.print_results(best_model.epoch, file_name=plot_name)
            report.plot_confmatrix(plot_name, best_model.epoch)

        # Save result CSV: all original test columns plus decoded predictions.
        res_dir = util.get_path("res_dir")
        csv_path = os.path.join(
            res_dir,
            plot_name.replace("_cnf", "_predictions") + ".csv",
        )
        result_df = expr.df_test.copy()
        if has_labels:
            result_df[expr.target] = expr.label_encoder.inverse_transform(
                result_df[expr.target].astype(int)
            )
        else:
            result_df = result_df.drop(columns=[expr.target])
        result_df["predicted"] = expr.label_encoder.inverse_transform(
            report.preds.astype(int)
        )
        result_df.to_csv(csv_path)
        util.debug(f"predictions CSV saved to: {csv_path}")

        result = report.result.test if has_labels else 0.0
        print("DONE")
        return result, best_model.epoch

    # load the data
    expr.load_datasets()

    # split into train and test
    expr.fill_train_and_tests()

    # extract features
    expr.extract_feats()

    # initialize a run manager
    expr.init_runmanager()

    # run the experiment
    reports, last_epochs = expr.run()
    result = expr.get_best_report(reports).result.test

    # evaluate per test dataset when multiple test sets are present
    expr.evaluate_per_test_set()

    expr.store_report()

    # check if we want to export the model
    o_path = util.config_val("EXP", "export_onnx", "False").strip("\"' ")
    if o_path.lower() not in ["false", "0", "no", "none", ""]:
        if o_path.lower() in ["true", "1", "yes"]:
            o_path = os.path.join(
                util.get_path("model_dir"), f"{util.get_exp_name(only_train=True)}.onnx"
            )
        util.debug(f"exporting ONNX model to {o_path}")
        expr.runmgr.get_best_model().export_onnx(o_path)

    print("DONE")
    return result, int(np.asarray(last_epochs).min())


def main():
    parser = argparse.ArgumentParser(description="Call the nkululeko framework.")
    parser.add_argument("--version", action="version", version=f"Nkululeko {VERSION}")
    parser.add_argument(
        "config_positional",
        nargs="?",
        default=None,
        metavar="CONFIG",
        help="ini configuration file (positional alternative to --config).",
    )
    parser.add_argument("--config", default="exp.ini", help="The base configuration")
    args = parser.parse_args()
    config_file = args.config_positional or args.config
    try:
        doit(config_file)
    except NkululukoError:
        # Util.error() already logged the message before raising; just exit.
        sys.exit(1)


if __name__ == "__main__":
    main()  # use this if you want to state the config file path on command line
