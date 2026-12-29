"""Command-line entry point: train, save and evaluate one run.

    python main.py --algorithm SVM-GHMM --is_test_set True
    python main.py --algorithm LSTM_HO --is_test_set True
    python main.py --algorithm SVM-GHMM                      # 100 x 5-fold cross-validation
    python main.py --algorithm LSTM_HO --evaluate_only results/<run folder> --is_test_set True
"""

import argparse
import logging
import os

import torch

from divide_and_conquer.config import ALGORITHMS, EVAL_METHODS, LSTM_HO, build_settings
from divide_and_conquer.regions import REGION_CONTINUOUS_STRATEGIES
from divide_and_conquer.results_io import (RESULT_FILES, make_iteration_folder, make_results_folder,
                                           save_extra_results, save_results, save_settings)

logger = logging.getLogger(__name__)


def limit_threads():
    """Run every numerical library single-threaded, as the paper's runs did.

    The thread count can change floating-point summation order, so this is part of reproducing the
    results exactly (and stops one Ray trial from taking every CPU).
    """
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def str_to_bool(value):
    """argparse type for 'True'/'False' flags (plain ``type=bool`` would read 'False' as True)."""
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    if value.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f'Expected True or False, got {value!r}')


def build_parser():
    parser = argparse.ArgumentParser(description='Classify DBS recording sites into NCA, thalamus and STN.')
    parser.add_argument('--algorithm', required=True, choices=ALGORITHMS)
    parser.add_argument('--is_test_set', type=str_to_bool, default=False,
                        help='True: train on the 2021 set and classify the test set. False: cross-validation.')
    parser.add_argument('--is_cluster', type=str_to_bool, default=False,
                        help='Use the cluster layout: data and results under the home folder.')
    parser.add_argument('--data_root', default=None,
                        help='Folder holding Matlab_features/ and SurgeryDatabase_excel_files/ '
                             '(default: the folder containing this repository, or ~ with --is_cluster).')
    parser.add_argument('--results_dir', default=None,
                        help='Where to create the results folder (default: results/ in this repository).')
    parser.add_argument('--num_folds', type=int, default=5,
                        help='Cross-validation folds; also the inner folds of the LSTM hyperparameter search.')
    parser.add_argument('--num_iters', type=int, default=100, help='Cross-validation repeats.')
    parser.add_argument('--iteration', type=int, default=-1,
                        help='Run only this cross-validation repeat (for parallel cluster jobs); -1 runs all.')
    parser.add_argument('--distinct_nca_classes', type=str_to_bool, default=False,
                        help='LSTM: separate classes for NCA above the thalamus, between thalamus and STN, and below the STN.')
    parser.add_argument('--evaluate_only', metavar='RESULTS_FOLDER', default=None,
                        help='Skip training and evaluate an existing results folder.')

    lstm = parser.add_argument_group('LSTM hyperparameter search (LSTM_HO)')
    lstm.add_argument('--num_samples', type=int, default=20, help='Trials per inner fold.')
    lstm.add_argument('--limited_search_space', type=str_to_bool, default=False,
                      help='Use the alternative search space (longer training, also AdamW).')
    lstm.add_argument('--eval_method', default='f1', choices=EVAL_METHODS, help='Score that trials are ranked by.')
    lstm.add_argument('--average_config', type=str_to_bool, default=False,
                      help='Combine the top configurations instead of using the best one.')
    lstm.add_argument('--duplicate_data', type=str_to_bool, default=False, help='Train on 10 copies of every trajectory.')
    lstm.add_argument('--random_truncate', type=str_to_bool, default=False,
                      help='Cut the duplicated trajectories to random lengths (needs --duplicate_data True).')
    lstm.add_argument('--region_continuous_strat', default='thal_to_nca', choices=REGION_CONTINUOUS_STRATEGIES,
                      help='When scoring trials, how to treat thalamus predicted below the STN.')
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.random_truncate and not args.duplicate_data:
        parser.error('--random_truncate True needs --duplicate_data True (only the copies are truncated)')
    return args


def evaluate_run(settings, folder, data_root):
    """Evaluate a results folder: logs the error counts; test-set runs also write the .mat export."""
    from divide_and_conquer.evaluation.evaluate import evaluate_results_folder
    return evaluate_results_folder(settings['ALGORITHM'], folder, is_test_set=settings['IS_TEST_SET'],
                                   distinct_nca_classes=settings['DISTINCT_NCA_CLASSES'],
                                   is_cluster=settings['IS_CLUSTER'], data_root=data_root)


def run(args):
    settings = build_settings(
        args.algorithm, is_test_set=args.is_test_set, is_cluster=args.is_cluster, data_root=args.data_root,
        results_folder=args.results_dir, num_folds=args.num_folds, num_iters=args.num_iters,
        iteration=args.iteration, distinct_nca_classes=args.distinct_nca_classes, num_samples=args.num_samples,
        limited_search_space=args.limited_search_space, eval_method=args.eval_method,
        average_config=args.average_config, random_truncate=args.random_truncate,
        duplicate_data=args.duplicate_data, region_continuous_strat=args.region_continuous_strat)
    if args.evaluate_only:
        return evaluate_run(settings, args.evaluate_only, args.data_root)

    from divide_and_conquer import pipeline
    from divide_and_conquer.data import load_trajectories

    traj_data = load_trajectories(settings)
    scheduler = None
    if settings['ALGORITHM'] == LSTM_HO:
        from divide_and_conquer.lstm.tuning import create_scheduler
        scheduler = create_scheduler()  # one for the whole run: it keeps state between searches

    parent_folder = settings['SAVE_PARENT_FOLDER']
    extras = {}
    if settings['IS_TEST_SET']:
        iteration_results = [pipeline.classify_test(traj_data, settings, scheduler)]
        extras = iteration_results[0].extras
    else:
        if settings['ITERATION'] == -1:
            iterations = range(settings['NUM_ITERS'])
        else:
            iterations = range(settings['ITERATION'], settings['ITERATION'] + 1)
        iteration_results = []
        for i in iterations:
            result = pipeline.classify_validate(traj_data, i, settings, scheduler)
            iteration_results.append(result)
            if settings['ALGORITHM'] == LSTM_HO:  # checkpoint: everything collected so far
                save_results(make_iteration_folder(parent_folder, i), collect(iteration_results))

    folder = make_results_folder(parent_folder, settings['ALGORITHM'], settings['IS_TEST_SET'])
    save_results(folder, collect(iteration_results))
    best_config = extras.get('best_config')
    if best_config:
        best_config = {**best_config, 'optimizer': best_config['optimizer'].__name__.lower()}
    save_settings(folder, settings, best_config)
    save_extra_results(folder, extras)
    logger.info('Results saved to %s', folder)

    evaluate_run(settings, folder, args.data_root)
    return folder


def collect(iteration_results):
    """Results of every iteration, as saved: each field becomes a list over iterations."""
    return {name: [getattr(result, name) for result in iteration_results] for name in RESULT_FILES}


def main(argv=None):
    limit_threads()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s: %(message)s')
    run(parse_args(argv))


if __name__ == '__main__':
    main()
