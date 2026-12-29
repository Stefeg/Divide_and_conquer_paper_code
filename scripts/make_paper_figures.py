"""Evaluate the paper's runs of all three algorithms and draw the paper's figures.

    python scripts/make_paper_figures.py                       # evaluate, cache, plot
    python scripts/make_paper_figures.py --load_saved_results  # plot from the cached evaluation

Expects, under --results_dir (default results/Final_results_pre_plots/):
    results_2025-02-25_20-10-16_algorithm_LSTM_HO_test/   the LSTM test-set run reported in the paper
    results_LSTM_train/                                    100 cross-validation iterations (see concatenate_lstm_train_runs.py)
    results_SVM-GHMM_test/, results_SVM-GHMM_train/
and the HaGuide MATLAB results in <data_root>/Matlab_hmm_results/.
Run it in the svm-ghmm environment (with seaborn installed).
"""

import argparse
import logging
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from divide_and_conquer.config import HAGUIDE, LSTM_HO, REPO_FOLDER, SVM_GHMM, default_data_root  # noqa: E402
from divide_and_conquer.evaluation import figures  # noqa: E402
from divide_and_conquer.evaluation.evaluate import evaluate_results_folder  # noqa: E402

LSTM_TEST_RUN = 'results_2025-02-25_20-10-16_algorithm_LSTM_HO_test'
LSTM_TRAIN_RUN = 'results_LSTM_train'
SVM_GHMM_TEST_RUN = 'results_SVM-GHMM_test'
SVM_GHMM_TRAIN_RUN = 'results_SVM-GHMM_train'
HAGUIDE_TEST_FILE = 'all_mat_results_hmm_test_2021.mat'
HAGUIDE_TRAIN_FILE = 'all_mat_results_hmm_2021.mat'


def evaluate_all(results_dir, haguide_dir, data_root):
    def run(algorithm, path, is_test_set):
        return evaluate_results_folder(algorithm, path, is_test_set=is_test_set, data_root=data_root)

    test_results = {
        'LSTM': run(LSTM_HO, os.path.join(results_dir, LSTM_TEST_RUN), True),
        'SVM-GHMM': run(SVM_GHMM, os.path.join(results_dir, SVM_GHMM_TEST_RUN), True),
        'HaGuide': run(HAGUIDE, os.path.join(haguide_dir, HAGUIDE_TEST_FILE), True),
    }
    train_results = {
        'LSTM': run(LSTM_HO, os.path.join(results_dir, LSTM_TRAIN_RUN), False),
        'HaGuide': run(HAGUIDE, os.path.join(haguide_dir, HAGUIDE_TRAIN_FILE), False),
        'SVM-GHMM': run(SVM_GHMM, os.path.join(results_dir, SVM_GHMM_TRAIN_RUN), False),
    }
    return test_results, train_results


def plot_all(test_results, train_results, data_root):
    figures.plot_test_bar(test_results, by_targ=True)
    figures.plot_acc_sens_spec(test_results)
    figures.plot_pca_spikes(test_results['SVM-GHMM'], is_norm=False, data_root=data_root)
    figures.plot_pca_spikes(test_results['SVM-GHMM'], is_norm=True, data_root=data_root)
    figures.plot_svs_vs_errors(train_results, test_results)
    figures.plot_svm_scores_scatter(test_results['SVM-GHMM'])
    figures.plot_train_bar(train_results, by_targ=True)
    figures.plot_confusion_matrices(test_results)
    figures.plot_acc_sens_spec_boxplots(test_results, metric='acc_patient_wise')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results_dir', default=os.path.join(REPO_FOLDER, 'results', 'Final_results_pre_plots'))
    parser.add_argument('--data_root', default=None, help='Folder holding Matlab_features/ (default: repository parent).')
    parser.add_argument('--haguide_dir', default=None, help='Default: <data_root>/Matlab_hmm_results.')
    parser.add_argument('--load_saved_results', action='store_true', help='Plot from the cached evaluation.')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    data_root = args.data_root or default_data_root()
    haguide_dir = args.haguide_dir or os.path.join(data_root, 'Matlab_hmm_results')
    cache_folder = os.path.join(args.results_dir, 'results_all_algos')
    test_cache = os.path.join(cache_folder, 'test_results_by_diagnosis.pkl')
    train_cache = os.path.join(cache_folder, 'train_results_by_diagnosis.pkl')

    if args.load_saved_results:
        with open(test_cache, 'rb') as file:
            test_results = pickle.load(file)
        with open(train_cache, 'rb') as file:
            train_results = pickle.load(file)
    else:
        test_results, train_results = evaluate_all(args.results_dir, haguide_dir, data_root)
        os.makedirs(cache_folder, exist_ok=True)
        for path, results in ((test_cache, test_results), (train_cache, train_results)):
            with open(path, 'wb') as file:
                pickle.dump(results, file)
    plot_all(test_results, train_results, data_root)


if __name__ == '__main__':
    main()
