"""Evaluate saved results of any algorithm, including the MATLAB HaGuide reference."""

import numpy as np
import scipy.io

from divide_and_conquer.config import HAGUIDE, build_settings
from divide_and_conquer.data import load_targets
from divide_and_conquer.evaluation.performance import evaluate_performance


def load_haguide_results(mat_file):
    """Load HaGuide's MATLAB results into the nested-list layout of the other algorithms."""
    mat = scipy.io.loadmat(mat_file)
    preds = mat['all_pred_m'].squeeze()
    depths = mat['all_depths_m'].squeeze()
    labels = mat['all_true_states_m'].squeeze()
    preds, depths, labels = [list(map(np.squeeze, var)) for var in [preds, depths, labels]]
    for i in range(len(preds)):
        labels[i] = np.atleast_1d(np.squeeze(labels[i][-1]))
        depths[i] = np.atleast_1d(np.squeeze(depths[i][-1]))
        for j in range(len(preds[i])):
            preds[i][j] = np.atleast_1d(np.squeeze(preds[i][j]))
    # wrap in single iteration and fold levels
    return {'preds': [[preds]], 'depths': [[depths]], 'labels': [[labels]]}


def evaluate_results_folder(algorithm, folder_name, is_test_set=True, distinct_nca_classes=False, is_cluster=False,
                            data_root=None):
    """Evaluate one results folder (for HaGuide: its MATLAB results file). See ``evaluate_performance``.

    The evaluation always resolves thalamus predicted below the STN with the default 'thal_to_nca'
    strategy, whatever strategy the run was tuned with. This is how the paper's results were evaluated.
    """
    settings = build_settings(algorithm, is_test_set=is_test_set, is_cluster=is_cluster, data_root=data_root,
                              distinct_nca_classes=distinct_nca_classes)
    targets = load_targets(settings)
    if algorithm == HAGUIDE:
        return evaluate_performance(settings, folder_name, targets, results_dict=load_haguide_results(folder_name))
    return evaluate_performance(settings, folder_name, targets)
