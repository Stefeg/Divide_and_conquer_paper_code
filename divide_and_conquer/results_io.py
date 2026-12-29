"""Reading and writing the files in a results folder.

Every run writes the following, as nested lists saved with ``torch.save``. The ``_lstm`` suffix is
historical: SVM-GHMM runs use the same names.

    preds_lstm.pth      predictions
    labels_lstm.pth     true labels
    masks_lstm.pth      padding masks (LSTM; empty lists for SVM-GHMM)
    depths_lstm.pth     site depths
    all_test_lstm.pth   test trajectories: ids for test-set runs, positions in the training set for
                        cross-validation runs

and ``settings.json``. LSTM test-set runs add ``metadata.json``; SVM-GHMM test-set runs add
``svm_scores.pth``, ``support_vecs.pth`` and ``pca_weights.pth``. Any of these may also be stored
gzip-compressed (``.pth.gz``), as the concatenated cluster runs are.
"""

import gzip
import json
import os
from datetime import datetime

import torch

RESULT_FILES = {
    'preds': 'preds_lstm.pth',
    'labels': 'labels_lstm.pth',
    'masks': 'masks_lstm.pth',
    'depths': 'depths_lstm.pth',
    'test_indices': 'all_test_lstm.pth',
}
EXTRA_RESULT_FILES = {
    'svm_test_scores': 'svm_scores.pth',
    'support_vecs': 'support_vecs.pth',
    'pca_weights': 'pca_weights.pth',
}
SETTINGS_FILE = 'settings.json'
METADATA_FILE = 'metadata.json'  # LSTM test runs: best config of the last inner search fold


def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def make_results_folder(parent_folder, algorithm, is_test_set):
    folder = os.path.join(parent_folder, f"results_{timestamp()}_algorithm_{algorithm}_{'test' if is_test_set else 'train'}")
    os.makedirs(folder, exist_ok=True)
    return folder


def make_iteration_folder(parent_folder, iteration):
    """Checkpoint folder written after each cross-validation iteration of LSTM_HO."""
    folder = os.path.join(parent_folder, f"results_{timestamp()}_iter_{iteration}")
    os.makedirs(folder, exist_ok=True)
    return folder


def save_results(folder, results):
    """Save ``results`` (a dict keyed like RESULT_FILES) into ``folder``."""
    for name, file_name in RESULT_FILES.items():
        torch.save(results[name], os.path.join(folder, file_name))


def save_extra_results(folder, extras):
    for name, file_name in EXTRA_RESULT_FILES.items():
        if name in extras:
            torch.save(extras[name], os.path.join(folder, file_name))


def is_json_serializable(obj):
    try:
        json.dumps(obj)
        return True
    except (TypeError, ValueError):
        return False


def save_settings(folder, settings, best_config=None):
    """Write the JSON-serializable settings, and the search's best config if there is one."""
    with open(os.path.join(folder, SETTINGS_FILE), 'w') as json_file:
        json.dump({key: value for key, value in settings.items() if is_json_serializable(value)}, json_file, indent=4)
    if best_config:
        with open(os.path.join(folder, METADATA_FILE), 'w') as json_file:
            json.dump(best_config, json_file, indent=4)


def load_result(folder, name):
    """Load one result (a key of RESULT_FILES or EXTRA_RESULT_FILES), compressed or not."""
    file_name = {**RESULT_FILES, **EXTRA_RESULT_FILES}[name]
    file_path = os.path.join(folder, file_name)
    if os.path.exists(file_path):
        return torch.load(file_path)
    if os.path.exists(file_path + '.gz'):
        with gzip.open(file_path + '.gz', 'rb') as file:
            return torch.load(file)
    raise FileNotFoundError(f"{file_name} (or {file_name}.gz) not found in {folder}")
