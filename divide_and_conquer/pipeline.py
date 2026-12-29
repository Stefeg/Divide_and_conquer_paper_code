"""Train and test the classifiers: once on the held-out test set, or by repeated k-fold cross-validation.

Both entry points return a :class:`ClassificationResult` whose fields have one entry per fold (a single
entry for the test set). See :mod:`divide_and_conquer.results_io` for how they are stored.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.model_selection import KFold
from tqdm import tqdm

from divide_and_conquer.config import LSTM_HO, SVM_GHMM
from divide_and_conquer.data import split_by_trajectory
from divide_and_conquer.features import preprocess_features
from divide_and_conquer.regions import label_ncas_by_position
from divide_and_conquer.svm_ghmm import ghmm
from divide_and_conquer.svm_ghmm.svm import do_svm, get_sv_fraction_by_traj

logger = logging.getLogger(__name__)

# The hyperparameter search differs slightly between the two settings (as in the paper's runs):
TEST_SET_SEARCH_SEED = 43
CROSS_VALIDATION_SEARCH_SEED = 42
TEST_SET_TOP_FRACTION = 1  # every trial of every inner fold competes for the best configuration
CROSS_VALIDATION_TOP_FRACTION = 0.20  # the best 20% of trials of each inner fold
TEST_SET_TORCH_SEED = 42


@dataclass
class ClassificationResult:
    preds: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    masks: list = field(default_factory=list)
    depths: list = field(default_factory=list)
    test_indices: list = field(default_factory=list)
    # SVM-GHMM test set: svm_test_scores, support_vecs, pca_weights. LSTM test set: best_config.
    extras: dict = field(default_factory=dict)

    def add_fold(self, preds, labels, masks, depths):
        self.preds.append(preds)
        self.labels.append(labels)
        self.masks.append(masks)
        self.depths.append(depths)


def prepare_for_classification(train_data, test_data, feature_indices, max_len=None):
    """Concatenate per-trajectory lists into site-level arrays.

    Returns a dict with 'train_features' / 'test_features' (sites x features), 'train_labels',
    'test_labels', 'train_traj_idx', 'test_traj_idx' (trajectory id of every site), 'train_mask',
    'test_mask' (padding masks, or [] without padding), 'train_depths', 'test_depths', 'max_len'
    (padded trajectory length) and 'feature_indices' (column range of each feature).
    """
    cat_train, cat_test = {}, {}
    for key in train_data.keys():
        if isinstance(train_data[key], list):
            cat_train[key] = np.concatenate(train_data[key], axis=0)
            cat_test[key] = np.concatenate(test_data[key], axis=0)
        else:
            cat_train[key] = train_data[key]
            cat_test[key] = test_data[key]
    return {'train_features': cat_train['features'], 'test_features': cat_test['features'],
            'train_labels': cat_train['labels'], 'test_labels': cat_test['labels'],
            'train_traj_idx': cat_train['traj_idx'], 'test_traj_idx': cat_test['traj_idx'],
            'train_mask': cat_train.get('mask', []), 'test_mask': cat_test.get('mask', []),
            'max_len': max_len, 'train_depths': cat_train['depths'], 'test_depths': cat_test['depths'],
            'feature_indices': feature_indices}


def _site_traj_ids(labels, traj_ids):
    """For each trajectory, its id repeated once per site."""
    return [[i] * len(labels[i]) for i in traj_ids]


# ---------------------------------------------------------------------------------------------------
# The two algorithms, on one train/test split
# ---------------------------------------------------------------------------------------------------

def classify_lstm_ho(data_for_classification, unique_labels, settings, scheduler, search_seed, top_fraction):
    """Search LSTM hyperparameters on the training part, then train and predict the test part.

    The chosen hyperparameters are written into ``settings``. Returns (preds, labels, masks, depths,
    best config of the last inner search).
    """
    from divide_and_conquer.lstm.training import maybe_duplicate_data, train_and_predict
    from divide_and_conquer.lstm.tuning import apply_chosen_config, run_search

    data_for_classification['unique_labels'] = unique_labels
    top_configs, best_config = run_search(data_for_classification, settings, scheduler, search_seed, top_fraction)
    apply_chosen_config(settings, top_configs)

    (data_for_classification['train_features'], data_for_classification['test_features'],
     data_for_classification['all_weights']) = preprocess_features(
        settings, data_for_classification['train_features'], data_for_classification['test_features'],
        data_for_classification['train_labels'], data_for_classification['feature_indices'])
    data_for_classification = maybe_duplicate_data(data_for_classification, settings)
    preds, labels, masks, depths = train_and_predict(data_for_classification, settings)
    return preds, labels, masks, depths, best_config


def classify_svm_ghmm(data_for_classification, settings):
    """Train the SVMs and the HMM on the training part and predict the test part site by site.

    Returns (preds, labels, depths) per test trajectory, and the extras saved for test-set runs.
    """
    (data_for_classification['train_features'], data_for_classification['test_features'],
     data_for_classification['all_weights']) = preprocess_features(
        settings, data_for_classification['train_features'], data_for_classification['test_features'],
        data_for_classification['train_labels'], data_for_classification['feature_indices'])
    scores_train, scores_test, support_v = do_svm(data_for_classification)

    train_traj_idx = data_for_classification['train_traj_idx']
    train_labels_ncas = label_ncas_by_position(data_for_classification['train_labels'], train_traj_idx,
                                               np.unique(train_traj_idx))
    labels_for_ghmm = split_by_trajectory(train_labels_ncas, train_traj_idx)
    ghmm_model, classes_present = ghmm.train(labels_for_ghmm, scores_train, scores_train.shape[-1])
    preds, test_labels_by_traj = ghmm.predict(scores_test, data_for_classification['test_traj_idx'],
                                              data_for_classification['test_labels'], ghmm_model, classes_present)
    test_depths = split_by_trajectory(data_for_classification['test_depths'], data_for_classification['test_traj_idx'])
    extras = {'svm_test_scores': scores_test,
              'support_vecs': get_sv_fraction_by_traj(svs=support_v, train_var_by_traj=labels_for_ghmm),
              'pca_weights': data_for_classification['all_weights']['pca']}
    return preds, test_labels_by_traj, test_depths, extras


# ---------------------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------------------

def classify_test(traj_data, settings, scheduler=None):
    """Train on the whole training set and classify the held-out test set."""
    torch.manual_seed(TEST_SET_TORCH_SEED)
    result = ClassificationResult()
    train_data = {'features': traj_data['features'], 'labels': traj_data['labels'],
                  'traj_idx': _site_traj_ids(traj_data['labels'], traj_data['traj_idx']), 'depths': traj_data['depths']}
    test_data = {'features': traj_data['test_features'], 'labels': traj_data['test_labels'],
                 'traj_idx': _site_traj_ids(traj_data['test_labels'], traj_data['test_traj_idx']),
                 'depths': traj_data['test_depths']}
    max_len = len(train_data['labels'][0])

    if settings['ALGORITHM'] == LSTM_HO:
        result.test_indices.append(np.unique(test_data['traj_idx']))
        train_data['mask'], test_data['mask'] = traj_data['mask'], traj_data['test_masks']
        data = prepare_for_classification(train_data, test_data, traj_data['feature_indices'], max_len)
        preds, labels, masks, depths, best_config = classify_lstm_ho(
            data, traj_data['unique_labels'], settings, scheduler, TEST_SET_SEARCH_SEED, TEST_SET_TOP_FRACTION)
        result.add_fold(preds, labels, masks, depths)
        result.extras['best_config'] = best_config
    elif settings['ALGORITHM'] == SVM_GHMM:
        result.test_indices.append(np.unique(np.concatenate(test_data['traj_idx'])))
        data = prepare_for_classification(train_data, test_data, traj_data['feature_indices'], max_len)
        preds, labels, depths, result.extras = classify_svm_ghmm(data, settings)
        result.add_fold(preds, labels, None, depths)
        result.masks = []  # SVM-GHMM has no padding
    else:
        raise ValueError(f"Cannot train algorithm {settings['ALGORITHM']!r}")
    return result


def classify_validate(traj_data, iter_id, settings, scheduler=None):
    """One iteration of k-fold cross-validation over the training trajectories (shuffled with seed iter_id)."""
    kf = KFold(n_splits=settings['NUM_FOLDS'], random_state=iter_id, shuffle=True)
    result = ClassificationResult()
    for train_index, test_index in tqdm(kf.split(traj_data['traj_idx']), desc=f"Iter {iter_id}",
                                        total=kf.get_n_splits(traj_data['traj_idx'])):
        train_data, test_data = [{
            'features': [traj_data['features'][i] for i in indices],
            'labels': [traj_data['labels'][i] for i in indices],
            'traj_idx': [[i] * len(traj_data['labels'][i]) for i in indices],
            'depths': [traj_data['depths'][i] for i in indices],
        } for indices in [train_index, test_index]]
        result.test_indices.append(test_index)
        max_len = len(train_data['labels'][0])

        if settings['ALGORITHM'] == LSTM_HO:
            train_data['mask'], test_data['mask'] = [[traj_data['mask'][i] for i in indices]
                                                     for indices in [train_index, test_index]]
            data = prepare_for_classification(train_data, test_data, traj_data['feature_indices'], max_len)
            preds, labels, masks, depths, _ = classify_lstm_ho(
                data, traj_data['unique_labels'], settings, scheduler, CROSS_VALIDATION_SEARCH_SEED,
                CROSS_VALIDATION_TOP_FRACTION)
            result.add_fold(preds, labels, masks, depths)
        elif settings['ALGORITHM'] == SVM_GHMM:
            data = prepare_for_classification(train_data, test_data, traj_data['feature_indices'], max_len)
            preds, labels, depths, _ = classify_svm_ghmm(data, settings)
            result.add_fold(preds, labels, None, depths)
            result.masks = []
        else:
            raise ValueError(f"Cannot train algorithm {settings['ALGORITHM']!r}")
    return result
