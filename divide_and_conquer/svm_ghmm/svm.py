"""One-vs-rest SVMs whose decision scores feed the Gaussian HMM."""

import logging
import random
import time

import numpy as np
from sklearn import svm
from sklearn.preprocessing import LabelBinarizer

from divide_and_conquer.regions import NCA, POST_STN_NCA, POST_THAL_NCA, REGION_DICT, SCRATCHING

logger = logging.getLogger(__name__)

NUM_LATENCY_SAMPLES = 100


def log_decision_latency(clf, x_test, num_samples=NUM_LATENCY_SAMPLES):
    """Log how long the SVM takes to score a single site (the real-time cost during surgery)."""
    times = []
    for _ in range(num_samples):
        this_sample = x_test[random.randrange(0, len(x_test)), :].reshape(1, -1)
        start_time = time.time()
        clf.decision_function(this_sample)
        times.append(time.time() - start_time)
    logger.info("Decision function time per site: max %s, mean %s +/- %s", np.max(times), np.mean(times), np.std(times))


def fit_get_scores(clf, x_train, x_test, y_one_class):
    """Fit ``clf`` to one binary problem; return its decision scores on train and test."""
    clf.fit(x_train, y_one_class)
    scores_train = clf.decision_function(x_train).squeeze()
    scores_test = clf.decision_function(x_test).squeeze()
    log_decision_latency(clf, x_test)
    return scores_train, scores_test


def binarize_labels(y_train, y_test):
    """One column of 0/1 per class (one vs. rest)."""
    label_binarize = LabelBinarizer()
    return label_binarize.fit_transform(y_train), label_binarize.transform(y_test)


def get_sv_fraction_by_traj(svs, train_var_by_traj):
    """For each class's SVM, the fraction of each training trajectory's sites that are support vectors.

    Args:
        svs: per class, the indices (into the concatenated training sites) of the support vectors.
        train_var_by_traj: any per-trajectory list of the training set, to get trajectory lengths.
    """
    traj_lens = [len(traj) for traj in train_var_by_traj]
    traj_ends = np.concatenate(([0], np.cumsum(traj_lens)))
    traj_indices = [np.searchsorted(traj_ends, sv_region, side="right") - 1 for sv_region in svs]
    return [np.bincount(traj_indices_reg) / traj_lens for traj_indices_reg in traj_indices]


def do_svm(data_for_classification):
    """Train one RBF SVM per class present in the training labels.

    Returns:
        scores_train, scores_test: num_sites x 6 decision scores, one column per region label. Post-
            thalamic NCA, and scratching / post-STN NCA when absent from training, copy the NCA column.
        support_v: per class, the support vector indices.
    """
    support_v = []
    train_labels = data_for_classification['train_labels']
    y_one_v_all_train, y_one_v_all_test = binarize_labels(train_labels, data_for_classification['test_labels'])
    scores_train, scores_test = [np.zeros([num_samples, len(REGION_DICT)])
                                 for num_samples in [len(y_one_v_all_train), len(y_one_v_all_test)]]
    # probability=True does not change the decision scores; only its internal calibration is wasted work.
    clf = svm.SVC(kernel='rbf', C=1, gamma="scale", class_weight="balanced", decision_function_shape="ovr",
                  probability=True)
    classes_present = np.unique(train_labels)
    for class_idx, class_label in enumerate(classes_present):
        logger.info('Classifying class %s', class_label)
        this_scores_train, this_scores_test = fit_get_scores(
            clf, data_for_classification['train_features'], data_for_classification['test_features'],
            y_one_v_all_train[:, class_idx])
        scores_train[:, class_label] = this_scores_train
        scores_test[:, class_label] = this_scores_test
        support_v.append(clf.support_)

    scores_train[:, POST_THAL_NCA] = scores_train[:, NCA]
    scores_test[:, POST_THAL_NCA] = scores_test[:, NCA]
    for label in (SCRATCHING, POST_STN_NCA):  # merged into NCA before training
        if label not in train_labels:
            scores_train[:, label] = scores_train[:, NCA]
            scores_test[:, label] = scores_test[:, NCA]
    return scores_train, scores_test, support_v
