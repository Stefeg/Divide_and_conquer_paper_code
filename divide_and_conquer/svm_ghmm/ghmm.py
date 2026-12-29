"""Gaussian HMM over the SVM scores of consecutive sites.

The hidden states are the region labels (NCA split by position, see
:func:`divide_and_conquer.regions.label_ncas_by_position`). The HMM is not fitted with EM: its start
probabilities, transition matrix and per-state Gaussian emissions are counted directly from the labelled
training trajectories.
"""

import numpy as np

from divide_and_conquer.data import split_by_trajectory
from divide_and_conquer.regions import SCRATCHING


def train(labels, features, num_classes):
    """Build the HMM from per-trajectory ``labels`` and the matching site-level SVM scores ``features``.

    If scratching never appears in training, its state and score column are dropped.

    Returns the model and the score columns (states) it uses.
    """
    import hmmlearn.hmm as hmm

    classes_present = range(0, num_classes)
    cat_labels = np.concatenate(labels)
    if SCRATCHING not in cat_labels:
        num_classes -= 1
        classes_present = np.delete(classes_present, SCRATCHING)
        features = np.delete(features, SCRATCHING, axis=1)
    num_features = features.shape[1]
    class_means = np.zeros((num_classes, num_features))
    class_covars = np.zeros((num_classes, num_features))
    for class_id in range(num_classes):
        this_class_indices = np.where(cat_labels == class_id)[0]
        class_means[class_id, :] = np.mean(features[this_class_indices, :], axis=0)
        class_covars[class_id, :] = np.var(features[this_class_indices, :], axis=0)
    ghmm_model = hmm.GaussianHMM(n_components=num_classes, covariance_type="diag")
    ghmm_model.transmat_, ghmm_model.startprob_ = get_transition_matrix(num_classes, labels)
    ghmm_model.covars_ = class_covars
    ghmm_model.means_ = class_means
    return ghmm_model, classes_present


def get_transition_matrix(num_classes, all_hmm_labels):
    """Transition matrix and start probabilities counted from the training trajectories.

    A class that is never followed by another site (absent, or only at the end of trajectories) gives a
    division by zero, i.e. a NaN row, which hmmlearn rejects. The real training sets avoid this.
    """
    pi_hmm, num_occurrences = np.zeros(num_classes), np.zeros(num_classes)
    transition_matrix = np.zeros((num_classes, num_classes))
    for this_traj_labels in all_hmm_labels:
        pi_hmm[this_traj_labels[0]] += 1
        for site in range(len(this_traj_labels) - 1):
            pre_state = this_traj_labels[site]
            post_state = this_traj_labels[site + 1]
            transition_matrix[(pre_state, post_state)] += 1
            num_occurrences[pre_state] += 1
    for row in range(num_classes):
        pi_hmm[row] = pi_hmm[row] / len(all_hmm_labels)
        for col in range(num_classes):
            transition_matrix[row, col] = transition_matrix[row, col] / num_occurrences[row]
    return transition_matrix, pi_hmm


def predict_traj(traj_scores, ghmm_model):
    """Viterbi-decode the first 1, 2, ..., n sites of a trajectory: one prediction per prefix."""
    return [ghmm_model.predict(traj_scores[:site_idx, :]) for site_idx in range(1, len(traj_scores) + 1)]


def predict(scores_test, test_trajs, test_labels, ghmm_model, classes_present):
    """Predict every test trajectory site by site. Returns (predictions, labels), per trajectory."""
    test_labels_by_traj = split_by_trajectory(test_labels, test_trajs)
    scores_test = scores_test[:, classes_present]
    test_preds = [predict_traj(scores_test[np.where(test_trajs == traj)[0], :], ghmm_model)
                  for traj in np.unique(test_trajs)]
    return test_preds, test_labels_by_traj
