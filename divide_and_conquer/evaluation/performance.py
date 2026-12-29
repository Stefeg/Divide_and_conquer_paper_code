"""Evaluate a results folder: trajectory error rates, accuracy/sensitivity/specificity, and a .mat export.

Results are stored as nested lists (see :mod:`divide_and_conquer.results_io`):

* SVM-GHMM and HaGuide: ``var[iteration][fold][trajectory]``; predictions have one more level, one
  prediction per number of sites seen.
* LSTM: ``var[iteration][fold][num_sites][batch]`` tensors of shape (trajectories, max_len). They are
  reshaped into (iterations, trajectories, num_sites, max_len) tensors by :func:`reshape_vars`.
"""

import logging
import os

import numpy as np
import scipy.io
import torch

from divide_and_conquer.config import HAGUIDE, LSTM_HO, NUM_CALIBRATION_SITES, SVM_GHMM
from divide_and_conquer.evaluation.error_types import MIN_MM_FOR_ERROR, check_all_error_types
from divide_and_conquer.regions import (NCA, POST_STN_NCA, POST_THAL_NCA, SCRATCHING, STN, THAL,
                                        label_ncas_serially, make_regions_continuous)
from divide_and_conquer.results_io import load_result

logger = logging.getLogger(__name__)

EVALUATED_CLASSES = [NCA, THAL, STN]
ERROR_TYPES = ('fp', 'ee', 'exe', 'missed')


# ---------------------------------------------------------------------------------------------------
# Accuracy, sensitivity, specificity
# ---------------------------------------------------------------------------------------------------

def compute_confusion_mat(classes, these_labels, these_preds, confusion_matrix):
    for label_idx, true_label in enumerate(classes):
        for pred_idx, pred_label in enumerate(classes):
            confusion_matrix[label_idx, pred_idx] += np.sum(
                (these_labels.numpy() == true_label) & (these_preds.numpy() == pred_label))
    return confusion_matrix


def compute_acc_metrics(classes, confusion_matrix, verbose=True):
    """One-vs-rest accuracy, sensitivity and specificity of every class (nan where undefined)."""
    acc, sens, spec = [torch.zeros(len(classes)) for _ in range(3)]
    for label_idx, true_label in enumerate(classes):
        TP = confusion_matrix[label_idx, label_idx]
        FN = np.sum(confusion_matrix[label_idx, :]) - TP
        FP = np.sum(confusion_matrix[:, label_idx]) - TP
        TN = np.sum(confusion_matrix) - (TP + FN + FP)
        acc[label_idx] = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else float('nan')
        sens[label_idx] = TP / (TP + FN) if (TP + FN) > 0 else float('nan')
        spec[label_idx] = TN / (TN + FP) if (TN + FP) > 0 else float('nan')
    if verbose:
        for label_idx, true_label in enumerate(classes):
            logger.info('Class %s: accuracy %s, sensitivity %s, specificity %s',
                        true_label, acc[label_idx], sens[label_idx], spec[label_idx])
    return acc, sens, spec


def evaluate_acc_sens_spec(labels, preds, num_trajs, mask=None, only_last_site=False, patient_wise=False):
    """Site-wise accuracy, sensitivity and specificity of NCA, thalamus and STN.

    Every partial prediction of every trajectory is scored (or only the final one, with
    ``only_last_site``). With ``mask`` (LSTM), labels/preds are (trajs, num_sites, max_len) tensors;
    without it (SVM-GHMM, HaGuide), labels are per-trajectory arrays and preds per-trajectory lists of
    partial predictions. All NCA labels and scratching count as NCA.

    Returns (acc, sens, spec, confusion_matrix); with ``patient_wise``, one row per trajectory.
    """
    classes = EVALUATED_CLASSES
    if patient_wise:
        confusion_matrix = np.zeros((num_trajs, len(classes), len(classes)))
    else:
        confusion_matrix = np.zeros((len(classes), len(classes)))

    for traj_idx in range(num_trajs):
        if mask is not None:
            num_calib_sites = torch.nonzero(mask[traj_idx][-1]).flatten()[0]  # index of first non-calibration site

        if only_last_site:
            if mask is not None:
                start_increm_site = np.where(mask[traj_idx][-1] == 1)[0][-1] - num_calib_sites - 1
            else:
                start_increm_site = len(labels[traj_idx]) - 1
        else:
            start_increm_site = 0
        # LSTM results start at the first non-calibration site; the others contain only non-calibration sites
        for post_calib_site_idx in range(start_increm_site, len(labels[traj_idx])):
            if isinstance(labels, torch.Tensor):
                these_labels = labels[traj_idx][post_calib_site_idx]
                these_preds = preds[traj_idx][post_calib_site_idx]
            else:
                # one label vector per trajectory; one prediction per number of sites seen
                these_labels = torch.tensor(labels[traj_idx][:post_calib_site_idx + 1])
                these_preds = torch.tensor(preds[traj_idx][post_calib_site_idx])

            if mask is not None:
                this_mask = mask[traj_idx][post_calib_site_idx]
                if torch.nonzero(this_mask).shape[0] == 0:  # only calibration sites
                    continue
                if this_mask[post_calib_site_idx + num_calib_sites - 1] == 0:  # past the end of the trajectory
                    continue
                these_labels = these_labels[this_mask == 1]
                these_preds = these_preds[this_mask == 1]
            these_labels[(these_labels == POST_STN_NCA) | (these_labels == POST_THAL_NCA) | (these_labels == SCRATCHING)] = NCA
            these_preds[(these_preds == POST_STN_NCA) | (these_preds == POST_THAL_NCA) | (these_preds == SCRATCHING)] = NCA
            if patient_wise:
                confusion_matrix[traj_idx] = compute_confusion_mat(classes, these_labels, these_preds, confusion_matrix[traj_idx])
            else:
                confusion_matrix = compute_confusion_mat(classes, these_labels, these_preds, confusion_matrix)

    if patient_wise:
        acc, sens, spec = [np.zeros((num_trajs, len(classes))) for _ in range(3)]
        for i in range(num_trajs):
            acc[i], sens[i], spec[i] = compute_acc_metrics(classes, confusion_matrix[i], verbose=False)
    else:
        acc, sens, spec = compute_acc_metrics(classes, confusion_matrix)
    return acc, sens, spec, confusion_matrix


def evaluate_svm_only(svm_scores, labels):
    """Accuracy, sensitivity and specificity of the SVM alone (argmax of its scores), without the GHMM."""
    svm_only_preds = np.argmax(svm_scores, axis=1)
    true_labels = np.array([item for sublist in labels for item in sublist])
    classes = np.unique(true_labels)
    confusion_matrix = np.zeros((len(classes), len(classes)))
    confusion_matrix = compute_confusion_mat(classes, torch.tensor(true_labels), torch.tensor(svm_only_preds), confusion_matrix)
    return compute_acc_metrics(classes, confusion_matrix)


# ---------------------------------------------------------------------------------------------------
# Trajectory error types
# ---------------------------------------------------------------------------------------------------

def evaluate_traj_errors_svm_ghmm(depths, labels, preds):
    """Error flags per iteration and trajectory (folds flattened), for SVM-GHMM and HaGuide results.

    A trajectory is flagged with at most one error type per partial prediction, checked in the order
    fp, ee, exe, missed. (The LSTM version below checks each type independently.)
    """
    fp, ee, exe, missed = [torch.zeros((len(preds), len(preds[0]) * len(preds[0][0]))) for _ in range(4)]
    for iteration in range(len(preds)):
        fp_iter = torch.zeros((len(preds[iteration]), len(preds[iteration][0])))
        ee_iter = torch.zeros_like(fp_iter)
        exe_iter = torch.zeros_like(fp_iter)
        missed_iter = torch.zeros_like(fp_iter)
        for fold in range(len(preds[iteration])):
            for traj in range(len(preds[iteration][fold])):
                these_depths = depths[iteration][fold][traj]  # whole trajectory
                these_labels = labels[iteration][fold][traj]
                for cum_site in range(len(preds[iteration][fold][traj])):
                    result_dict = check_all_error_types(true_traj_labels=these_labels,
                                                        pred_labels=preds[iteration][fold][traj][cum_site],
                                                        traj_depth_labels=these_depths)
                    if result_dict['len_fp'] > MIN_MM_FOR_ERROR:
                        fp_iter[fold, traj] = 1
                    elif result_dict['len_ee'] > MIN_MM_FOR_ERROR:
                        ee_iter[fold, traj] = 1
                    elif result_dict['len_exe'] > MIN_MM_FOR_ERROR:
                        exe_iter[fold, traj] = 1
                    elif result_dict['len_missed'] > MIN_MM_FOR_ERROR:
                        missed_iter[fold, traj] = 1
        fp[iteration], ee[iteration], exe[iteration], missed[iteration] = (
            fp_iter.flatten(), ee_iter.flatten(), exe_iter.flatten(), missed_iter.flatten())
    return fp, ee, exe, missed


def evaluate_traj_errors_lstm(depths, labels, masks, preds):
    """Error flags per iteration and trajectory for LSTM results (see :func:`reshape_vars` for shapes)."""
    fp, ee, exe, missed = [torch.zeros_like(depths[:, :, 0, 0]) for _ in range(4)]
    for iteration in range(depths.shape[0]):
        for traj in range(depths.shape[1]):
            for post_calib_site_idx in range(depths.shape[2]):
                these_depths = depths[iteration, traj, -1]  # whole trajectory
                these_labels = labels[iteration, traj, -1]
                these_masks = masks[iteration, traj, post_calib_site_idx]
                these_preds = preds[iteration, traj, post_calib_site_idx]
                if torch.nonzero(these_masks).shape[0] == 0:  # only calibration sites
                    continue
                num_calib_sites = torch.nonzero(these_masks).flatten()[0]  # index of first non-calibration site
                cum_preds = these_preds[these_masks == 1]
                if these_masks[post_calib_site_idx + num_calib_sites - 1] == 0:  # past the end of the trajectory
                    continue
                if cum_preds.shape[0] > 0:
                    these_depths = these_depths[num_calib_sites:]
                    these_labels = these_labels[num_calib_sites:]
                result_dict = check_all_error_types(true_traj_labels=these_labels, pred_labels=cum_preds,
                                                    traj_depth_labels=these_depths)
                if result_dict['len_fp'] > MIN_MM_FOR_ERROR:
                    fp[iteration, traj] = 1
                if result_dict['len_ee'] > MIN_MM_FOR_ERROR:
                    ee[iteration, traj] = 1
                if result_dict['len_exe'] > MIN_MM_FOR_ERROR:
                    exe[iteration, traj] = 1
                if result_dict['len_missed'] > MIN_MM_FOR_ERROR:
                    missed[iteration, traj] = 1
    return fp, ee, exe, missed


def get_target_of_error_indices(error, test_indices, target):
    """For each iteration, the DBS target ('STN'/'PSA') of every trajectory flagged in ``error``."""
    target_error = []
    for iteration, this_iter_error in enumerate(error):
        iter_test_indices = test_indices[iteration]
        target_error.append([target[iter_test_indices[err_idx]]
                             for err_idx in np.atleast_1d(torch.nonzero(this_iter_error).squeeze()).tolist()])
    return target_error


# ---------------------------------------------------------------------------------------------------
# Reshaping LSTM results
# ---------------------------------------------------------------------------------------------------

def cat_batches(depths, labels, masks, preds):
    """Concatenate the per-batch tensors of every (iteration, fold, num_sites). In place."""
    for iteration in range(len(preds)):
        for fold in range(len(preds[iteration])):
            for site in range(len(preds[iteration][fold])):
                for var in [preds, labels, masks, depths]:
                    var[iteration][fold][site] = torch.cat(var[iteration][fold][site], dim=0)
    return depths, labels, masks, preds


def cat_folds(depths, labels, masks, preds):
    """Stack folds into (iterations, num_sites, trajectories, max_len) tensors; calibration sites masked out."""
    new_preds, new_labels, new_masks, new_depths = torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0)
    for iteration in range(len(preds)):
        lengths = [len(sublist) for sublist in preds[iteration] if isinstance(sublist, list)]
        assert len(set(lengths)) == 1  # every fold has the same number of site counts
        iter_preds, iter_labels, iter_masks, iter_depths = torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0)
        for site in range(len(preds[iteration][0])):
            temp_preds, temp_labels, temp_masks, temp_depths = [
                torch.cat([var[iteration][fold][site] for fold in range(len(var[iteration]))], dim=0)
                for var in [preds, labels, masks, depths]]
            temp_masks[:, range(NUM_CALIBRATION_SITES)] = 0
            iter_preds, iter_labels, iter_masks, iter_depths = [
                torch.cat((iter_var, temp_var.unsqueeze(0)), dim=0) for iter_var, temp_var in
                zip([iter_preds, iter_labels, iter_masks, iter_depths], [temp_preds, temp_labels, temp_masks, temp_depths])]
        new_preds, new_labels, new_masks, new_depths = [
            torch.cat((var, iter_var.unsqueeze(0)), dim=0) for var, iter_var in
            zip([new_preds, new_labels, new_masks, new_depths], [iter_preds, iter_labels, iter_masks, iter_depths])]
    return new_depths, new_labels, new_masks, new_preds


def send_labels_from_lstm_to_regular(labels, settings):
    """Map LSTM labels back to region labels (2 -> STN), make regions continuous and relabel NCA serially."""
    if not settings['DISTINCT_NCA_CLASSES']:
        labels[labels == 2] = STN
    for iteration in range(len(labels)):
        for site in range(len(labels[iteration])):
            this_labels = labels[iteration][site]
            for i in range(this_labels.shape[0]):
                this_labels[i] = make_regions_continuous(this_labels[i], settings['REGION_CONTINUOUS_STRAT'])
                this_labels[i] = label_ncas_serially(this_labels[i])
            labels[iteration][site] = this_labels
    return labels


def reshape_vars(settings, depths, labels, masks, preds):
    """iterations -> folds -> num_sites -> batches  becomes  (iterations, trajectories, num_sites, max_len)."""
    depths, labels, masks, preds = cat_batches(depths, labels, masks, preds)
    depths, labels, masks, preds = cat_folds(depths, labels, masks, preds)
    labels = send_labels_from_lstm_to_regular(labels, settings)
    preds = send_labels_from_lstm_to_regular(preds, settings)
    return [var.permute(0, 2, 1, 3) for var in [depths, labels, masks, preds]]


# ---------------------------------------------------------------------------------------------------
# MATLAB export
# ---------------------------------------------------------------------------------------------------

def is_nested_list(var):
    return isinstance(var[0], np.ndarray)


def pad_nested_list(var):
    """NaN-pad the per-trajectory arrays of the first iteration and fold, so they can be saved to .mat."""
    max_len = max(len(var[0][0][n]) for n in range(len(var[0][0])))
    padded_list = []
    for sublist in var[0][0]:
        if is_nested_list(sublist):  # predictions: one array per number of sites
            padded_sublist = np.array([np.concatenate((np.array(subsublist), np.full(max_len - len(subsublist), np.nan)))
                                       for subsublist in sublist])
        else:
            padded_sublist = np.concatenate((np.array(sublist), np.full(max_len - len(sublist), np.nan)))
        padded_list.append(padded_sublist)
    return padded_list


def test_results_mat_path(folder_name, algorithm):
    return os.path.join(folder_name, f"{algorithm}_test_results.mat")


# ---------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------

def evaluate_performance(settings, folder_name, target, results_dict=None):
    """Evaluate one results folder (or, for HaGuide, already loaded ``results_dict``).

    Test-set runs also write ``<ALGORITHM>_test_results.mat`` into the folder.

    Returns a dict with, per error type, the flags per iteration and trajectory and the targets of the
    flagged trajectories; the trajectory counts per target; and, for test-set runs, accuracy,
    sensitivity, specificity (overall, at the last site, and per patient) and confusion matrices.
    SVM-GHMM test runs also carry the SVM-only metrics, SVM scores, support vectors and PCA weights.
    """
    summary = dict.fromkeys(['acc', 'sens', 'spec', 'svm_only_acc', 'svm_only_sens', 'svm_only_spec', 'svs',
                             'svm_for_scatter', 'pca_weights', 'acc_last_site', 'sens_last_site',
                             'spec_last_site', 'confusion_mat', 'acc_patient_wise', 'sens_patient_wise',
                             'spec_patient_wise', 'confusion_mat_pt'])
    if results_dict is None:
        depths, labels, masks, preds, test_idx = [load_result(folder_name, name)
                                                  for name in ['depths', 'labels', 'masks', 'preds', 'test_indices']]
        test_indices = np.array([np.concatenate(sublist) for sublist in test_idx])  # iterations x trajectories
    else:
        depths, labels, preds = results_dict['depths'], results_dict['labels'], results_dict['preds']
        test_indices = np.arange(len(depths[0][0]))
    if test_indices.ndim == 1:
        test_indices = np.expand_dims(test_indices, axis=0)

    algorithm = settings['ALGORITHM']
    is_test_set = settings['IS_TEST_SET']
    if algorithm == LSTM_HO:
        depths, labels, masks, preds = reshape_vars(settings, depths, labels, masks, preds)
        fp, ee, exe, missed = evaluate_traj_errors_lstm(depths, labels, masks, preds)
        if is_test_set:
            site_args = dict(labels=labels.squeeze(), preds=preds.squeeze(), num_trajs=labels.shape[1], mask=masks.squeeze())
            summary['acc'], summary['sens'], summary['spec'], summary['confusion_mat'] = evaluate_acc_sens_spec(**site_args)
            summary['acc_last_site'], summary['sens_last_site'], summary['spec_last_site'], _ = evaluate_acc_sens_spec(
                **site_args, only_last_site=True)
            (summary['acc_patient_wise'], summary['sens_patient_wise'], summary['spec_patient_wise'],
             summary['confusion_mat_pt']) = evaluate_acc_sens_spec(**site_args, patient_wise=True)
            scipy.io.savemat(test_results_mat_path(folder_name, algorithm),
                             {'depths': depths.numpy(), 'labels': labels.numpy(), 'masks': masks.numpy(),
                              'preds': preds.numpy(), 'test_idx': np.array(test_idx[0])})

    elif algorithm in (SVM_GHMM, HAGUIDE):
        fp, ee, exe, missed = evaluate_traj_errors_svm_ghmm(depths, labels, preds)
        if is_test_set:
            if algorithm == SVM_GHMM:
                padded_depths, padded_labels, padded_preds = [pad_nested_list(var) for var in [depths, labels, preds]]
                scipy.io.savemat(test_results_mat_path(folder_name, algorithm),
                                 {'depths': np.array(padded_depths), 'labels': np.array(padded_labels),
                                  'preds': np.array(padded_preds, dtype=object), 'test_idx': np.array(test_idx[0][0])})
            site_args = dict(labels=labels[0][0], preds=preds[0][0], num_trajs=len(labels[0][0]))
            summary['acc'], summary['sens'], summary['spec'], summary['confusion_mat'] = evaluate_acc_sens_spec(**site_args)
            if algorithm == HAGUIDE:
                summary['acc'][1], summary['sens'][1], summary['spec'][1] = 0, 0, 0  # HaGuide does not detect the thalamus
            summary['acc_last_site'], summary['sens_last_site'], summary['spec_last_site'], _ = evaluate_acc_sens_spec(
                **site_args, only_last_site=True)
            (summary['acc_patient_wise'], summary['sens_patient_wise'], summary['spec_patient_wise'],
             summary['confusion_mat_pt']) = evaluate_acc_sens_spec(**site_args, patient_wise=True)
            if algorithm == SVM_GHMM:
                svm_scores = load_result(folder_name, 'svm_test_scores')
                summary['svm_only_acc'], summary['svm_only_sens'], summary['svm_only_spec'] = evaluate_svm_only(
                    svm_scores, labels[0][0])
                summary['svm_for_scatter'] = {'svm_scores': svm_scores, 'true_labels': labels[0][0]}
                summary['svs'] = load_result(folder_name, 'support_vecs')
                summary['pca_weights'] = load_result(folder_name, 'pca_weights')
    else:
        raise ValueError(f'Evaluation not implemented for algorithm {algorithm!r}')

    fp_targ, ee_targ, exe_targ, missed_targ = [get_target_of_error_indices(err, test_indices, target)
                                               for err in [fp, ee, exe, missed]]
    num_psa_trajs = len([item for item in target if item == 'PSA'])
    logger.info('fp: %s, ee: %s, exe: %s, missed: %s', fp.sum(), ee.sum(), exe.sum(), missed.sum())
    return {'fp': {'fp': fp, 'targ': fp_targ}, 'ee': {'ee': ee, 'targ': ee_targ}, 'exe': {'exe': exe, 'targ': exe_targ},
            'missed': {'missed': missed, 'targ': missed_targ}, 'num_psa': num_psa_trajs,
            'num_stn': len(target) - num_psa_trajs, 'test_indices': test_indices, **summary}
