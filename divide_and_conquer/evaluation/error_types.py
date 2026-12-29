"""Clinically motivated error types for a (partial) trajectory prediction.

Given the true labels and depths of a whole trajectory and the predicted labels of its first n sites,
four mutually informative errors are checked for the target region (STN):

* false positive (fp): the target is predicted where it cannot be (before the true entry with the
  prediction already left it, after the true exit, or in a trajectory without the target);
* missed (false negative): the trajectory went through the target but it was not predicted (or for
  less than 1 mm);
* entry error (ee): the predicted entry into the target is at a different site than the true entry;
* exit error (exe): the predicted exit from the target is at a different site than the true exit.

A trajectory with a false positive or a miss is not checked for entry or exit errors. Lengths are in mm
(depth differences). All arrays are numpy arrays or 1D tensors; nothing is modified.
"""

import numpy as np

from divide_and_conquer.regions import SCRATCHING, STN, THAL

PRIMARY_REGION = STN  # the region whose errors are counted
SECONDARY_REGION = THAL  # reported when the error region was confused with this one
MIN_MM_FOR_ERROR = 1  # an error must span more than this many mm to be counted


def get_indices_of_class_in_labels(label_array, main_class):
    return np.where(label_array == main_class)[0]


def is_class_missing(label_array, main_class):
    return len(get_indices_of_class_in_labels(label_array, main_class)) == 0


def get_length_of_segment(depths, class_indices):
    if len(class_indices) == 0:
        return 0
    return depths[class_indices[0]] - depths[class_indices[-1]]


def is_mistaken_for_secondary_class(indices_pred_main_class, all_true_labels, secondary_class_id):
    """True if the secondary class is truly present where the main class was predicted."""
    return not is_class_missing(all_true_labels[indices_pred_main_class], secondary_class_id)


def pred_starts_after_exit(indices_pred_main_class, indices_labels_true):
    return indices_pred_main_class[0] > indices_labels_true[-1]


def pred_ends_before_entry(indices_pred_main_class, indices_labels_true):
    return indices_pred_main_class[-1] < indices_labels_true[0]


def pred_reached_true_exit(pred_labels, indices_labels_true):
    return len(pred_labels) > indices_labels_true[-1] + 1


def is_last_label_target_site(labels, main_class_id):
    return labels[-1] == main_class_id


def is_pred_full_trajectory(true_labels_all, pred_labels):
    return len(true_labels_all) == len(pred_labels)


def is_missed_mistaken_for_secondary_class(pred_labels, true_pos_class_indices, secondary_class_id):
    return len(np.where(pred_labels[true_pos_class_indices] == secondary_class_id)[0]) > 0


def true_and_pred_labels_overlap(pred_pos_class_indices, true_pos_class_indices):
    return len(np.intersect1d(pred_pos_class_indices, true_pos_class_indices)) > 0


def is_error_region_secondary_class(labels_array, error_start_idx, error_end_idx, secondary_class_id):
    """True if any label in [error_start_idx, error_end_idx] is the secondary class."""
    return len(np.where(labels_array[np.arange(error_start_idx, error_end_idx + 1)] == secondary_class_id)[0]) > 0


def check_false_positive(true_labels_all, pred_labels, depths, main_class_id):
    """Returns (is_false_positive, length, mistaken_for_thalamus, mistaken_for_scratching).

    A prediction of the main class is a false positive if the class is absent from the whole true
    trajectory, if it starts after the true exit, or if it ends before the true entry and the prediction
    has already left the class (if the prediction is still inside the class at its last site, that is
    counted as an early entry instead).
    """
    pred_pos_class_indices = get_indices_of_class_in_labels(pred_labels, main_class_id)
    true_pos_class_indices = get_indices_of_class_in_labels(true_labels_all, main_class_id)
    if is_class_missing(pred_labels, main_class_id):
        is_false_positive = False
    else:
        length_pred_segment = get_length_of_segment(depths, pred_pos_class_indices)
        if is_class_missing(true_labels_all, main_class_id):
            is_false_positive = True
        elif pred_starts_after_exit(pred_pos_class_indices, true_pos_class_indices):
            is_false_positive = True
        elif pred_ends_before_entry(pred_pos_class_indices, true_pos_class_indices):
            is_false_positive = not is_last_label_target_site(pred_labels, main_class_id)
        else:
            is_false_positive = False

    if not is_false_positive:
        return False, 0, False, False
    return (True, length_pred_segment,
            is_mistaken_for_secondary_class(pred_pos_class_indices, true_labels_all, THAL),
            is_mistaken_for_secondary_class(pred_pos_class_indices, true_labels_all, SCRATCHING))


def check_entry_error(true_labels_all, pred_labels, depths, main_class_id, secondary_class_id, is_false_positive,
                      missed):
    """Returns (is_entry_error, length, mistaken_for_secondary_class).

    The length is positive if the prediction enters too late and negative if too early. A predicted
    segment of at most 1 mm is not counted as an entry error.
    """
    if is_false_positive or missed:
        is_entry_error = False
    else:
        pred_pos_class_indices = get_indices_of_class_in_labels(pred_labels, main_class_id)
        true_pos_class_indices = get_indices_of_class_in_labels(true_labels_all, main_class_id)
        true_pos_class_sitewise = get_indices_of_class_in_labels(true_labels_all[:len(pred_labels)], main_class_id)
        if is_class_missing(true_labels_all, main_class_id):
            is_entry_error = False
        elif len(pred_pos_class_indices) == 0:
            # not predicted yet: an error only if the trajectory has truly entered the class already
            is_entry_error = len(true_pos_class_sitewise) > 0
        else:
            is_entry_error = pred_pos_class_indices[0] != true_pos_class_indices[0]
    if is_entry_error and len(pred_pos_class_indices) > 0:
        if np.abs(depths[pred_pos_class_indices[-1]] - depths[pred_pos_class_indices[0]]) <= MIN_MM_FOR_ERROR:
            is_entry_error = False

    if not is_entry_error:
        return False, 0, False
    if is_class_missing(pred_labels, main_class_id):
        entry_start_error_idx = true_pos_class_indices[0]
        entry_end_error_idx = len(pred_labels)
        mistaken_secondary_class = is_error_region_secondary_class(pred_labels, entry_start_error_idx,
                                                                   entry_end_error_idx - 1, secondary_class_id)
        length_entry_error = depths[true_pos_class_indices[0]] - depths[len(pred_labels)]
    else:
        entry_start_error_idx = min([true_pos_class_indices[0], pred_pos_class_indices[0]])
        entry_end_error_idx = max([true_pos_class_indices[0], pred_pos_class_indices[0]])
        mistake_second_class_in_pred = is_error_region_secondary_class(
            pred_labels, entry_start_error_idx, min([entry_end_error_idx, len(pred_labels) - 1]), secondary_class_id)
        mistake_second_class_in_true = is_error_region_secondary_class(
            true_labels_all, entry_start_error_idx, entry_end_error_idx, secondary_class_id)
        mistaken_secondary_class = (mistake_second_class_in_pred or mistake_second_class_in_true)
        length_entry_error = depths[true_pos_class_indices[0]] - depths[pred_pos_class_indices[0]]
    return is_entry_error, length_entry_error, mistaken_secondary_class


def check_exit_error(true_labels_all, pred_labels, depths, main_class_id, secondary_class_id, is_false_positive,
                     missed, min_exit_error):
    """Returns (is_exit_error, length, mistaken_for_secondary_class).

    Needs the class in both prediction and truth. Before the true exit has been reached, a prediction
    that already left the class counts only if it left at least ``min_exit_error`` mm above the last site.
    """
    if is_false_positive or missed:
        is_exit_error = False
    else:
        pred_pos_class_indices = get_indices_of_class_in_labels(pred_labels, main_class_id)
        true_pos_class_indices = get_indices_of_class_in_labels(true_labels_all, main_class_id)
        if is_class_missing(pred_labels, main_class_id) or is_class_missing(true_labels_all, main_class_id):
            is_exit_error = False
        else:
            start_exit_error = min([true_pos_class_indices[-1], pred_pos_class_indices[-1]])
            end_exit_error = max([true_pos_class_indices[-1], pred_pos_class_indices[-1]])
            length_exit_error = depths[true_pos_class_indices[-1]] - depths[pred_pos_class_indices[-1]]
            if not pred_reached_true_exit(pred_labels, true_pos_class_indices):
                if (true_and_pred_labels_overlap(pred_pos_class_indices, true_pos_class_indices)
                        and not is_last_label_target_site(pred_labels, main_class_id)):
                    is_exit_error = not (depths[pred_pos_class_indices[-1]] - depths[len(pred_labels) - 1] < min_exit_error)
                else:
                    is_exit_error = False
            else:
                is_exit_error = length_exit_error != 0

    if not is_exit_error:
        return False, 0, False
    # pred_labels may end before the true exit, so clip the error region to the predicted sites
    mistaken_secondary_error = (
        is_error_region_secondary_class(true_labels_all, start_exit_error, end_exit_error, secondary_class_id)
        or is_error_region_secondary_class(pred_labels, start_exit_error, min([end_exit_error, len(pred_labels) - 1]),
                                           secondary_class_id))
    return is_exit_error, length_exit_error, mistaken_secondary_error


def check_missed_region(true_labels_all, pred_labels, depths, main_class_id):
    """Returns (is_missed, length_missed, mistaken_for_thalamus, mistaken_for_scratching).

    Only judged once the prediction has passed the true exit (or reached the last site, if the trajectory
    ends inside the class). The class counts as missed if it was not predicted, or predicted for < 1 mm.
    """
    pred_pos_class_indices = get_indices_of_class_in_labels(pred_labels, main_class_id)
    true_pos_class_indices = get_indices_of_class_in_labels(true_labels_all, main_class_id)
    if is_class_missing(true_labels_all, main_class_id):
        is_region_missed = False
    else:
        if is_last_label_target_site(true_labels_all, main_class_id):
            can_judge = is_pred_full_trajectory(true_labels_all, pred_labels)
        else:
            can_judge = pred_reached_true_exit(pred_labels, true_pos_class_indices)
        if not can_judge:
            is_region_missed = False
        elif is_class_missing(pred_labels, main_class_id):
            is_region_missed = True
        else:
            is_region_missed = depths[pred_pos_class_indices[0]] - depths[pred_pos_class_indices[-1]] < MIN_MM_FOR_ERROR

    if not is_region_missed:
        return False, 0, False, False
    return (True, depths[true_pos_class_indices[0]] - depths[true_pos_class_indices[-1]],
            is_missed_mistaken_for_secondary_class(pred_labels, true_pos_class_indices, THAL),
            is_missed_mistaken_for_secondary_class(pred_labels, true_pos_class_indices, SCRATCHING))


def check_all_error_types(true_traj_labels, pred_labels, traj_depth_labels, primary_region=PRIMARY_REGION,
                          secondary_region=SECONDARY_REGION, min_mm_for_fp=MIN_MM_FOR_ERROR,
                          min_mm_for_exit=MIN_MM_FOR_ERROR):
    """Check one partial prediction for every error type. Returns a dict of lengths and confusions.

    ``min_mm_for_fp`` is accepted for symmetry with the callers, which compare the returned lengths
    against it; the checks themselves use fixed 1 mm thresholds, except the exit error's.
    """
    fp, len_fp, fp_mistaken_for_thal, fp_mistaken_for_scratching = check_false_positive(
        true_traj_labels, pred_labels, traj_depth_labels, primary_region)
    missed, len_missed, missed_mistaken_for_thal, missed_mistaken_for_scratching = check_missed_region(
        true_traj_labels, pred_labels, traj_depth_labels, primary_region)
    _, len_ee, ee_mistaken_for = check_entry_error(true_traj_labels, pred_labels, traj_depth_labels, primary_region,
                                                   secondary_region, fp, missed)
    _, len_exe, exe_mistaken_for = check_exit_error(true_traj_labels, pred_labels, traj_depth_labels, primary_region,
                                                    secondary_region, fp, missed, min_mm_for_exit)
    return {
        "len_fp": len_fp,
        "len_ee": len_ee,
        "len_exe": len_exe,
        "len_missed": len_missed,
        "fp_mistaken_for_thal": fp_mistaken_for_thal,
        "fp_mistaken_for_scratching": fp_mistaken_for_scratching,
        "ee_mistaken_for": ee_mistaken_for,
        "exe_mistaken_for": exe_mistaken_for,
        "missed_mistaken_for_thal": missed_mistaken_for_thal,
        "missed_mistaken_for_scratching": missed_mistaken_for_scratching,
    }
