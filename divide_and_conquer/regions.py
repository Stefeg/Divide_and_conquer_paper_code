"""Anatomical region labels and the label transformations shared by both algorithms.

A DBS trajectory passes, from top to bottom, through non-cellular area (NCA), the thalamus, NCA again,
the subthalamic nucleus (STN) and NCA below it. Each recording site carries one of these labels:

    0  pre_thal_nca    NCA above the thalamus
    1  thal            thalamus
    2  post_thal_nca   NCA between thalamus and STN
    3  stn             subthalamic nucleus
    4  post_stn_nca    NCA below the STN
    5  scratching      outside the STN but close to it: about to enter it, or passing near it

Most of the pipeline merges every NCA (and scratching) into label 0 and works with the three classes
NCA (0), thalamus (1) and STN (3).
"""

import numpy as np
import torch

REGION_DICT = {"pre_thal_nca": 0,
               "thal": 1,
               "post_thal_nca": 2,
               "stn": 3,
               "post_stn_nca": 4,
               "scratching": 5
               }
NCA = REGION_DICT['pre_thal_nca']
THAL = REGION_DICT['thal']
POST_THAL_NCA = REGION_DICT['post_thal_nca']
STN = REGION_DICT['stn']
POST_STN_NCA = REGION_DICT['post_stn_nca']
SCRATCHING = REGION_DICT['scratching']

# How make_regions_continuous resolves thalamus predicted below the STN, which is anatomically impossible.
REGION_CONTINUOUS_STRATEGIES = ('thal_to_nca', 'thal_to_thal', 'thal_to_stn', 'stn_to_thal')


def merge_into_nca(labels, set_scratching_to_nca, set_post_stn_to_nca):
    """Return a copy of ``labels`` with scratching and/or post-STN NCA relabelled as NCA (0)."""
    merged = np.copy(labels)
    if set_scratching_to_nca:
        merged[(merged == SCRATCHING)] = NCA
    if set_post_stn_to_nca:
        merged[(merged == POST_STN_NCA)] = NCA
    return merged


def label_ncas_by_position(labels, traj_indices, unique_trajs):
    """Relabel NCA sites by where they lie: below the thalamus -> 2, below the STN -> 4.

    Lets a Gaussian HMM learn that NCA after the thalamus is a different state from NCA before it.
    ``labels`` is modified in place and also returned.

    Below the STN, a site gets 4 only if it was 0 before the post-thalamic relabelling; any other site
    below the STN gets back its original label.
    """
    for unique_traj in unique_trajs:
        this_traj_indices = np.where(traj_indices == unique_traj)[0]
        this_traj_labels = labels[this_traj_indices]
        relabelled = this_traj_labels.copy()
        if THAL in this_traj_labels:
            end_thal = np.where(this_traj_labels == THAL)[0][-1]
            relabelled[end_thal + 1:] = np.where(this_traj_labels[end_thal + 1:] == NCA,
                                                 POST_THAL_NCA, this_traj_labels[end_thal + 1:])
            labels[this_traj_indices] = relabelled
        if STN in this_traj_labels:
            end_stn = np.where(this_traj_labels == STN)[0][-1]
            relabelled[end_stn + 1:] = np.where(this_traj_labels[end_stn + 1:] == NCA,
                                                POST_STN_NCA, this_traj_labels[end_stn + 1:])
        labels[this_traj_indices] = relabelled
    return labels


def label_ncas_serially(labels):
    """For one trajectory of 0/1/3 labels: NCA below the thalamus -> 2, NCA below the STN -> 4. In place."""
    if THAL in labels:
        last_thal = np.where(labels == THAL)[0][-1]
        labels[last_thal + 1:][labels[last_thal + 1:] == NCA] = POST_THAL_NCA
    if STN in labels:
        last_stn = np.where(labels == STN)[0][-1]
        labels[last_stn + 1:][(labels[last_stn + 1:] == NCA) | (labels[last_stn + 1:] == POST_THAL_NCA)] = POST_STN_NCA
    return labels


def make_regions_continuous(preds, strategy):
    """Fill the gaps in thalamus and STN predictions of one trajectory (a 1D torch tensor).

    Every site from the first to the last prediction of a region is set to that region. The final site of
    the trajectory is never overwritten (the fill stops at ``len - 1``), as in the paper's runs.

    If thalamus is still predicted after the last STN site, ``strategy`` decides what happens to those
    sites: 'thal_to_nca' sets them to NCA, 'thal_to_thal' to thalamus, 'thal_to_stn' to STN, and
    'stn_to_thal' instead turns the STN segment into thalamus.

    Returns a new tensor; ``preds`` is not modified.
    """
    filled = torch.clone(preds)
    last_thal = None
    len_traj = len(preds)
    if THAL in preds:
        first_thal = np.where(preds == THAL)[0][0]
        last_thal = np.where(preds == THAL)[0][-1]
        filled[first_thal:min([last_thal + 1, len_traj - 1])] = THAL
    if STN in preds:
        first_stn = np.where(preds == STN)[0][0]
        last_stn = np.where(preds == STN)[0][-1]
        filled[first_stn:min([last_stn + 1, len_traj - 1])] = STN
        if last_thal is not None and last_thal > last_stn:
            after_stn = slice(last_stn + 1, min([last_thal + 1, len_traj - 1]))
            if strategy == 'thal_to_nca':
                filled[after_stn] = NCA
            elif strategy == 'thal_to_thal':
                filled[after_stn] = THAL
            elif strategy == 'thal_to_stn':
                filled[after_stn] = STN
            elif strategy == 'stn_to_thal':
                filled[first_stn:min([last_stn + 1, len_traj - 1])] = THAL
    return filled
