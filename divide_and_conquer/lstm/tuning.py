"""LSTM hyperparameter search with Ray Tune and HyperOpt.

The training data are split again into ``NUM_FOLDS`` inner folds. For each inner fold, one ``tune.run``
samples ``NUM_SAMPLES`` configurations; each trial trains on the inner training trajectories and is scored
on the inner validation trajectories after every epoch (see :func:`objective`). The best rows of all inner
folds are pooled, and the single best (or, with AVERAGE_CONFIG, a combination) is written into the
settings, where :func:`divide_and_conquer.lstm.training.train_and_predict` reads it.

Reproducibility notes. Ray runs in local mode, so trials run one after another in this process and draw
from the same random number generators as the final training. One HyperOpt searcher is shared by the
inner folds of a search, and one ASHA scheduler by every search in the process (create it once with
:func:`create_scheduler`). Both carry state between ``tune.run`` calls; changing either changes which
configuration is chosen.
"""

import copy
import logging
import os
import random
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

from divide_and_conquer.config import EVAL_METHODS, NUM_CALIBRATION_SITES
from divide_and_conquer.evaluation.error_types import (MIN_MM_FOR_ERROR, PRIMARY_REGION, SECONDARY_REGION,
                                                       check_all_error_types)
from divide_and_conquer.features import preprocess_features
from divide_and_conquer.lstm.training import (build_model, encode_labels, make_loader, maybe_duplicate_data,
                                              predict_first_sites, train_epoch)
from divide_and_conquer.regions import NCA, POST_STN_NCA, POST_THAL_NCA, STN, make_regions_continuous

logger = logging.getLogger(__name__)

METRIC = 'f1_score'  # name under which every evaluation method reports its score to Ray Tune
RANDOM_SEED = 42
INNER_SPLIT_SEED = 42
RAY_NUM_CPUS = 6
MAX_CONCURRENT_TRIALS = 8
# Clinical score: weight of each error type (false positive, entry error, exit error, false negative).
CLINICAL_SCORE_WEIGHTS = [1., 0.5, 0.5, 1.]


# ---------------------------------------------------------------------------------------------------
# Ray
# ---------------------------------------------------------------------------------------------------

def init_ray():
    import ray
    ray.init(ignore_reinit_error=True, num_cpus=RAY_NUM_CPUS, local_mode=True)


@contextmanager
def keep_working_directory():
    """Restore the working directory after a ray tune run.

    In local mode ray changes the process's working directory to a trial folder and never changes it
    back, which breaks every relative or cwd-based path used afterwards.
    """
    cwd = os.getcwd()
    try:
        yield
    finally:
        os.chdir(cwd)


def create_search_space(limited_search_space=False):
    """The HyperOpt search space. The limited space trains longer and also tries AdamW."""
    from hyperopt import hp
    if limited_search_space:
        optimizers = [torch.optim.Adam, torch.optim.SGD, torch.optim.AdamW]
        epochs = [20, 30, 40]
    else:
        optimizers = [torch.optim.Adam, torch.optim.SGD]
        epochs = [10, 20, 30]
    return {
        "lr": hp.loguniform("lr", np.log(1e-5), np.log(1e-1)),
        "hidden_size": hp.choice("hidden_size", [16, 32, 64, 128]),
        "num_layers": hp.choice("num_layers", [1, 2, 3]),
        "dropout": hp.uniform("dropout", 0.1, 0.5),
        "batch_size": hp.choice("batch_size", [32, 64, 128]),
        "optimizer": hp.choice("optimizer", optimizers),
        "epochs": hp.choice("epochs", epochs),
        "bidirectional": hp.choice("bidirectional", [True, False]),
    }


def create_scheduler():
    """ASHA early stopping. Create one per process and pass it to every search (see module docstring)."""
    from ray.tune.schedulers import ASHAScheduler
    return ASHAScheduler(metric=METRIC, mode="max", max_t=150, grace_period=7, reduction_factor=2)


def seed_everything(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------------------------------

def split_train_validation(data_for_classification, max_len, fold, num_folds):
    """Copy of the data in which the training trajectories are split into inner train/validation sets."""
    data = copy.deepcopy(data_for_classification)
    num_trajs_in_train = int(data_for_classification['train_features'].shape[0] / max_len)
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=INNER_SPLIT_SEED)
    train_traj_indices, val_traj_indices = list(kf.split(np.arange(num_trajs_in_train)))[fold]

    by_traj = {
        'features': data_for_classification['train_features'].reshape(num_trajs_in_train, max_len, -1),
        'labels': data_for_classification['train_labels'].reshape(num_trajs_in_train, max_len),
        'mask': np.array(data_for_classification['train_mask']).reshape(num_trajs_in_train, max_len),
        'traj_idx': np.array(data_for_classification['train_traj_idx']).reshape(num_trajs_in_train, max_len),
        'depths': data_for_classification['train_depths'].reshape(num_trajs_in_train, max_len),
    }
    num_features = by_traj['features'].shape[2]
    for key in ('features', 'labels', 'mask', 'traj_idx'):
        shape = (-1, num_features) if key == 'features' else (-1,)
        data[f'train_{key}'] = by_traj[key][train_traj_indices].reshape(shape)
        data[f'val_{key}'] = by_traj[key][val_traj_indices].reshape(shape)
    data['val_depths'] = by_traj['depths'][val_traj_indices].reshape(-1)
    return data


def get_clinical_score(val_error_dict_by_traj):
    """Weighted fraction of validation trajectories without each error type."""
    norm_weights = [w / sum(CLINICAL_SCORE_WEIGHTS) for w in CLINICAL_SCORE_WEIGHTS]
    fp_acc, ee_acc, exe_acc, fn_acc = [1 - np.mean(val_error_dict_by_traj[err]) for err in ['fp', 'ee', 'exe', 'fn']]
    return np.matmul(norm_weights, np.array([fp_acc, ee_acc, exe_acc, fn_acc]).T)


def _merge_distinct_ncas(labels):
    return [NCA if x in (POST_THAL_NCA, POST_STN_NCA) else x for x in labels]


def score_epoch(settings, val_predictions, val_labels_by_traj, val_depths_by_traj, max_len):
    """Score one epoch from the site-by-site validation predictions.

    Args:
        val_predictions: list over num_sites of (site_preds, site_true_labels), each num_trajs x max_len.

    'f1' is the macro F1 over all scored sites after making regions continuous; 'clinical' is
    :func:`get_clinical_score`; 'both' is their mean; 'both_patient_wise' is the mean over trajectories
    of the per-trajectory macro F1 (without making regions continuous).
    """
    eval_method = settings['EVAL_METHOD']
    strategy = settings['REGION_CONTINUOUS_STRAT']
    num_val_trajs = len(val_labels_by_traj)
    val_error_dict_by_traj = {err: np.zeros(num_val_trajs) for err in ('fp', 'ee', 'exe', 'fn')}
    patient_preds = [[] for _ in range(num_val_trajs)]
    patient_labels = [[] for _ in range(num_val_trajs)]
    all_preds, all_true_labels = [], []
    start_site = NUM_CALIBRATION_SITES

    for num_sites, (site_preds, site_true_labels) in zip(np.arange(NUM_CALIBRATION_SITES, max_len), val_predictions):
        end_site = num_sites + 1
        if eval_method in ('clinical', 'both'):
            for traj_idx in range(len(site_preds)):
                this_traj_site_preds = make_regions_continuous(torch.tensor(site_preds[traj_idx][start_site:end_site]),
                                                               strategy)
                results_dict = check_all_error_types(true_traj_labels=val_labels_by_traj[traj_idx][start_site:],
                                                     pred_labels=this_traj_site_preds,
                                                     traj_depth_labels=val_depths_by_traj[traj_idx][start_site:],
                                                     primary_region=PRIMARY_REGION, secondary_region=SECONDARY_REGION,
                                                     min_mm_for_fp=MIN_MM_FOR_ERROR, min_mm_for_exit=MIN_MM_FOR_ERROR)
                for err, key in (('fp', 'len_fp'), ('ee', 'len_ee'), ('exe', 'len_exe'), ('fn', 'len_missed')):
                    if results_dict[key] > MIN_MM_FOR_ERROR:
                        val_error_dict_by_traj[err][traj_idx] = 1
        for traj_idx in range(len(site_preds)):
            patient_preds[traj_idx].extend(site_preds[traj_idx, start_site:end_site])
            patient_labels[traj_idx].extend(site_true_labels[traj_idx, start_site:end_site])

        continuous_preds = np.array([make_regions_continuous(torch.tensor(site_pred), strategy).numpy()
                                     for site_pred in site_preds[:, start_site:end_site]])
        all_preds.extend(continuous_preds.flatten())
        all_true_labels.extend(site_true_labels[:, start_site:end_site].flatten())

    if settings['DISTINCT_NCA_CLASSES']:
        all_true_labels = _merge_distinct_ncas(all_true_labels)
        all_preds = _merge_distinct_ncas(all_preds)
        patient_labels = [_merge_distinct_ncas(patient_label) for patient_label in patient_labels]
        patient_preds = [_merge_distinct_ncas(patient_pred) for patient_pred in patient_preds]

    if eval_method == 'clinical':
        return get_clinical_score(val_error_dict_by_traj)
    if eval_method == 'f1':
        return f1_score(all_true_labels, all_preds, average='macro')
    if eval_method == 'both':
        return np.mean([f1_score(all_true_labels, all_preds, average='macro'), get_clinical_score(val_error_dict_by_traj)])
    if eval_method == 'both_patient_wise':
        return np.mean([f1_score(patient_label, patient_pred, average='macro')
                        for patient_label, patient_pred in zip(patient_labels, patient_preds)])
    raise ValueError(f'Evaluation method {eval_method!r} not implemented; expected one of {EVAL_METHODS}')


def objective(config, data_for_classification_ref, settings, max_len, fold):
    """Ray Tune trainable: train one configuration on an inner fold, reporting a score after every epoch.

    The score is reported every epoch so the ASHA scheduler can stop poor trials early.
    """
    import ray
    from ray import train
    data_for_classification = ray.get(data_for_classification_ref)
    data = split_train_validation(data_for_classification, max_len, fold, settings['NUM_FOLDS'])
    data['train_features'], data['val_features'], data['all_weights'] = preprocess_features(
        settings, data['train_features'], data['val_features'], data['train_labels'], data['feature_indices'])
    data = maybe_duplicate_data(data, settings)

    if settings['DISTINCT_NCA_CLASSES']:
        train_labels, val_labels = data['train_labels'], data['val_labels']
    else:
        train_labels, val_labels = encode_labels(data['train_labels'], data['val_labels'])
    num_classes = len(data_for_classification['unique_labels'])
    batch_size = config["batch_size"]

    model, criterion, optimizer = build_model(num_features=data['train_features'].shape[1], num_classes=num_classes,
                                              hidden_size=config["hidden_size"], num_layers=config["num_layers"],
                                              lr=config["lr"], dropout=config["dropout"],
                                              bidirectional=config["bidirectional"],
                                              optimizer=config["optimizer"].__name__.lower())
    train_loader, _ = make_loader(data['train_features'], train_labels, data['train_mask'], max_len,
                                  batch_size=batch_size, random_truncation=settings['RANDOM_TRUNCATE'],
                                  num_duplicates=data['dup_num'])

    num_val_trajs = len(np.unique(data['val_traj_idx']))
    val_labels_by_traj = data['val_labels'].reshape(num_val_trajs, max_len)
    val_depths_by_traj = data['val_depths'].reshape(num_val_trajs, max_len)

    for _ in range(config["epochs"]):
        train_epoch(model, train_loader, optimizer, criterion, num_classes)
        # Validation must run inside the epoch, so the scheduler can decide whether to stop the trial.
        val_predictions = []
        for num_sites in np.arange(NUM_CALIBRATION_SITES, max_len):
            val_loader, _ = make_loader(data['val_features'], val_labels, data['val_mask'], max_len,
                                        num_sites=num_sites, batch_size=batch_size)
            site_preds, _, site_true_labels, _ = predict_first_sites(model, val_loader, batch_size, num_sites)
            site_preds = np.concatenate(site_preds, axis=0)
            site_true_labels = np.concatenate(site_true_labels, axis=0)
            if not settings['DISTINCT_NCA_CLASSES']:
                site_preds[site_preds == 2] = STN  # back from LSTM label 2 to the region label of STN
                site_true_labels[site_true_labels == 2] = STN
            val_predictions.append((site_preds, site_true_labels))
        train.report({METRIC: score_epoch(settings, val_predictions, val_labels_by_traj, val_depths_by_traj, max_len)})


# ---------------------------------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------------------------------

def _trial_dirname(trial):
    return f"{trial.config['batch_size']}_{trial.config['lr']}_trial"


def run_search(data_for_classification, settings, scheduler, search_seed, top_fraction):
    """Search hyperparameters on the training part of ``data_for_classification``.

    Args:
        search_seed: seed of the HyperOpt searcher.
        top_fraction: fraction of each inner fold's trials (best first) kept for choosing the config.

    Returns:
        The pooled top trials (a DataFrame with 'f1_score' and 'config/...' columns), and the best
        config of the last inner fold's search as reported by Ray Tune.
    """
    from ray import put, tune
    from ray.tune.search.hyperopt import HyperOptSearch
    init_ray()
    max_len = data_for_classification['max_len']
    storage_path = os.path.join(os.path.expanduser("~"), "ray_results")
    os.makedirs(storage_path, exist_ok=True)

    seed_everything()
    search_algo = HyperOptSearch(create_search_space(settings['LIMITED_SEARCH_SPACE']), metric=METRIC, mode="max",
                                 random_state_seed=search_seed)
    data_for_classification_ref = put(data_for_classification)
    top_configs = pd.DataFrame()
    for fold_idx in range(settings['NUM_FOLDS']):
        with keep_working_directory():
            analysis = tune.run(
                lambda config: objective(config, data_for_classification_ref, settings=settings, max_len=max_len,
                                         fold=fold_idx),
                search_alg=search_algo,
                scheduler=scheduler,
                num_samples=settings['NUM_SAMPLES'],
                max_concurrent_trials=MAX_CONCURRENT_TRIALS,
                verbose=1,
                storage_path=storage_path,
                checkpoint_at_end=False,
                checkpoint_freq=0,
                log_to_file=False,
                trial_dirname_creator=_trial_dirname,
            )
        configs_df = analysis.dataframe()
        num_to_keep = int(np.round(configs_df.shape[0] * top_fraction))
        top_configs = pd.concat([top_configs, configs_df.nlargest(num_to_keep, [METRIC])])
        with pd.option_context('display.max_columns', None):
            logger.info('Top configurations so far:\n%s', top_configs)
    return top_configs, analysis.get_best_config(metric=METRIC, mode="max")


def apply_chosen_config(settings, top_configs):
    """Write the chosen hyperparameters into ``settings`` (in place).

    Takes the best-scoring row of ``top_configs``. With settings['AVERAGE_CONFIG'] the hyperparameters are
    instead combined over all rows: the most common value of each discrete one, the geometric mean
    learning rate and the mean dropout. The paper's runs did not use AVERAGE_CONFIG.
    """
    chosen_row = top_configs.nlargest(1, METRIC)
    logger.info('Chosen configuration:\n%s', chosen_row)
    if settings['AVERAGE_CONFIG']:
        settings['BATCH_SIZE'] = top_configs['config/batch_size'].mode()[0].item()
        settings['LEARNING_RATE'] = np.exp(np.log(top_configs["config/lr"]).mean())
        settings['NUM_EPOCHS'] = top_configs['config/epochs'].mode()[0].item()
        settings['NUM_LAYERS_LSTM'] = top_configs['config/num_layers'].mode()[0].item()
        settings['LAYER_SIZE'] = top_configs['config/hidden_size'].mode()[0].item()
        settings['BIDIRECTIONAL'] = top_configs['config/bidirectional'].mode()[0].item()
        settings['OPTIMIZER'] = top_configs['config/optimizer'].mode()[0].__name__.lower()
        settings['DROPOUT'] = top_configs['config/dropout'].mean().item()
    else:
        settings['BATCH_SIZE'] = chosen_row['config/batch_size'].item()
        settings['LEARNING_RATE'] = chosen_row['config/lr'].item()
        settings['NUM_EPOCHS'] = chosen_row['config/epochs'].item()
        settings['NUM_LAYERS_LSTM'] = chosen_row['config/num_layers'].item()
        settings['LAYER_SIZE'] = chosen_row['config/hidden_size'].item()
        settings['BIDIRECTIONAL'] = chosen_row['config/bidirectional'].item()
        settings['OPTIMIZER'] = chosen_row['config/optimizer'].item().__name__.lower()
        settings['DROPOUT'] = chosen_row['config/dropout'].item()
