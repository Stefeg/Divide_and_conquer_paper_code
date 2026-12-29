# Divide and Conquer: automatic detection of the thalamus and STN along DBS trajectories

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25757924.svg)](https://doi.org/10.5281/zenodo.25757924)

Code for

> Glowinsky S, Israel ZH, Heymann S, Bergman H. "Divide and Conquer: Automatic Detection of the Thalamus to
> Empower DBS Physiological Navigation to the Subthalamic Region." *IEEE Transactions on Neural Systems and
> Rehabilitation Engineering* 33:2672–2683 (2025). doi:[10.1109/TNSRE.2025.3582777](https://doi.org/10.1109/TNSRE.2025.3582777)

During deep brain stimulation (DBS) surgery a microelectrode is advanced towards the subthalamic nucleus
(STN), recording at sites along the way. This code labels every site as non-cellular area (NCA),
thalamus or STN, using only the sites recorded so far, as it would have to during surgery. Two
classifiers are implemented:

- **SVM-GHMM**: one-vs-rest RBF SVMs score each site, and a Gaussian hidden Markov model, built from the
  labelled training trajectories, decodes the sequence of scores.
- **LSTM_HO**: an LSTM over the sites of a trajectory, with its hyperparameters chosen by a Ray Tune /
  HyperOpt search.

Both are scored with clinically motivated trajectory errors (false positive, entry error, exit error and
missed STN) and with site-wise accuracy, sensitivity and specificity. They are compared with HaGuide, whose
results come from MATLAB.

## Repository layout

```
main.py                         entry point: python main.py --algorithm ...
divide_and_conquer/
    cli.py                      command-line options; runs train -> save -> evaluate
    config.py                   run settings, constants, data locations
    regions.py                  region labels and label transformations
    data.py                     loading the MATLAB features and label spreadsheets, per-trajectory arrays
    features.py                 standardization, spike-waveform PCA, ANOVA feature selection
    pipeline.py                 test-set and cross-validation runs of either algorithm
    results_io.py               the files in a results folder
    lstm/        model.py, training.py, tuning.py (hyperparameter search)
    svm_ghmm/    svm.py, ghmm.py
    evaluation/  error_types.py, performance.py, evaluate.py, figures.py
scripts/
    make_paper_figures.py       evaluate the paper's runs of all algorithms and draw the figures
    concatenate_lstm_train_runs.py   combine per-iteration cluster runs into one results folder
    compare_runs.py             check that two results folders are identical
tests/                          unit tests (python -m unittest)
environment_svm_ghmm.txt        conda environment for SVM-GHMM (explicit spec)
environment_lstm.yml            conda environment for LSTM_HO
matlab/
    feature_extraction/         per-site features from the raw recordings (see its README)
    figures/                    the figures drawn in MATLAB: Figs. 2, 4a (input data) and 6 (see its README)
```

## The pipeline at a glance

| Step | Code | Produces |
| --- | --- | --- |
| 1. Features | `matlab/feature_extraction/`, run four times (training/test set, with/without normalization sites) | `Matlab_features/newVersionFeatures_addedFeats/` |
| 2. HaGuide | not in this repository (the lab's HaGuide implementation) | `Matlab_hmm_results/` |
| 3. Classification and evaluation | `python main.py` (see [Running](#running)) | `results/results_<date>_algorithm_<ALGORITHM>_<test\|train>/` |
| 4. Figures | `scripts/make_paper_figures.py` and `matlab/figures/` (see [Reproducing the paper](#reproducing-the-paper)) | `figures/` |

## Installation

The two algorithms use two conda environments because of version conflicts between Ray Tune and
`hmmlearn`: `hmmlearn` is only in the SVM-GHMM environment, and `ray`/`hyperopt` are only in the LSTM one.

```bash
conda create --name svm-ghmm --file environment_svm_ghmm.txt   # Python 3.12, hmmlearn 0.3.3, scikit-learn 1.5.2, PyTorch 2.3.1 (CPU)
conda env create -f environment_lstm.yml                        # creates LSTMOH: Python 3.10, ray 2.37, hyperopt 0.2.7, PyTorch 2.3.1 (CPU)
```

The environment names do not matter to the code. `environment_svm_ghmm.txt` does not include `seaborn`,
which only the figures need: `conda install -n svm-ghmm seaborn`. Both specs were exported on Windows (win-64).

## Data

The recordings are patient data and are not part of this repository. The code expects the following
layout under a *data root*, which by default is the folder containing this repository (pass `--data_root`
to use another one):

```
<data root>/
├── <this repository>/
├── Matlab_features/
│   ├── newVersionFeatures_addedFeats/
│   │   ├── features_all_regions_2021.mat            SVM-GHMM: training set (2021)
│   │   ├── features_all_regions_test_2021.mat       SVM-GHMM: test set
│   │   └── includeNormalizationSites/               LSTM: the same, including the normalization sites
│   ├── mean_spike_by_region.mat                     for the spike PCA figure
│   └── mean_spike_by_region_normalized.mat
├── SurgeryDatabase_excel_files/
│   ├── SurgeryDatabase_current_2.xlsx               training set labels and metadata
│   └── SurgeryDatabase_testset_2.xlsx               test set labels and metadata
└── Matlab_hmm_results/                              HaGuide results, for the figures
```

With `--is_cluster True` the data root is the home folder and results go to `~/LSTM_for_cluster/results`.

## Running

```bash
conda activate svm-ghmm
python main.py --algorithm SVM-GHMM --is_test_set True   # train on the 2021 set, classify the test set
python main.py --algorithm SVM-GHMM                      # 100 repeats of 5-fold cross-validation

conda activate LSTMOH
python main.py --algorithm LSTM_HO --is_test_set True
python main.py --algorithm LSTM_HO --iteration 7         # one cross-validation repeat (one cluster job)
```

`python main.py --help` lists every option. The main ones:

| Option | Default | Meaning |
| --- | --- | --- |
| `--algorithm` | (required) | `SVM-GHMM` or `LSTM_HO` |
| `--is_test_set` | False | classify the test set, instead of cross-validation |
| `--num_folds` | 5 | cross-validation folds, and inner folds of the LSTM search |
| `--num_iters`, `--iteration` | 100, -1 | cross-validation repeats; `--iteration i` runs only repeat *i* |
| `--num_samples` | 20 | LSTM: trials per inner fold of the search |
| `--eval_method` | f1 | LSTM: score ranking the trials (`f1`, `clinical`, `both`, `both_patient_wise`) |
| `--duplicate_data`, `--random_truncate` | False | LSTM: train on 10 copies of each trajectory, the copies cut to random lengths |
| `--region_continuous_strat` | thal_to_nca | LSTM: how the search scores thalamus predicted below the STN (not used by the evaluation; see below) |
| `--evaluate_only FOLDER` | | evaluate an existing results folder without training |

Boolean options take `True` or `False`.

The LSTM test-set run reported in the paper used
`--is_test_set True --num_folds 3 --duplicate_data True --random_truncate True --eval_method both_patient_wise --region_continuous_strat thal_to_stn`.

### Outputs

Each run creates `results/results_<date>_algorithm_<ALGORITHM>_<test|train>/` containing:

| File | Contents |
| --- | --- |
| `preds_lstm.pth`, `labels_lstm.pth`, `depths_lstm.pth`, `masks_lstm.pth` | predictions, true labels, site depths, padding masks (the `_lstm` suffix is historical; SVM-GHMM uses the same names) |
| `all_test_lstm.pth` | the test trajectories (ids for the test set, positions in the training set for cross-validation) |
| `settings.json` | the run's settings, including the hyperparameters chosen by the LSTM search |
| `metadata.json` | LSTM test set: best configuration of the last inner search fold |
| `svm_scores.pth`, `support_vecs.pth`, `pca_weights.pth` | SVM-GHMM test set: SVM scores, support-vector fractions per trajectory, spike PCA weights |
| `<ALGORITHM>_test_results.mat` | test set: depths, labels, predictions and test indices for MATLAB |

The result files are nested lists saved with `torch.save`, indexed by repeat, then fold, then (for the
LSTM) number of sites seen and batch. Load them with `divide_and_conquer.results_io.load_result`. After
saving, the run is evaluated and the error counts are logged. LSTM_HO cross-validation also writes a
checkpoint folder after each repeat.

Before LSTM predictions are evaluated, each region is made continuous (the gaps in thalamus and STN
predictions are filled), and thalamus predicted below the STN is set to NCA: the `thal_to_nca` strategy.
The evaluation does this whatever `--region_continuous_strat` the search used. The paper's results were
evaluated this way, although its LSTM search used `thal_to_stn`. SVM-GHMM and HaGuide predictions are
evaluated as they are.

## Reproducing the paper

1. **Features.** Run `matlab/feature_extraction/Main_generate_features_for_python_clean.m` once for each
   combination of `isTestSet` and `includeNormalizationSites`, as its README describes.
2. **Classifiers.** In the SVM-GHMM environment run `python main.py --algorithm SVM-GHMM --is_test_set True`
   and `python main.py --algorithm SVM-GHMM` (100 repeats of cross-validation). In the LSTM environment run
   the test set with the paper's flags (see [Running](#running)). The LSTM cross-validation was run as one
   cluster job per repeat (`--iteration 0` to `--iteration 99`), and the repeats were then combined with
   `python scripts/concatenate_lstm_train_runs.py <folder of the repeats> <output folder> --num_iters 100`.
3. **Arrange the results.** Put the runs under `results/Final_results_pre_plots/` with the names
   `scripts/make_paper_figures.py` expects (listed in its docstring). Evaluating the two test-set runs
   writes `LSTM_HO_test_results.mat` and `SVM-GHMM_test_results.mat` into their run folders, where the
   Fig. 6 script reads them.
4. **Figures.** Run `python scripts/make_paper_figures.py` in the SVM-GHMM environment, with `seaborn`
   installed. It evaluates all three algorithms, caches the evaluation in `results_all_algos/` (rerun with
   `--load_saved_results` to only redraw), prints the statistical tests, and saves SVG files to
   `figures/`. Then run the MATLAB scripts in `matlab/figures/`.

Where each figure and table comes from:

| Paper | Code | Output in `figures/` |
| --- | --- | --- |
| Figs. 1, 3 | not included (single-patient illustrations) | |
| Fig. 2 | `matlab/figures/fig2_averaged_nrms_psd/Main_fig2_averaged_nrms_psd.m` | `fig2_rms_psd_All_*.emf` |
| Fig. 4a | `matlab/figures/fig4a_mean_spike_waveforms/MeanSpikeByRegion.m` (input data), then `figures.plot_pca_spikes` | `spike_figure.svg`, `norm_spike_figure.svg` |
| Fig. 4b | `figures.plot_svs_vs_errors` | `box_plot.svg` |
| Fig. 4c | `figures.plot_svm_scores_scatter` | `Fig5_scatter.svg` |
| Fig. 5 | `figures.plot_train_bar` (top), `figures.plot_test_bar` (bottom); the significance tests (training data) are printed | `Fig6_train.svg`, `Fig6_test.svg` |
| Fig. 6 | `matlab/figures/fig6_trajectory_examples/Main_fig6_trajectory_examples.m` | `fig6_trajectory_*.emf` |
| Fig. 7 | `figures.plot_confusion_matrices` | `confusion_matrices.svg` |
| Table III | the accuracy, sensitivity and specificity in the test-set evaluation (`evaluate_results_folder`); no script formats the table | |
| Tables I, II | made in Excel, not by this code | |

`figures` here is `divide_and_conquer/evaluation/figures.py`. The Python file names predate the final
figure numbering. `make_paper_figures.py` also shows two figures that are not in the paper
(per-class error rates and patient-wise accuracy box plots).

## Reproducibility

Runs are deterministic on a given machine and environment: the seeds are fixed, Ray Tune runs in local
mode (trials one after another, in-process), and all numerical libraries run single-threaded. To check
that two runs, or two versions of the code, give the same results:

```bash
python scripts/compare_runs.py results/<run A> results/<run B>
```

This code was checked to give results files identical to those of the code that produced the paper's
results, compared file by file with `compare_runs.py`, for SVM-GHMM test-set and cross-validation runs and
for LSTM_HO test-set and cross-validation runs under several option combinations, including the flags of
the paper's LSTM run. Re-evaluating the paper's runs of all three algorithms gives identical summaries.

Some behaviour looks unintended, but it was kept because it produced the paper's results:

- The LSTM training loss averages over all sites, padding included (`CrossEntropyLoss` already reduces to
  the mean before the mask is applied).
- With random truncation, even the untruncated first copy of the training set loses its final site.
- The evaluation always uses the `thal_to_nca` strategy, whatever `--region_continuous_strat` the search
  used (see Outputs).
- When counting trajectory errors, SVM-GHMM and HaGuide record at most one error type per partial
  prediction (fp, then ee, exe, missed), while the LSTM records each type independently.
- `make_regions_continuous` never changes the last site of a trajectory.
- The SVM is built with `probability=True`, which does not change its scores but adds an unused internal
  calibration.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The GHMM test needs `hmmlearn`, so it only runs in the SVM-GHMM environment.

## Citing

If you use this code, please cite the paper:

> Glowinsky S, Israel ZH, Heymann S, Bergman H. "Divide and Conquer: Automatic Detection of the Thalamus to
> Empower DBS Physiological Navigation to the Subthalamic Region." *IEEE Transactions on Neural Systems and
> Rehabilitation Engineering* 33:2672–2683 (2025). doi:[10.1109/TNSRE.2025.3582777](https://doi.org/10.1109/TNSRE.2025.3582777)

```bibtex
@article{glowinsky2025divide,
  author  = {Glowinsky, Stefanie and Israel, Zvi and Heymann, Sami and Bergman, Hagai},
  title   = {Divide and Conquer: Automatic Detection of the Thalamus to Empower {DBS} Physiological
             Navigation to the Subthalamic Region},
  journal = {IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  volume  = {33},
  pages   = {2672--2683},
  year    = {2025},
  doi     = {10.1109/TNSRE.2025.3582777}
}
```

The code itself is archived on Zenodo. To cite this exact version:

> Glowinsky S. *Divide and Conquer: automatic detection of the thalamus and STN along DBS trajectories*
> (v1.0.0). Zenodo (2026). doi:[10.5281/zenodo.25757925](https://doi.org/10.5281/zenodo.25757925)

The DOI [10.5281/zenodo.25757924](https://doi.org/10.5281/zenodo.25757924) always points to the latest version.

GitHub's "Cite this repository" button gives the paper citation, from [CITATION.cff](CITATION.cff).

## License

This code is released under the GNU General Public License v3.0; see [LICENSE](LICENSE).

(C) Bergman lab, the Hebrew University of Jerusalem, Israel, Copyright 2025
