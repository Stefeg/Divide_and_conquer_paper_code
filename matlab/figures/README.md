# MATLAB figure code

MATLAB code for the figures of the paper that are drawn from the recordings, the features or the
classifier results. The other figures and panels are drawn in Python by `scripts/make_paper_figures.py`
(through `divide_and_conquer/evaluation/figures.py`); see the main README for the full list.

| Paper figure | Folder | Main script | Output |
|---|---|---|---|
| Fig. 2: NRMS and PSD averaged over trajectories, STN and thalamus | [`fig2_averaged_nrms_psd/`](fig2_averaged_nrms_psd/) | `Main_fig2_averaged_nrms_psd.m` | `figures/fig2_rms_psd_All_1_200_Hz.emf` (panels a, b), `figures/fig2_rms_psd_All_3_70_Hz.emf` (bottom row = panel c) |
| Fig. 4a: mean spike waveform per region (input data) | [`fig4a_mean_spike_waveforms/`](fig4a_mean_spike_waveforms/) | `MeanSpikeByRegion.m` | `Matlab_features/mean_spike_by_region.mat`, `mean_spike_by_region_normalized.mat`; drawn by `figures.plot_pca_spikes` |
| Fig. 6: example trajectories with true labels and HaGuide, LSTM and SVM-GHMM predictions | [`fig6_trajectory_examples/`](fig6_trajectory_examples/) | `Main_fig6_trajectory_examples.m` | `figures/fig6_trajectory_STN.emf` (a), `figures/fig6_trajectory_PSA.emf` (b) |

Figs. 1 and 3 (single-patient illustrations) are not included.

## Requirements

- MATLAB (tested on R2024a), Signal Processing Toolbox
- Statistics and Machine Learning Toolbox (`nanmean`, `nanstd`, `normpdf`)
- The scripts add `../feature_extraction` to the path where they use its functions.

## Inputs

Paths are relative to the repository (`<repo>`) and to the folder that holds it (`<repo>/..`), as
for the Python code. Nothing needs to be edited if the data are laid out like this:

```
<repo>/..
├── Matlab_features/
│   ├── newVersionFeatures_addedFeats/                     <- Fig. 2 (includeNormalizationSites/), Fig. 4a
│   └── mean_spike_by_region*.mat                          <- written by Fig. 4a, read by make_paper_figures.py
├── Matlab_hmm_results/all_mat_results_hmm_test_2021.mat   <- HaGuide results, Fig. 6 (see below)
└── SurgeryDatabase_excel_files/                           <- Fig. 2 (current_2), Fig. 6 (testset_2)
<repo>/results/Final_results_pre_plots/
    results_2025-02-25_20-10-16_algorithm_LSTM_HO_test/LSTM_HO_test_results.mat   <- Fig. 6
    results_SVM-GHMM_test/SVM-GHMM_test_results.mat                               <- Fig. 6
```

The two `.mat` files are written into the paper's test-set run folders when the runs are evaluated
(`scripts/make_paper_figures.py` evaluates both). Fig. 6 reads them there, so a later run cannot
replace them.

Fig. 6 also reads the raw recordings of its two trajectories. It finds them through the test-set
database (`Folder` column, `MatFiles/` subfolder), using each trajectory's 0-based index in the test
set as it appears in the Python results.

**HaGuide results.** The HaGuide predictions used in the paper (Fig. 6 and the comparisons made in
Python) were produced outside this repository, with the lab's implementation of the HaGuide HMM.
That code is not included, so these results can be read but not regenerated from this repository.

Figures are written to `<repo>/figures/`, which is not tracked by git.

## Notes on matching the published figures

- **Fig. 2** uses an earlier RMS normalization ceiling (0.0034433190276515271) than the classifier
  features (0.0035537747626142135), and NRMS capped at 5. With these values the NRMS reproduces the
  figure's original input exactly. Panel (c) is 3–70 Hz; each PSD is renormalized to percent of the
  total power within the plotted range, so the range changes the colors and the colorbar.
- **Fig. 4a** was drawn from files made with an earlier version of the labels (about 50 sites
  differ between NCA and STN). Rerunning `MeanSpikeByRegion.m` on the published features changes
  the curves by at most 0.9% of their peak. The script will not overwrite existing files unless you
  set `overwrite = true`.
- **Fig. 6** uses a 500–2000 Hz bandpass for its NRMS and PSD and no ceiling on the RMS
  normalization value. The PSD is smoothed across depth and shown in dB, so the colorbar labels are
  converted back to percent of total power.

Figs. 4b and 4c are drawn in Python (`figures.plot_svs_vs_errors`, `figures.plot_svm_scores_scatter`):

- **Fig. 4b** uses the support vectors of the SVM trained on the 200 training trajectories, grouped
  by HaGuide's errors on those trajectories (7 false positives, 3 entry errors, 6 exit errors, 3 false
  negatives, the same as in Fig. 5). The No error, False positive and False negative boxes match the
  published panel; the Entry and Exit error boxes differ slightly (they hold only 3 and 6
  trajectories), and trajectories where HaGuide erred still have the higher fraction of support
  vectors.
- **Fig. 4c** plots the SVM decision values of the test-set sites (14,946 sites in 206
  trajectories), as in the published panel. The published caption says "training data".

Checked against the published figures: Fig. 2 (all three rows, 159 STN and 124 thalamus
trajectories, as in the caption), Fig. 4a and Fig. 6 (labels, predictions, NRMS and PSD identical
to the output of the code used for the paper).
