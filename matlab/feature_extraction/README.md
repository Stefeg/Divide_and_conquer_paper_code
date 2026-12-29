# MATLAB feature extraction

Extracts per-site features from microelectrode recordings (MER) made during DBS surgery.
These are the features used by the SVM-GHMM and LSTM classifiers in:

> Glowinsky S, Israel ZH, Heymann S, Bergman H. "Divide and Conquer: Automatic Detection of the
> Thalamus to Empower DBS Physiological Navigation to the Subthalamic Region."
> *IEEE Trans. Neural Syst. Rehabil. Eng.* 33:2672–2683 (2025). doi:10.1109/TNSRE.2025.3582777

The recordings and the surgery databases contain patient data and are not distributed.

## Requirements

- MATLAB (tested on R2024a)
- Signal Processing Toolbox (`butter`, `filtfilt`, `pwelch`, `findpeaks`, `zerocrossrate`; R2021b or later)
- Statistics and Machine Learning Toolbox (`trimmean`)
- To convert raw `.mpx` recordings: the AlphaOmega converter `mapfile.exe` (Windows), which
  `convertMPXtoMat.m` calls from its default install location
  `C:\Program Files (x86)\AlphaOmega\Converter\`; edit `executableFullPath` there if it is
  installed elsewhere. `DataTypes.m` lists the channel IDs to convert. If the recordings are already
  converted to `.mat`, set `convertMpxFiles = false`.

## Usage

1. `dataRoot` defaults to the folder that holds this repository, as for the Python code; change it
   at the top of `Main_generate_features_for_python_clean.m` if the data are elsewhere.
2. Run it four times, once for each combination of `isTestSet` and `includeNormalizationSites`.
   SVM-GHMM reads the features without the normalization sites, and the LSTM reads the version
   that keeps them:

| `isTestSet` | `includeNormalizationSites` | output, under `dataRoot/Matlab_features/newVersionFeatures_addedFeats/` | used by |
|---|---|---|---|
| `false` | `0` | `features_all_regions_2021.mat` | SVM-GHMM |
| `true` | `0` | `features_all_regions_test_2021.mat` | SVM-GHMM |
| `false` | `1` | `includeNormalizationSites/features_all_regions_2021.mat` | LSTM |
| `true` | `1` | `includeNormalizationSites/features_all_regions_test_2021.mat` | LSTM |

The script will not overwrite an existing file unless you set `overwrite = true`.

## Expected data layout

```
dataRoot/
└── SurgeryDatabase_excel_files/
    ├── SurgeryDatabase_current_2.xlsx   training-set trajectories
    ├── SurgeryDatabase_testset_2.xlsx   test-set trajectories
    └── SurgeriesForMaxNormValue.xlsx    control set (only needed to recompute the RMS ceiling)
```

Each row of a database spreadsheet is one trajectory. Columns used:

| column | content |
|---|---|
| `Folder` | trajectory folder. Its `MatFiles/` subfolder holds the recordings |
| `Electrode position` | `E<n>(<position>)`: electrode number and its position in the Ben-gun |
| `surgeryDate` | rows without a date are excluded |
| `Diagnosis`, `Target` | copied to the output |
| `EphysThalamusStart`, `EphysThalamusEnd` | thalamus borders (depth) |
| `EphysSTNStart`, `EphysSTNEnd` | STN borders |
| `EphysStnScratchingStart`, `EphysStnScratchingEnd` | borders (depth) of the "scratching" sites: outside the STN but close to it, either just before entering it or passing near it |

Recording files in `MatFiles/` keep their original names, e.g. `RT1D-1.462F0001.mat`: hemisphere
`LT`/`RT`, depth after `D`, file number after `F`. Files at the same depth are concatenated,
files containing `MF` (moving electrode) are skipped, and recordings shorter than 1 s are dropped.
Each file holds `CRAW_0<n>` with `_KHz`, `_BitResolution` and `_Gain`.

## Processing

| step | file |
|---|---|
| load the database | `LoadDatabase.m` |
| `.mpx` → `.mat` | `ConvertDatabaseFromMpx.m`, `convertMPXtoMat.m`, `DataTypes.m` |
| load and concatenate recordings, convert to mV | `ExtractRawData.m`, `getFileInfo.m`, `getDepth.m` |
| filter: 500–2000 Hz (RMS/PSD) and 300–6000 Hz (spikes), 2nd-order Butterworth, `filtfilt` | `PreprocessData.m` |
| RMS, NRMS | `GetRmsClean.m` |
| PSD, 1–200 Hz, 50 Hz harmonics removed | `GetPsdClean.m`, `naninterp.m` |
| spike waveform and spike-train features | `GetSpikeFeaturesClean.m` |
| signal descriptors | `GetAdditionalFeatures.m` |
| RMS normalization ceiling | `GetMaxNormValue.m` |

The first 10 sites of each trajectory set the normalization values. With
`includeNormalizationSites = 0` they are then removed from the output.

**RMS normalization ceiling.** NRMS divides by the median RMS of the first 10 sites, but never by
more than a ceiling. Without the ceiling, a trajectory that reaches active tissue early would be
normalized by that activity. The ceiling is mean + 3 SD of bootstrapped medians from a control set
of surgeries. The script uses the value behind the published features (0.0035537747626142135).
Set `recomputeRmsCeiling = true` to derive it again with `GetMaxNormValue.m`. That needs an
`RMS_results.mat` file for each control surgery.

## Output

A struct saved with `save -struct`. Most fields are 1 × nTrajectories cell arrays with one
value per site:

- **metadata**: `labels`, `traj` (zero-based trajectory index), `depths`, `diagnosis`, `target`
- **RMS/PSD**: `rms`, `nrms`, `psd` (one spectrum per site), `f` (frequencies, shared)
- **spikes**: `overallSpikeRate`, `meanSpk`, `amplitude`, `width`, `p2pTime`,
  `spikeAmplitudeDifferential`, `sdPeakTimes` (coefficient of variation of the ISI),
  `modifiedBurstIndex`, `pauseIndex`, `pauseRatio`, `trimmedAmplitudes_80`, plus `normMeanSpk`,
  `normAmplitude`, `normWidth` and `normp2pTime` (each spike scaled to a peak of 1)
- **signal descriptors**: `meanCurveLength`, `meanNumPeaks`, `meanNonlinearEnergy`, `meanSumDiffs`,
  `zeroCrossings`, `areaAboveThreshold`. Each also has a `norm…` version, divided by its median
  over the normalization sites.

Labels: `0` before the STN (not thalamus), `1` thalamus, `3` STN, `4` after the STN, `5` STN entry.

## Known quirks

These are kept so that the published features are reproduced exactly. Each one is also commented
in `GetSpikeFeaturesClean.m`.

- `width` is the width of the last detected spike at a site, not the mean over its spikes.
- `spikeAmplitudeDifferential` indexes the spike matrix linearly. It is therefore the mean absolute
  difference between consecutive spikes at each sample, not between their peak amplitudes.
- `p2pTime` measures to one sample past the trough, so it is longer by 1/fs (about 0.023 ms).

## Reproducibility check

On the first three test-set trajectories, in MATLAB R2024a, this code gives output identical to
the code originally used for the paper in all 36 fields. With `includeNormalizationSites` set to
both 0 and 1, it matches the published feature files to within floating-point rounding (largest
relative difference 2e-12, in `meanSumDiffs`).
