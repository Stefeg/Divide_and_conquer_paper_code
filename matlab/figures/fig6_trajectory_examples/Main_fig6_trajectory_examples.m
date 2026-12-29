%% Fig. 6: example test-set trajectories with true labels and predictions
% (a) STN target (PD), (b) PSA target (ET). Top: true labels and the HaGuide,
% LSTM and SVM-GHMM predictions; middle: NRMS; bottom: PSD. The left column
% stops at an earlier depth and shows the predictions made from the sites
% recorded up to that depth; the right column shows the whole trajectory.
%
% Inputs (see matlab/figures/README.md):
%   - the recordings of the two trajectories (.mat, converted from .mpx),
%     found through the test-set database
%   - <ALGORITHM>_test_results.mat in the paper's LSTM_HO and SVM-GHMM test-set
%     run folders under results/Final_results_pre_plots/ (the names that
%     scripts/make_paper_figures.py expects), written when the runs are evaluated
%   - Matlab_hmm_results/all_mat_results_hmm_test_2021.mat, the HaGuide
%     results (produced outside this repository)
clear; clc

%% paths
figureFolder = fileparts(mfilename('fullpath'));
matlabFolder = fileparts(fileparts(figureFolder));
addpath(fullfile(matlabFolder, 'feature_extraction')); % GetRmsClean, GetPsdClean, LoadDatabase, getFileInfo, getDepth, naninterp
repoRoot = fileparts(matlabFolder);
dataRoot = fileparts(repoRoot); % holds this repository, SurgeryDatabase_excel_files/ and Matlab_hmm_results/
databaseFolder = fullfile(dataRoot, 'SurgeryDatabase_excel_files');
haguideFile = fullfile(dataRoot, 'Matlab_hmm_results', 'all_mat_results_hmm_test_2021.mat');
resultsFolder = fullfile(repoRoot, 'results', 'Final_results_pre_plots');
lstmResultsFile = fullfile(resultsFolder, 'results_2025-02-25_20-10-16_algorithm_LSTM_HO_test', 'LSTM_HO_test_results.mat');
svmGhmmResultsFile = fullfile(resultsFolder, 'results_SVM-GHMM_test', 'SVM-GHMM_test_results.mat');
outputFolder = fullfile(repoRoot, 'figures');

%% examples
% trajIdx: 0-based index of the trajectory in the test set, as in the Python
%   results (row trajIdx+1 of the test-set trajectories with a surgery date)
% electrode: position of the electrode among those recorded in the trajectory
% untilDepths: last depth (mm) of each column of the figure
examples = struct( ...
    'target',      {'STN',           'PSA'}, ...
    'trajIdx',     {67,              110}, ...
    'electrode',   {1,               2}, ...
    'untilDepths', {[5.742, -1.073], [3.206, 0]});

%% rms/psd settings
% This figure uses a 500-2000 Hz bandpass and no ceiling on the RMS normalization value.
settings = struct( ...
    'minTime', 1, ...                    % s, shorter recordings are dropped
    'psdFreqResolution', 1, ...          % Hz
    'freqsForPower', [1, 200], ...       % Hz
    'electricNoiseBuffer', 1, ...        % Hz around the 50 Hz harmonics that is removed
    'filterCutoffsRmsPsd', [500, 2000], ...
    'filterOrderRmsPsd', 2, ...
    'sampleRate', 44000, ...
    'sitesForNormalization', 1:10, ...
    'maxRmsNormalizationValue', inf);
labelNames = {'True labels', 'HaGuide', 'LSTM', 'SVM-GHMM'};

%% load results
database = LoadDatabase(true, databaseFolder);
database = database(~isnat(database.surgeryDate), :); % the test-set trajectories, in the order used by Python
results.haguide = load(haguideFile, 'all_pred_m', 'all_true_states_m');
results.lstm = load(lstmResultsFile, 'preds');
results.svmGhmm = load(svmGhmmResultsFile, 'preds');
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

%% plot each example
for e = 1:numel(examples)
    trajFolder = fullfile(database.Folder{examples(e).trajIdx + 1}, 'MatFiles');
    ex = GetTrajectoryExample(trajFolder, examples(e), settings, results);
    PlotTrajectoryExample(ex.nrms, ex.psd, ex.f, ex.depths, ex.labels, ...
        max(settings.sitesForNormalization), labelNames, ...
        fullfile(outputFolder, sprintf('fig6_trajectory_%s.emf', examples(e).target)));
end
