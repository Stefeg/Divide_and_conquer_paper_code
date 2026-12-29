%% Fig. 2: interpolated and averaged NRMS and PSD across trajectories
% STN (left) and thalamus (right), depth normalized by the length of the region
% (entry = 0, exit = 1). Training set, normalization sites included.
% One figure per frequency range: NRMS and PSD 1-200 Hz (Fig. 2a, 2b) and
% PSD 3-70 Hz (Fig. 2c).
clear; clc

%% paths
% dataRoot is the folder that holds this repository, Matlab_features/ and
% SurgeryDatabase_excel_files/ (see the repository README)
repoRoot = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
dataRoot = fileparts(repoRoot);
featureFile = fullfile(dataRoot, 'Matlab_features', 'newVersionFeatures_addedFeats', ...
    'includeNormalizationSites', 'features_all_regions_2021.mat');
databaseFile = fullfile(dataRoot, 'SurgeryDatabase_excel_files', 'SurgeryDatabase_current_2.xlsx');
outputFolder = fullfile(repoRoot, 'figures');

%% settings
% NRMS for this figure was computed with an earlier RMS normalization ceiling
% than the classifier features (0.0035537747626142135), and capped at 5. With
% these two values the NRMS below reproduces the published figure's input
% exactly (largest relative difference 8e-16).
fig2RmsCeiling = 0.0034433190276515271;
nrmsCap = 5;
sitesForNormalization = 1:10;
frequencyRanges = {[1 200], [3 70]}; % PSD renormalized to % of total power within each range
targets = {'All'}; % 'STN' and 'PSA' plot only trajectories targeting that region

%% load
features = load(featureFile, 'rms', 'psd', 'labels', 'depths', 'traj', 'f');
features.nrms = cellfun(@(r) min(r / min(median(r(sitesForNormalization)), fig2RmsCeiling), nrmsCap), ...
    features.rms, 'un', 0);
database = readtable(databaseFile);
database = database(~isnat(database.surgeryDate), :); % the rows the features were extracted from
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

%% average and plot
for r = 1:numel(frequencyRanges)
    avg = GetAveragedRmsPsd(features, database, frequencyRanges{r});
    fprintf('%d-%d Hz: trajectories with STN %d, with thalamus %d\n', frequencyRanges{r}, ...
        size(avg.interpRmsStn, 1), size(avg.interpRmsThal, 1));
    for t = 1:numel(targets)
        [stnIdx, thalIdx] = selectTarget(avg, targets{t});
        figure('units', 'normalized', 'outerposition', [0 0 1 1]);
        PlotPsdRms(avg.f, avg.requiredDepths, avg.requiredDepths, ...
            nanmean(avg.interpRmsStn(stnIdx, :)), nanmean(avg.interpRmsThal(thalIdx, :)), ...
            nanmean(avg.interpPsdStn(:, :, stnIdx), 3), nanmean(avg.interpPsdThal(:, :, thalIdx), 3), ...
            nanstd(avg.interpRmsStn(stnIdx, :)), nanstd(avg.interpRmsThal(thalIdx, :)), ...
            fullfile(outputFolder, sprintf('fig2_rms_psd_%s_%d_%d_Hz.emf', targets{t}, frequencyRanges{r})));
    end
end


function [stnIdx, thalIdx] = selectTarget(avg, target)
    switch target
        case 'All'
            stnIdx = 1:size(avg.interpRmsStn, 1);
            thalIdx = 1:size(avg.interpRmsThal, 1);
        case 'STN'
            stnIdx = avg.stnStnIndices;
            thalIdx = avg.thalStnIndices;
        case 'PSA'
            stnIdx = avg.stnPsaIndices;
            thalIdx = avg.thalPsaIndices;
    end
end
