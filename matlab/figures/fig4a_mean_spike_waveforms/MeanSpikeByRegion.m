%% Mean spike waveform by region: input to Fig. 4a
% Averages the per-site mean spike waveforms of the training set (normalization
% sites excluded) over all sites of each region and saves
%   Matlab_features/mean_spike_by_region.mat             (waveforms in mV)
%   Matlab_features/mean_spike_by_region_normalized.mat  (each spike scaled to a peak of 1)
% figures.plot_pca_spikes (divide_and_conquer/evaluation/figures.py) reads these
% files to draw Fig. 4a.
% Regions: NCA = labels 0 and 4, thalamus = 1, STN = 3 and 5.
%
% The files used for the paper were made with an earlier version of the labels
% (about 50 sites differ between NCA and STN; the thalamus is unchanged).
% Rerunning this script on the published features changes the curves by at
% most 0.9% of their peak, which is not visible at figure size.
clear; clc

%% paths
% dataRoot is the folder that holds this repository and Matlab_features/ (see the repository README)
repoRoot = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
dataRoot = fileparts(repoRoot);
featureFile = fullfile(dataRoot, 'Matlab_features', 'newVersionFeatures_addedFeats', 'features_all_regions_2021.mat');
saveFolder = fullfile(dataRoot, 'Matlab_features');
overwrite = false; % the files used for the paper are in saveFolder

%% average and save
rawFile = fullfile(saveFolder, 'mean_spike_by_region.mat');
normFile = fullfile(saveFolder, 'mean_spike_by_region_normalized.mat');
if ~overwrite && (isfile(rawFile) || isfile(normFile))
    error('%s already holds mean_spike_by_region*.mat. Set overwrite = true to replace them.', saveFolder);
end
features = load(featureFile, 'labels', 'meanSpk', 'normMeanSpk');
saveMeanSpikes(features.labels, features.meanSpk, rawFile);
saveMeanSpikes(features.labels, features.normMeanSpk, normFile);


function saveMeanSpikes(labels, spikes, saveFile)
% mean and 2*SD of the waveforms of each region
    siteLabels = cell2mat(cellfun(@(x) x(:)', labels, 'un', 0));
    siteSpikes = cell2mat(cellfun(@(c) cell2mat(cellfun(@(s) s(:)', c(:), 'un', 0)), spikes(:), 'un', 0));
    ncaSpks = siteSpikes(ismember(siteLabels, [0 4]), :);
    thalSpks = siteSpikes(siteLabels == 1, :);
    stnSpks = siteSpikes(ismember(siteLabels, [3 5]), :);
    s.yNca = mean(ncaSpks, 1, 'omitnan');
    s.yThal = mean(thalSpks, 1, 'omitnan');
    s.yStn = mean(stnSpks, 1, 'omitnan');
    s.ncaInt = 2*std(ncaSpks, 0, 1, 'omitnan');
    s.thalInt = 2*std(thalSpks, 0, 1, 'omitnan');
    s.stnInt = 2*std(stnSpks, 0, 1, 'omitnan');
    save(saveFile, '-struct', 's');
end
