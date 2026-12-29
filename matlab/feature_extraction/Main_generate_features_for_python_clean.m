%% Generate per-site MER features for the SVM-GHMM and LSTM classifiers
% Glowinsky S, Israel ZH, Heymann S, Bergman H. "Divide and Conquer: Automatic
% Detection of the Thalamus to Empower DBS Physiological Navigation to the
% Subthalamic Region." IEEE TNSRE 33:2672-2683 (2025). doi:10.1109/TNSRE.2025.3582777
%
% Run four times, for each combination of isTestSet and includeNormalizationSites.
% See README.md for the expected folder layout.
clear; clc

%% paths
% dataRoot must contain SurgeryDatabase_excel_files/. Features are written to
% dataRoot/Matlab_features/newVersionFeatures_addedFeats/, where the Python code reads them.
% By default dataRoot is the folder that holds this repository, as for the Python code.
repoRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataRoot = fileparts(repoRoot);
databaseFolder = fullfile(dataRoot, 'SurgeryDatabase_excel_files');
fileForNormalization = fullfile(databaseFolder, 'SurgeriesForMaxNormValue.xlsx'); % trajectories used to set the RMS normalization ceiling
savePath = fullfile(dataRoot, 'Matlab_features', 'newVersionFeatures_addedFeats');
overwrite = false; % set to true to replace an existing feature file

%% database settings
isTestSet = false; % true: test set, false: training set
includeNormalizationSites = 0; % 1 keeps the sites used for RMS normalization in the output
onlyFirstSecond = 0; % 1 uses only the first second of each recording
convertMpxFiles = true; % false skips .mpx -> .mat conversion (needs the vendor converter; see README)

%% rms/psd settings
sitesForNormalization = 1:10; % sites at the start of each trajectory used for RMS normalization
minTime = 1; % recordings shorter than this (s) are skipped
psdFreqResolution = 1; % Hz
freqsForPower = [1, 200]; % Hz
electricNoiseBuffer = 1; % remove frequencies within this range (Hz) of 50 Hz mains noise and its harmonics
% Ceiling on each trajectory's RMS normalization value. The default is the value
% used for the published features. Recomputing it with GetMaxNormValue needs
% RMS_results.mat for each control surgery listed in SurgeriesForMaxNormValue.xlsx.
recomputeRmsCeiling = false;
if recomputeRmsCeiling
    maxRmsNormalizationValue = GetMaxNormValue(fileForNormalization, sitesForNormalization); %#ok<UNRCH>
else
    maxRmsNormalizationValue = 0.0035537747626142135;
end
filterCutoffsRmsPsd = [500, 2000]; % Hz
filterOrderRmsPsd = 2;
sampleRate = 44000; % Hz

%% spike settings
preSpikeTime = 0.0005; % s
postSpikeTime = 0.001; % s
threshold = 3; % spike detection threshold, in multiples of RMS
maxSpkAmplitude = 0.25; % mV, larger events are rejected as artefacts
filterCutoffsSpike = [300 6000]; % Hz
filterOrderSpike = 2;

%% make settings struct
settings = struct("minTime", minTime, "psdFreqResolution", psdFreqResolution,...
    "freqsForPower", freqsForPower, "electricNoiseBuffer", electricNoiseBuffer, ...
    'maxRmsNormalizationValue', maxRmsNormalizationValue, ...
    "preSpikeTime", preSpikeTime, "postSpikeTime", postSpikeTime, ...
    "threshold", threshold, "maxSpkAmplitude", maxSpkAmplitude, ...
    "filterCutoffsRmsPsd", filterCutoffsRmsPsd, "filterOrderRmsPsd", filterOrderRmsPsd, ...
    "filterCutoffsSpike", filterCutoffsSpike, "filterOrderSpike", ...
    filterOrderSpike, "sampleRate", sampleRate, "sitesForNormalization", ...
    sitesForNormalization, "includeNormalizationSites", includeNormalizationSites, 'onlyFirstSecond', onlyFirstSecond);

%% set save folder/filename
if includeNormalizationSites
    savePath = fullfile(savePath, 'includeNormalizationSites'); %#ok<UNRCH> set by includeNormalizationSites above
end
filename = getSaveFilename(isTestSet, onlyFirstSecond);
if isfile(fullfile(savePath, filename)) && ~overwrite
    error('%s already exists. Set overwrite = true to replace it.', fullfile(savePath, filename));
end
if ~exist(savePath, 'dir')
    mkdir(savePath);
end

%% load database
database = LoadDatabase(isTestSet, databaseFolder);

%% preprocess data
if convertMpxFiles
    ConvertDatabaseFromMpx(database); % convert native .mpx recordings to .mat
end
goodTrajectories = getGoodTrajectories(database); % ignores trajectories excluded from the data set

%% extract features
[features] = PreprocessData(goodTrajectories, settings);

save(fullfile(savePath, filename), '-struct', 'features');


function goodTrajectories = getGoodTrajectories(database) % trajectories with a valid surgery date are included in the data set
    goodTrajectories = database(find(~isnat(database.surgeryDate)), :);
end

function filename = getSaveFilename(isTestSet, onlyFirstSecond)
    if isTestSet
        if onlyFirstSecond
            filename = 'first_second_features_all_regions_test_2021.mat';
        else
            filename = 'features_all_regions_test_2021.mat';
        end
    else
        if onlyFirstSecond
            filename = 'first_second_features_all_regions_2021.mat';
        else
            filename = 'features_all_regions_2021.mat';
        end
    end
end
