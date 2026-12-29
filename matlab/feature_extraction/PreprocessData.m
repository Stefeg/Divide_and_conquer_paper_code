function [featureStruct] = PreprocessData(database, settings)
%PREPROCESSDATA Load, filter and extract features for every trajectory in database.
%   Each trajectory is filtered twice: 500-2000 Hz for RMS/PSD features and
%   300-6000 Hz for spike and signal-descriptor features. Every per-site output
%   is a 1 x numTrajectories cell array with one entry per site.
%
%   Labels: 0 = before STN (not thalamus), 1 = thalamus, 3 = STN,
%           4 = after STN, 5 = "scratching" (outside the STN but close to it:
%           about to enter it, or passing near it).

    %% initialize
    numTrajectories = height(database);
    featureStruct = preallocateFeatureStruct(numTrajectories);
    [b_spk, a_spk] = initializeFilter(settings.filterCutoffsSpike, settings.sampleRate, settings.filterOrderSpike);
    [b_rms_psd, a_rms_psd] = initializeFilter(settings.filterCutoffsRmsPsd, settings.sampleRate, settings.filterOrderRmsPsd);

    for trajIdx = 1:height(database)
        disp("traj " + num2str(trajIdx));
        tic;

        %% prepare datastructs carrying all data in trajectory
        dataStruct_spikes = prepareDataStructsInTraj(b_spk, a_spk, database, trajIdx, settings.minTime, settings.onlyFirstSecond);
        dataStruct_rms_psd = prepareDataStructsInTraj(b_rms_psd, a_rms_psd, database, trajIdx, settings.minTime, settings.onlyFirstSecond);

        %% labels & metadata
        featureStruct.labels{trajIdx} = assignLabels(database, trajIdx, dataStruct_rms_psd);
        featureStruct.diagnosis{trajIdx} = database.Diagnosis(trajIdx); % one value per trajectory
        featureStruct.target{trajIdx} = database.Target(trajIdx); % one value per trajectory
        featureStruct.traj{trajIdx} = repmat(trajIdx, 1, length(featureStruct.labels{trajIdx})) - 1; % zero-based trajectory index for Python
        featureStruct.depths{trajIdx} = dataStruct_rms_psd.depth;

        %% rms
        [featureStruct.nrms{trajIdx}, featureStruct.rms{trajIdx}, normValue] = GetRmsClean(...
            dataStruct_rms_psd, settings);

        %% psd
        [featureStruct.psd{trajIdx}, featureStruct.f] = GetPsdClean(dataStruct_rms_psd, settings); % f is the same for all sites

        %% spike features
        [spikeFeatures, normSpikeFeatures] = GetSpikeFeaturesClean(dataStruct_spikes,...
             settings);

        %% signal-descriptor features
        [additFeatures, normAdditFeatures]...
            = GetAdditionalFeatures(dataStruct_spikes, normValue, settings);
        structsToAdd = {spikeFeatures, normSpikeFeatures, additFeatures, normAdditFeatures};
        featureStruct = combineAllStructs(featureStruct, structsToAdd, trajIdx);
        toc;
    end
    featureStruct = structfun(@(x) unwrapNestedCell(x), featureStruct, 'un', 0);
    if ~settings.includeNormalizationSites
        featureStruct = removeNormalizationSites(featureStruct, max(settings.sitesForNormalization));
    end
end

function featureStruct = removeNormalizationSites(featureStruct, numSitesForNorm)
    f = fieldnames(featureStruct);
    for i = 1:length(f)
        fname = f{i};
        if isPerSiteFeature(featureStruct.(fname), numSitesForNorm)
            featureStruct.(fname) = cellfun(@(x) x(numSitesForNorm+1:end), featureStruct.(fname), 'un', 0);
        end
    end
end

function tf = isPerSiteFeature(feat, numSitesForNorm)
    if ~iscell(feat)
        tf = false;
    else
        tf = length(feat{1}) > numSitesForNorm;
    end
end

function featureStruct = combineAllStructs(featureStruct, structsToAdd, trajIdx)
    for i = 1:length(structsToAdd)
        featureStruct = combineStructs(featureStruct, structsToAdd{i}, trajIdx);
    end
end

function featureStruct = combineStructs(featureStruct, structToAdd, trajIdx)
    fnames = fieldnames(structToAdd);
    for i = 1:length(fnames)
        fieldName = fnames{i};
        featureStruct.(fieldName){trajIdx} = structToAdd.(fieldName);
    end
end

function unwrappedFeature = unwrapNestedCell(feature)
    % unwrap while feature is a cell array with only one element
    while iscell(feature) && numel(feature) == 1
        feature = feature{1};
    end
    unwrappedFeature = feature;
end

function [b,a] = SetFilter(cutoffs, Nyq, order)
    [b,a] = butter(order, cutoffs/Nyq, 'bandpass');
end

function dataStruct = getDataStruct(database, trajIdx, onlyFirstSecond)
    thisTraj = database(trajIdx, :);
    thisFolder = fullfile(cell2mat(thisTraj.Folder), 'MatFiles');
    files = dir(thisFolder);
    dataStruct = ExtractRawData(files, thisTraj, onlyFirstSecond);
end

function [b, a] = initializeFilter(cutoffs, fs, order)
    Nyq = fs/2;
    [b, a] = SetFilter(cutoffs, Nyq, order); % same filter for all data
end

function dataStruct = filterAllSites(b, a, dataStruct)
    for siteIdx = 1:length(dataStruct.data)
        dataStruct.data{siteIdx} = filtfilt(b, a, dataStruct.data{siteIdx});
    end
end

function dataStruct = sortDatastructByDepth(dataStruct)
    [dataStruct.depth, orderDescend] = sort(dataStruct.depth, 'descend');
    dataStruct.data = dataStruct.data(orderDescend);
end

function dataStruct = prepareDataStructsInTraj(b, a, database, trajIdx, minTime, onlyFirstSecond)
    dataStruct = getDataStruct(database, trajIdx, onlyFirstSecond);
    dataStruct = filterAllSites(b, a, dataStruct);
    dataStruct = sortDatastructByDepth(dataStruct);
    dataStruct = removeShortRecordings(dataStruct, minTime);
end

function labels = assignLabels(database, trajIdx, dataStruct)
    labels = zeros(1, length(dataStruct.depth));
    indicesInThal = getIndicesInRegion(database, dataStruct, trajIdx, "Thalamus");
    indicesInStn = getIndicesInRegion(database, dataStruct, trajIdx, "STN");
    indicesScratching = getIndicesInRegion(database, dataStruct, trajIdx, "StnScratching");
    labels(indicesInThal) = 1;
    labels(indicesInStn) = 3;
    labels(max(indicesInStn)+1:end) = 4;
    labels(indicesScratching) = 5;
end

function indices = getIndicesInRegion(database, dataStruct, trajIdx, regionStr)
    startDepth = database.(strcat('Ephys', regionStr, 'Start'))(trajIdx);
    endDepth = database.(strcat('Ephys', regionStr, 'End'))(trajIdx);
    if iscell(startDepth)
        startDepth = str2num(cell2mat(startDepth));
    end
    if iscell(endDepth)
        endDepth = str2num(cell2mat(endDepth));
    end
    if ~strcmpi(startDepth, 'NA') && ~isempty(startDepth) && ~isempty(endDepth)
        indices = find(dataStruct.depth >= endDepth & dataStruct.depth <= startDepth);
    else
        indices = [];
    end
end

function [dataStruct, longEnoughIdx] = removeShortRecordings(dataStruct, minTime)
    dataLen = cellfun(@length, dataStruct.data);
    longEnoughIdx = find(dataLen >= dataStruct.sampleRate(1)*minTime);
    ePos = dataStruct.ePos;
    dataStruct = rmfield(dataStruct, 'ePos');
    dataStruct = structfun(@(x) x(longEnoughIdx), dataStruct, 'un', 0);
    dataStruct.ePos = ePos;
end

function featureStruct = preallocateFeatureStruct(numTrajs)
    emptyData = cell(1, numTrajs);
    allFeatures = {'diagnosis', 'target', 'traj', 'nrms', 'rms', 'psd', ...
        'overallSpikeRate', 'meanSpk', 'amplitude', 'width', 'p2pTime',...
        'meanCurveLength', 'spikeAmplitudeDifferential'...
        'sdPeakTimes', 'normMeanSpk', 'normAmplitude', 'normWidth',...
        'normp2pTime', 'meanNumPeaks', 'meanNonlinearEnergy','normMeanCurveLength', ...
        'normMeanNumPeaks', 'normMeanNonlinearEnergy', 'areaAboveThreshold', ...
        'meanSumDiffs', 'normMeanSumDiffs', 'labels'};
    for i = 1:length(allFeatures)
        featureStruct.(allFeatures{i}) = emptyData;
    end
end
