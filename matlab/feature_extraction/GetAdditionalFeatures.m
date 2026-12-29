function [features, normFeatures] = GetAdditionalFeatures(dataStruct, normValue, settings)
%GETADDITIONALFEATURES Spike-independent signal descriptors for every site.
%   Curve length, peak count, nonlinear energy, sum of differences and
%   zero-crossing rate follow:
%   Wong S, Baltuch GH, Jaggi JL, Danish SF. "Functional localization and
%   visualization of the subthalamic nucleus from microelectrode recordings
%   acquired during DBS surgery with unsupervised machine learning."
%   J Neural Eng 6(2):026006 (2009). doi:10.1088/1741-2560/6/2/026006
%
%   areaAboveThreshold is the mean amount by which the inverted signal exceeds
%   threshold * normValue (the trajectory's RMS normalization value).
%   Each feature is also returned divided by its median over the
%   normalization sites (normFeatures, prefixed "norm").

    numSites = length(dataStruct.data);
    [meanSumDiffs, meanCurveLength, meanNumPeaks, meanNonlinearEnergy,...
        zerocrossings, areaAboveThreshold] = deal(zeros(1, numSites));
    for i = 1:numSites % for each site
        thisData = dataStruct.data{i};
        lendata = length(thisData);
        meanSumDiffs(i) = sum(diff(thisData)) / lendata;
        meanCurveLength(i) = sum(abs(diff(thisData))) / lendata;
        meanNumPeaks(i) = length(findpeaks(thisData)) / lendata;
        squaredData = thisData.^2;
        meanNonlinearEnergy(i) = 1/(lendata-2)*sum((squaredData(2:end - 1) - thisData(1:end-2).*thisData(3:end)));
        zerocrossings(i) = zerocrossrate(thisData);
        areaAboveThreshold(i) = getAreaAboveThreshold(normValue, settings.threshold, thisData);
    end

    features = struct('meanSumDiffs', meanSumDiffs, 'meanCurveLength', ...
        meanCurveLength, 'meanNumPeaks', meanNumPeaks, 'meanNonlinearEnergy',...
        meanNonlinearEnergy, 'zeroCrossings', zerocrossings, 'areaAboveThreshold', areaAboveThreshold);
    normFeatures = getNormFeatureStruct(features, settings.sitesForNormalization);
end

function normFeatures = getNormFeatureStruct(features, sitesForNorm)
    normFeaturesTemp = structfun(@(x) getNormFeature(x, sitesForNorm), features, 'un', 0);
    fields = fieldnames(normFeaturesTemp);
    for i = 1:length(fields)
        oldFieldName = fields{i};
        newFieldName = ['norm', [upper(oldFieldName(1)), oldFieldName(2:end)]]; % add "norm" prefix
        normFeatures.(newFieldName) = normFeaturesTemp.(oldFieldName);
    end
end

function normFeature = getNormFeature(feature, sitesForNorm)
    normFeature = feature ./ median(feature(sitesForNorm));
end

function areaAboveThreshold = getAreaAboveThreshold(normValue, threshold, data)
    data = -data;
    absThreshold = normValue * threshold;
    s = sum(data(data > absThreshold) - absThreshold);
    areaAboveThreshold = s / length(data);
end
