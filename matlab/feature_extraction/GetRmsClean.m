function [nrms, rmsValues, normValue] = ...
    GetRmsClean(dataStruct,settings)
%GETRMSCLEAN Calculate RMS and normalized RMS (NRMS) for every site in a trajectory.
%   NRMS = RMS / min(median RMS of the normalization sites, maxRmsNormalizationValue).
%   The ceiling stops a trajectory that starts in active tissue from being
%   normalized by that activity.

    rmsValues = getRms(dataStruct);
    [nrms, normValue] = getNrmsValues(rmsValues, settings);
end

function [nrms, normalizationValue] = getNrmsValues(rmsValues, settings)
    rmsForNorm = rmsValues(settings.sitesForNormalization);
    normalizationValue = median(rmsForNorm);
    normalizationValue = min(settings.maxRmsNormalizationValue, normalizationValue);
    nrms = rmsValues / normalizationValue;
end

function rmsValues = getRms(dataStruct)
    rmsValues = cellfun(@rms, dataStruct.data);
end
