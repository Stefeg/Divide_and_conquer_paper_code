function avg = GetAveragedRmsPsd(features, database, frequencyRange)
%GETAVERAGEDRMSPSD Interpolate NRMS and log PSD of every trajectory onto a common
%region-normalized depth axis (-0.1 to 1) for the STN and the thalamus.
%   Only trajectories with at least three sites in a region are used.
%   features: nrms, psd, labels, depths, traj, f (see matlab/feature_extraction)
%   database: the surgery database rows the features were extracted from
%   frequencyRange: [low high] Hz; each PSD is renormalized within this range

    indicesToUse = find(features.f >= frequencyRange(1) & features.f <= frequencyRange(2));
    avg.f = features.f(indicesToUse);
    psd = cellfun(@(x) cellfun(@(y) y(indicesToUse)/sum(y(indicesToUse)), ...
        x, 'un', 0), features.psd, 'un', 0);

    logPsd = PreprocessPsd(psd);
    [scaledDepthsStn, stnLabels] = ScaleDepths(features.labels, features.depths, 3);
    [scaledDepthsThal, thalLabels] = ScaleDepths(features.labels, features.depths, 1);

    [stnPsd, stnRms, stnNonEmptyLabels, indicesStn] = GetFeatureValuesInRegion(logPsd, features.nrms, stnLabels);
    [thalPsd, thalRms, thalNonEmptyLabels, indicesThal] = GetFeatureValuesInRegion(logPsd, features.nrms, thalLabels);
    scaledDepthsStn = scaledDepthsStn(~cellfun('isempty', scaledDepthsStn));
    scaledDepthsThal = scaledDepthsThal(~cellfun('isempty', scaledDepthsThal));

    avg.requiredDepths = -0.1:0.01:1;
    requiredDepthsStn = cell(1, length(stnNonEmptyLabels));
    requiredDepthsStn(:) = {avg.requiredDepths};
    avg.interpRmsStn = cell2mat(cellfun(@(x, y, z) InterpolateFeatures(x, y, z), stnRms, scaledDepthsStn, requiredDepthsStn, 'un', 0)');
    interpPsdStn = cellfun(@(x, y, z) InterpolateFeatures(x, y, z), stnPsd, scaledDepthsStn, requiredDepthsStn, 'un', 0);
    avg.interpPsdStn = cat(3, interpPsdStn{:});
    requiredDepthsThal = cell(1, length(thalNonEmptyLabels));
    requiredDepthsThal(:) = {avg.requiredDepths};
    avg.interpRmsThal = cell2mat(cellfun(@(x, y, z) InterpolateFeatures(x, y, z), thalRms, scaledDepthsThal, requiredDepthsThal, 'un', 0)');
    interpPsdThal = cellfun(@(x, y, z) InterpolateFeatures(x, y, z), thalPsd, scaledDepthsThal, requiredDepthsThal, 'un', 0)';
    avg.interpPsdThal = cat(3, interpPsdThal{:});

    [avg.stnStnIndices, avg.stnPsaIndices, avg.thalStnIndices, avg.thalPsaIndices] = ...
        GetTargetGroupIndices(database, features.traj, indicesStn, indicesThal);
end
