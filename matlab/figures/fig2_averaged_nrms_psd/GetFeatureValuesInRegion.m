function [thisRegionPsd, thisRegionRms, nonemptyLabels, indicesToKeep] = GetFeatureValuesInRegion(psd, rms, labels)
%GETFEATUREVALUESINREGION PSD and NRMS of the sites in labels, for every trajectory
%with at least three such sites.
minSegmentLength = 3;
count = 1;
for i = 1:length(labels)
    if length(labels{i}) < minSegmentLength
        continue;
    end
    thisRegionPsd{count} = [psd{i}(:, labels{i})]'; % transposed for interp1
    thisRegionRms{count} = rms{i}(labels{i});
    count = count + 1;
end
indicesToKeep = ~cellfun(@(x) length(x) < minSegmentLength, labels);
nonemptyLabels = labels(indicesToKeep);
end
