function [scaledDepths, thisRegionLabels] = ScaleDepths(labels, depths, thisClassLabel)
%SCALEDEPTHS Scale the depths of one region to 0 (entry) - 1 (exit), plus the sites
%before the region down to half its length.
%   labels: cell, labels of all sites of each trajectory
%   depths: cell, depths of all sites of each trajectory
%   thisClassLabel: 1 for thalamus, 3 for STN
%   Regions with fewer than three sites are left empty.

for trajId = 1:length(labels)
    thisRegionLabels{trajId} = find(labels{trajId} == thisClassLabel);
    if (isempty(thisRegionLabels{trajId}) || length(thisRegionLabels{trajId}) < 3) % exclude regions with only 1 or 2 sites
        scaledDepths{trajId} = [];
    else
        depthsInRegion = depths{trajId}(thisRegionLabels{trajId});
        scaledDepths{trajId} = ((depthsInRegion) - max(depthsInRegion))/-range(depthsInRegion);
        % add the sites before the region
        if thisClassLabel == 3 || thisClassLabel == 1
            [scaledDepthsPre, preRegionIndices] = getPreRegion(depths{trajId}, depthsInRegion);
            scaledDepths{trajId} = [scaledDepthsPre scaledDepths{trajId}];
            thisRegionLabels{trajId} = [preRegionIndices, thisRegionLabels{trajId}];
        end
    end
end
end

function [scaledDepthsPre, preRegionIndices] = getPreRegion(depths, depthsInRegion)
    preRegionStart = depthsInRegion(1) + range(depthsInRegion) *.5;
    if preRegionStart > max(depths)
        preRegionIndices = find(depths > depthsInRegion(1));
    else
        preRegionIndices = find(depths <= preRegionStart & depths > depthsInRegion(1));
        if isempty(preRegionIndices) % e.g. half the region length is very small (0.3 mm)
            lastDepthPreRegion = getlastDepthPreRegionIdx(depths, depthsInRegion);
            if isempty(lastDepthPreRegion)
                preRegionIndices = NaN;
            else
                preRegionIndices = lastDepthPreRegion;
            end
        end
        if ~preRegionIndices(1) == 1
            preRegionIndices = [preRegionIndices(1)-1 preRegionIndices]; % so we interpolate back to -0.5, not extrapolate
        end
    end
    depthsPreRegion = depths(preRegionIndices);
    scaledDepthsPre = ((depthsPreRegion) - max(depthsInRegion))/-range(depthsInRegion);
end

function lastDepthPreRegionIdx = getlastDepthPreRegionIdx(depths, depthsInRegion)
    lastDepthPreRegionIdx = find(depths > depthsInRegion(1), 1, 'last');
end
