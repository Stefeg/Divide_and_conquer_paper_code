function [stnStnIndices, stnPsaIndices, thalStnIndices, thalPsaIndices] = GetTargetGroupIndices(database, traj, indicesStn, indicesThal)
%GETTARGETGROUPINDICES Split the region-averaged trajectories by surgical target (STN or PSA).
%   traj is the zero-based trajectory index of the feature files.
for i = 1:length(traj)
    thisTraj = traj{i}(1) + 1; % traj is zero indexed
    thisTarget = database.Target(thisTraj);
    if strcmp(thisTarget{1}, 'PSA')
        group(i) = 0;
    elseif strcmp(thisTarget{1}, 'STN')
        group(i) = 1;
    end
end

stnStnIndices = find(ismember(find(indicesStn), find(group == 1)));
stnPsaIndices = find(ismember(find(indicesStn), find(group == 0)));
thalStnIndices = find(ismember(find(indicesThal), find(group == 1)));
thalPsaIndices = find(ismember(find(indicesThal), find(group == 0)));
end
