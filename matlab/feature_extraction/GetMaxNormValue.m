function maxNormValue = GetMaxNormValue(tableFilename, sitesForNormalization, numStds, maxThreshFactor)
%GETMAXNORMVALUE Ceiling on the RMS normalization value.
%   Stops a trajectory from being normalized by thalamic activity. Uses
%   surgeries with no thalamic activity in their first sites as a control set
%   and bootstraps medians of the RMS of their first sites.
%   Returns maxThreshFactor * (mean(meds) + numStds * std(meds)).
%   Defaults: numStds = 3, maxThreshFactor = 1.
%
%   tableFilename lists the control trajectories. Each trajectory folder must
%   contain RMS_results.mat with variables Rms (sites x electrodes, normalized)
%   and normValues (per-electrode normalization value).

    % default values for arguments
    if nargin < 3
        numStds = 3;
    end
    if nargin < 4
        maxThreshFactor = 1;
    end

    numIters = 100; % bootstrap iterations

    t = readtable(tableFilename); % folders of the surgeries used for calibration
    allRawRms = getAllRawRms(t,sitesForNormalization); % RMS of the first sites of each trajectory
    meds = bootstrapMeds(allRawRms, sitesForNormalization, numIters);
    maxNormValue = maxThreshFactor * (mean(meds) + numStds*std(meds));
end

function e = getElec(t, folderIdx)
    elec = t.Electrode_position_(folderIdx);
    r = regexp(elec, '(\d*)', 'match');
    e = str2double(cell2mat(r{1}));
end

function allRawRms = getAllRawRms(t,sitesForNorm)
    allRawRms = [];
    for folderIdx = 1:length(t.Folder)
        if isBadFolder(t, folderIdx) % skip rows that are not trajectories to use
            continue;
        end
        s = load(fullfile(t.Folder{folderIdx}, 'RMS_results.mat'), 'Rms', 'normValues');
        elec = getElec(t, folderIdx);
        theseRms = getRmsForNormalization(s.Rms, sitesForNorm, s.normValues, elec);
        allRawRms = [allRawRms; theseRms];
    end
end

function tf = isBadFolder(t, folderIdx)
    tf = isnat(t.surgeryDate(folderIdx));
end

function theseRms = getRmsForNormalization(Rms, sitesForNormalization, normValues, elec)
    theseRms = Rms(sitesForNormalization, elec);
    normValue = normValues(elec);
    theseRms = theseRms * normValue; % undo the normalization to get raw RMS
end

function meds = bootstrapMeds(allRawRms, sitesForNormalization, numIters)
    rng(0); % for reproducibility
    numsamples = length(allRawRms);
    meds = zeros(1, numIters);
    for iter = 1:numIters
        meds(iter) = median(allRawRms(randi(numsamples, 1, max(sitesForNormalization))));
    end
end
