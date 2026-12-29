function [spikeFeatures, normSpikeFeatures] = ...
    GetSpikeFeaturesClean(dataStruct, settings)
%GETSPIKEFEATURESCLEAN Spike waveform and spike-train features for every site.
%   Spikes are negative peaks beyond settings.threshold * RMS that return below
%   zero within the pre/post spike window; spikes larger than
%   settings.maxSpkAmplitude (mV) are rejected.
%
%   Spike-train features follow:
%   Wong S, Baltuch GH, Jaggi JL, Danish SF. "Functional localization and
%   visualization of the subthalamic nucleus from microelectrode recordings
%   acquired during DBS surgery with unsupervised machine learning."
%   J Neural Eng 6(2):026006 (2009). doi:10.1088/1741-2560/6/2/026006
%     modifiedBurstIndex   - number of ISIs < 10 ms / number of ISIs >= 10 ms
%     pauseIndex           - number of ISIs > 50 ms / number of ISIs <= 50 ms
%     pauseRatio           - total time of ISIs > 50 ms / total time of ISIs <= 50 ms
%     trimmedAmplitudes_80 - 80% trimmed mean of differences between consecutive spike amplitudes
%     sdPeakTimes          - coefficient of variation of the ISI (std/mean)
%
%   Other features: overallSpikeRate (spikes/s), spikeAmplitudeDifferential,
%   and the mean waveform with its amplitude, width and peak-to-trough time
%   (meanSpk, amplitude, width, p2pTime). normSpikeFeatures holds the same
%   waveform features with each spike scaled to a peak of 1.
%
%   Three details are kept as they are so that the published features are
%   reproduced exactly; see the comments at each one.

    fs = dataStruct.sampleRate(1);
    for i = 1:length(dataStruct.data) % for each site
        thisData = dataStruct.data{i};
        [peakTimes, spikes] = getSpikes(thisData, fs, settings);

        if isempty(spikes) % no good spikes: fill with zeros
            if ~exist('spikeFeatures', 'var')
                spikeFeatures = struct();
                normSpikeFeatures = struct();
            end
            spikeFeatures = initializeEmptySpkFeatures(settings.preSpikeTime, settings.postSpikeTime, fs, i,spikeFeatures);
            normSpikeFeatures = initializeEmptySpkFeatures(settings.preSpikeTime, settings.postSpikeTime, fs, i,normSpikeFeatures, true);
        end

        spikeLen = fs * (settings.preSpikeTime + settings.postSpikeTime) + 1;
        [spikeFeatures.meanSpk{i}, spikeFeatures.amplitude(i), spikeFeatures.width(i),...
            spikeFeatures.p2pTime(i)] = getSummarySpikeStats(spikes, fs, spikeLen);

        spikeFeatures.overallSpikeRate(i) = size(spikes, 1) / (length(thisData) / fs); % spike rate
        if isempty(spikes) % zero rather than NaN
            spikeFeatures.spikeAmplitudeDifferential(i) = 0;
            spikeFeatures.sdPeakTimes(i) = 0;
        else
            % spikes is nSpikes x nSamples and is indexed linearly here, so this is the
            % mean absolute difference between consecutive spikes at each sample
            % (column-major order), not between their peak amplitudes
            spikeFeatures.spikeAmplitudeDifferential(i) = mean(abs(spikes(2:end) - spikes(1:end-1)));
            spikeFeatures.sdPeakTimes(i) = getSdPeakTimes(peakTimes, fs);
        end

        %% spike-train features from Wong et al. (2009)
        spike_times = peakTimes / fs;
        isis = diff(spike_times);
        spikeFeatures.modifiedBurstIndex(i) = getModifiedBurstsIndex(isis);
        spikeFeatures.pauseIndex(i) = getPauseIndex(isis);
        spikeFeatures.pauseRatio(i) = getPauseRatio(isis);
        if length(peakTimes) <= 0
            spikeFeatures.trimmedAmplitudes_80(i) = 0;
        else
            amps = spikes(:, settings.preSpikeTime*fs + 1);
            spikeFeatures.trimmedAmplitudes_80(i) = getTrimmedAmplitudes(amps);
        end
        [normSpikeFeatures.normMeanSpk{i}, normSpikeFeatures.normAmplitude(i), ...
            normSpikeFeatures.normWidth(i),...
            normSpikeFeatures.normp2pTime(i)] = getSummarySpikeStats(normalizeSpikesByAmplitude(spikes), fs, spikeLen);
    end
end

function sdPeakTimes = getSdPeakTimes(peakTimes, fs) % coefficient of variation of the ISI
% 0 means the spikes are exactly periodic; high means the ISI is very variable relative to its mean
    isi = diff(peakTimes./fs);
    if isempty(isi)
        sdPeakTimes = 0;
    else
        sdPeakTimes = std(isi)/mean(isi);
    end
end

function trimmedMeanAmplitudeDiff_80 = getTrimmedAmplitudes(amplitudes)
    if length(amplitudes) == 1
        trimmedMeanAmplitudeDiff_80 = 0;
    else
        amplitudeDiffs = abs(diff(amplitudes)); % difference between consecutive spike amplitudes
        trimmedMeanAmplitudeDiff_80 = mean(trimmean(amplitudeDiffs, 0.2)); % 80% trimmed mean
    end
end

function spikeFeatures = initializeEmptySpkFeatures(preSpikeTime,  postSpikeTime,fs, i, spikeFeatures, isNorm)
    if nargin < 6
        isNorm = false;
    end
    if ~isNorm
            spikeFeatures.meanSpk{i} = zeros(1, fs * (preSpikeTime + postSpikeTime) + 1);
            [spikeFeatures.amplitude(i), spikeFeatures.width(i), spikeFeatures.p2pTime(i),...
                spikeFeatures.overallSpikeRate(i),...
                spikeFeatures.spikeAmplitudeDifferential(i),...
                spikeFeatures.modifiedBurstIndex(i), spikeFeatures.pauseIndex(i),...
                spikeFeatures.pauseRatio(i), spikeFeatures.trimmedAmplitudes_80(i)] = deal(0);
    else
        [spikeFeatures.normMeanSpk{i}, spikeFeatures.normAmplitude(i), ...
            spikeFeatures.normWidth(i), spikeFeatures.normp2pTime(i)] = deal(0);
    end
end

function pauseRatio = getPauseRatio(interSpikeIntervals)
    total_time_isi_greater_50ms = sum(interSpikeIntervals(interSpikeIntervals > 0.05)); % time of ISIs > 50 ms
    total_time_isi_less_50ms = sum(interSpikeIntervals(interSpikeIntervals <= 0.05)); % time of ISIs <= 50 ms
    if total_time_isi_less_50ms > 0
        pauseRatio = total_time_isi_greater_50ms / total_time_isi_less_50ms;
    else
        pauseRatio = 0;
    end
end

function pauseIndex = getPauseIndex(interSpikeIntervals)
    num_isi_greater_50ms = sum(interSpikeIntervals > 0.05); % ISIs > 50 ms
    num_isi_less_50ms = sum(interSpikeIntervals <= 0.05); % ISIs <= 50 ms
    if num_isi_less_50ms > 0
        pauseIndex = num_isi_greater_50ms / num_isi_less_50ms;
    else
        pauseIndex = 0;
    end
end

function [peakTimes, spikes] = getSpikes(data, fs, settings)
    normData = normalizeData(data); % normalize by RMS so the threshold is in multiples of RMS
    threshold = settings.threshold;
    [pk_amp, pk_idx] = findpeaks(normData); % all peaks
    peakTimesTemp = pk_idx(pk_amp> threshold); % only peaks above threshold
    preSpikePts = convertSecondsToPoints(fs, settings.preSpikeTime);
    postSpikePts = convertSecondsToPoints(fs, settings.postSpikeTime);
    spikes = [];
    peakTimes = [];
    spikeCount = 1;
    for spikeIdx = 1:length(peakTimesTemp)
        thisSpike = getThisSpike(data, peakTimesTemp(spikeIdx), preSpikePts, postSpikePts); % whole spike around each peak
        if ~isempty(thisSpike)
            spikes(spikeCount, :) = thisSpike;
            peakTimes(spikeCount) = peakTimesTemp(spikeIdx);
            spikeCount = spikeCount + 1;
        end
    end
    [peakTimes, spikes] = removeLargeSpikes(data, spikes, peakTimes, settings); % remove too-large spikes
end

function modifiedBurstIndex = getModifiedBurstsIndex(isis)
    num_isi_less_10ms = sum(isis < 0.01); % ISIs < 10 ms
    num_isi_greater_10ms = sum(isis >= 0.01); % ISIs >= 10 ms
    if num_isi_greater_10ms > 0
        modifiedBurstIndex = num_isi_less_10ms / num_isi_greater_10ms;
    else
        modifiedBurstIndex = 0;
    end
end

function thisSpike = getThisSpike(data, thisSpikePeak, preSpikePts, postSpikePts)
    spikeStart = thisSpikePeak - preSpikePts;
    spikeEnd = thisSpikePeak + postSpikePts;
    if spikeStart <= 0 || spikeEnd > length(data) % too close to the start or end of the recording
        thisSpike = [];
        return;
    end
    preSpikeData = data(spikeStart:thisSpikePeak);
    postSpikeData = data(thisSpikePeak:spikeEnd);
    if min(preSpikeData) > 0 || min(postSpikeData) > 0 % does not go back below zero within the window
        thisSpike = [];
        return;
    end
    thisSpike = -data(spikeStart:spikeEnd);
end

function spikePts = convertSecondsToPoints(fs, timeInS)
    spikePts = timeInS * fs;
end

function [meanSpk, amplitude, width, p2pTime] = getSummarySpikeStats(spikes, fs, spikeLen)
    if isempty(spikes)
        meanSpk = zeros([spikeLen, 1]);
        [amplitude, width, p2pTime] = deal(0);
        return
    end

    meanSpk = mean(spikes, 1)';
    [amplitude, peakIdx] = max(meanSpk);
    width = zeros(1, size(spikes, 1));
    p2pTimeAll = zeros(1, size(spikes, 1));

    for i = 1:size(spikes, 1)
        [~, ~, spikeStart] = getTroughPreSpike(spikes(i, :), peakIdx);
        [~, postMinIdx, spikeEnd] = getTroughPostSpike(spikes(i, :), peakIdx);
        p2pTimeAll(i) = (postMinIdx - peakIdx)/ fs * 1000;
        width(i) = (spikeEnd - spikeStart) / fs * 1000;
    end

    % the per-spike widths above are replaced here by the width of the last
    % spike in the loop, so width is the last spike's width (ms), not the mean
    width = (spikeEnd - spikeStart) / fs * 1000;
    width = mean(width);
    p2pTime = mean(p2pTimeAll);
end

function [minAmplitude, minAmplitudeIdx, troughBeforeSpikeStart] = getTroughPreSpike(meanSpk, peakIdx)
     preSpikePosNegSwitch = diff(meanSpk(1:peakIdx) > 0); % 1 = switch to positive, -1 = switch to negative
     troughBeforeSpikeStart = find(preSpikePosNegSwitch == -1, 1, 'last');
     troughBeforeSpikeEnd = find(preSpikePosNegSwitch == 1, 1, 'last');
     if isempty(troughBeforeSpikeStart)
         troughBeforeSpikeStart = 1;
     end
     if isempty(troughBeforeSpikeEnd)
         troughBeforeSpikeEnd = peakIdx;
     end
     [minAmplitude, minAmplitudeIdx] = min(meanSpk(troughBeforeSpikeStart:troughBeforeSpikeEnd));
end

function [minAmplitude, minAmplitudeIdx, troughAfterSpikeEnd] = getTroughPostSpike(meanSpk, peakIdx)
     postSpikePosNegSwitch = diff(meanSpk(peakIdx:end) > 0); % 1 = switch to positive, -1 = switch to negative
     troughAfterSpikeStart = peakIdx + find(postSpikePosNegSwitch == -1, 1, 'first');
     troughAfterSpikeEnd = peakIdx + find(postSpikePosNegSwitch == 1, 1, 'first');
     if isempty(troughAfterSpikeStart)
         troughAfterSpikeStart = peakIdx;
     end
     if isempty(troughAfterSpikeEnd)
         troughAfterSpikeEnd = length(meanSpk);
     end
     if troughAfterSpikeStart > troughAfterSpikeEnd
         troughAfterSpikeEnd = troughAfterSpikeStart +  1;
     end
     [minAmplitude, idx] = min(meanSpk(troughAfterSpikeStart:troughAfterSpikeEnd));
     % one sample past the trough (start + idx rather than start + idx - 1), so
     % p2pTime is longer by 1/fs (about 0.023 ms at 44 kHz)
     minAmplitudeIdx = troughAfterSpikeStart + idx;
end

function [peakIndices, peaks] = removeLargeSpikes(data, peaks, peakIndices, settings)
    data = -data; % flip so spikes are positive
    badSpikes = find(data(peakIndices) > settings.maxSpkAmplitude);

    peaks(badSpikes, :) = [];
    peakIndices(badSpikes) = [];
end

function normSpikes = normalizeSpikesByAmplitude(spikes)
    maxSpikes = max(spikes, [], 2);
    normSpikes = bsxfun(@rdivide, spikes, maxSpikes);
end

function [normData] = normalizeData(data)
    normData = -data/rms(data);
end
