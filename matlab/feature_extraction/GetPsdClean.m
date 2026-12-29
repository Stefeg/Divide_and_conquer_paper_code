function [psd, f] = GetPsdClean(dataStruct, settings)
%GETPSDCLEAN Normalized power spectral density of the rectified signal at every site.
%   Welch PSD (window = 1/freqResolution s, 50% overlap) of |x| - mean(|x|),
%   restricted to settings.freqsForPower, with 50 Hz mains noise and its
%   harmonics interpolated out, normalized to sum to 1.

    [electricNoiseFrequency, window, nfft, noverlap] = setDefaultPsdSettings(dataStruct.sampleRate(1), settings.psdFreqResolution);
    psd = cell(1, length(dataStruct.data));
    dataStruct.rectifiedData = cellfun(@(x) abs(x)-mean(abs(x)), dataStruct.data, 'un', 0);

    for i = 1:length(dataStruct.data)
        [psd{i}, f] = doPsd(dataStruct, i, settings, window, noverlap, nfft, electricNoiseFrequency);
    end
end

function [electricNoiseFrequency, window, nfft, noverlap] = setDefaultPsdSettings(sampleRate, freqResolution)
    electricNoiseFrequency = 50; % mains frequency (Hz)
    fs = sampleRate; % all sample rates are the same
    window = freqResolution * fs;
    nfft = window;
    noverlap = 0.5*window;
end

function [p] = removeElectricNoise(p, f, electricNoiseFrequency, electricNoiseBuffer)
    % remove 50 Hz noise + harmonics (within electricNoiseBuffer Hz)
    elecNoiseIndices = find((rem(f, electricNoiseFrequency)...
        <= electricNoiseBuffer | (electricNoiseFrequency - rem(f,...
        electricNoiseFrequency)) <= electricNoiseBuffer));
    elecNoiseIndices(elecNoiseIndices<=1) = []; % keep 1 Hz
    p(elecNoiseIndices) = NaN;
    p = naninterp(p, 1);
end

function [p, f] = doPsd(dataStruct, idx, settings, window, noverlap, nfft, electricNoiseFrequency)
% calculate psd using pwelch, remove noise, normalize
    data = dataStruct.rectifiedData{idx};
    [p,f] = pwelch(data,window,noverlap,nfft,dataStruct.sampleRate(1));
    indicesToInclude = find(f >= settings.freqsForPower(1) & f <= settings.freqsForPower(2));
    p = p(indicesToInclude);
    f = f(indicesToInclude);
    p = removeElectricNoise(p, f, electricNoiseFrequency, settings.electricNoiseBuffer);
    p = p/sum(p); % normalize
end
