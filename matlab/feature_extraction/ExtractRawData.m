function dataStruct = ExtractRawData(files, thisTraj, onlyFirstSecond)
%EXTRACTRAWDATA Load raw recordings for one trajectory into a struct.
%   Loads each .mat file, converts it to mV, and concatenates files recorded
%   at the same depth.

    getSampleRate = @(x, y) double(x.(strcat(y, '_KHz')))*1000;
    isLastFile = @(x, y) x == height(y);

    % initialize
    lastDepth = NaN; % a value that never occurs in a recording
    lastData = [];
    siteCount = 1;

    dataStruct.ePos = ParseElecPos(thisTraj);

    varStr = strcat("CRAW_", pad(dataStruct.ePos{1}(1), 2, "left", '0'));

    % remove irrelevant files such as .txt, moving-electrode files, etc.
    files = removeIrrelevantFiles(files);

    for site = 1:height(files)
        [filename, folder, ~, ~,currentDepth] = getFileInfo(site, files);
        rawVars = load(fullfile(folder, filename), strcat(varStr, '*'));
        thisDepthData = convertTomV(rawVars, varStr);
        sampleRate = getSampleRate(rawVars, varStr);

        if currentDepth == lastDepth % concatenate. Files at the same depth are in order because F000X is zero padded
            thisDepthData = [lastData thisDepthData];
            dataStruct.data{siteCount} = thisDepthData; % may be overwritten by a later file at the same depth
        else % first file at this depth
            dataStruct.depth(siteCount) = currentDepth;
            dataStruct.data{siteCount} = thisDepthData; % may be overwritten if the next file is at the same depth
            dataStruct.sampleRate(siteCount) = sampleRate;
        end

        if isLastFile(site, files) % last file, we are done
            continue;
        else % check whether the next depth is different or the same
            [~, ~, ~,~,nextDepth] = getFileInfo(site + 1, files);
        end

        if currentDepth ~= nextDepth
            if length(thisDepthData) > sampleRate && onlyFirstSecond
                dataStruct.data{siteCount}(sampleRate+1:end) = [];
            end
            siteCount = siteCount + 1; % the next file starts a new site
        end
        lastDepth = currentDepth;
        lastData = thisDepthData;
    end
end


function elecPos = ParseElecPos(thisTraj)
    exp = '[^()]*';
    elecPos = regexp(thisTraj.Electrode_position_,exp,'match'); % 1x2 cell:
    % first is EX (X is the electrode number), second is the position in the Ben-gun
    elecPos{1}(1, 1) = regexp(cell2mat(elecPos{1}(1, 1)),'\d*','Match'); % keep only the number from EX
end

function tf = isIrrelevantFile(folder, filename, ext)
    isMovingFile = @(x) contains(x, 'MF');

    if length(filename) <= 4 || ~strcmp(ext, '.mat') || isMovingFile(filename)...
            || isfolder(fullfile(folder, filename))
        tf = true;
    elseif ~(strcmp(filename(1:2), 'LT') || strcmp(filename(1:2), 'RT'))
        tf = true;
    else
        tf = false;
    end
end

function files = removeIrrelevantFiles(files)
    irrelevantFiles = [];
    for fileId = 1:height(files)
        [filename, folder, ext, ~, ~] = getFileInfo(fileId, files);
        if isIrrelevantFile(folder, filename, ext)
            irrelevantFiles = [irrelevantFiles fileId];
        end
    end
    files(irrelevantFiles) = [];
end

function dataInmV = convertTomV(rawVars, varStr)
    rawData = double(rawVars.(varStr));
    br = double(rawVars.(strcat(varStr, '_BitResolution')));
    gain = double(rawVars.(strcat(varStr, '_Gain')));
    dataInmV = (rawData * br / (gain)) / 1000; % mV
end
