function dataStruct = PrepareTrajectoryData(b, a, trajFolder, minTime)
%PREPARETRAJECTORYDATA Load every electrode recorded in trajFolder.
%   Returns one struct per electrode (fields data, depth, sampleRate, Elec),
%   filtered with b, a, sorted from the deepest to the most superficial
%   recording depth, and without recordings shorter than minTime seconds.
    dataStruct = getDataStruct(trajFolder);
    for i = 1:length(dataStruct)
        dataStruct{i} = filterAllSites(b, a, dataStruct{i});
        dataStruct{i} = sortDatastructByDepth(dataStruct{i});
        dataStruct{i} = removeShortRecordings(dataStruct{i}, minTime);
    end
end

function dataStruct = getDataStruct(trajFolder)
    files = dir(trajFolder);
    elecsPresent = getElecsPresent(files);
    dataStruct = cell(1, length(elecsPresent));
    for elecIdx = 1:length(elecsPresent)
        dataStruct{elecIdx} = extractElectrodeData(files, elecsPresent(elecIdx));
        dataStruct{elecIdx}.Elec = elecsPresent(elecIdx);
    end
end

function elecs = getElecsPresent(files)
% electrode numbers of the CRAW_XX variables in a recording file
    varsInFile = who('-file', getValidFile(files));
    pattern = '^CRAW_(\d{2})$';
    rawDataVars = varsInFile(~cellfun('isempty', regexp(varsInFile, pattern)));
    matches = cellfun(@(x) regexp(x, pattern, 'tokens'), rawDataVars, 'un', 0);
    elecs = cell2mat(cellfun(@(x) str2double(x{1}), matches, 'un', 0));
end

function firstGoodFile = getValidFile(files)
% any recording file in this folder
    for i = 1:length(files)
        if files(i).isdir
            continue;
        end
        [~, name, ext] = fileparts(files(i).name);
        if strcmp(ext, '.mat') && (strcmp(name(1:2), 'LT') || strcmp(name(1:2), 'RT'))
            firstGoodFile = fullfile(files(i).folder, files(i).name);
            break;
        end
    end
end

function dataStruct = extractElectrodeData(files, elec)
% Load one electrode from every recording file, convert to mV and concatenate
% the files recorded at the same depth (their F000X suffixes keep them in order).
    getSampleRate = @(x, y) double(x.(strcat(y, '_KHz')))*1000;
    lastDepth = NaN;
    lastData = [];
    siteCount = 1;
    varStr = strcat("CRAW_", pad(num2str(elec), 2, 'left', '0'));
    files = removeIrrelevantFiles(files);

    for site = 1:height(files)
        [filename, folder, ~, ~, currentDepth] = getFileInfo(site, files);
        rawVars = load(fullfile(folder, filename), strcat(varStr, '*'));
        thisDepthData = convertTomV(rawVars, varStr);

        if currentDepth == lastDepth % same depth as the previous file: concatenate
            thisDepthData = [lastData thisDepthData];
            dataStruct.data{siteCount} = thisDepthData;
        else % first file at this depth
            dataStruct.depth(siteCount) = currentDepth;
            dataStruct.data{siteCount} = thisDepthData;
            dataStruct.sampleRate(siteCount) = getSampleRate(rawVars, varStr);
        end

        if site == height(files)
            continue;
        end
        [~, ~, ~, ~, nextDepth] = getFileInfo(site + 1, files);
        if currentDepth ~= nextDepth
            siteCount = siteCount + 1;
        end
        lastDepth = currentDepth;
        lastData = thisDepthData;
    end
end

function files = removeIrrelevantFiles(files)
% keep only LT*/RT* .mat recording files, without motion (MF) files and folders
    irrelevantFiles = [];
    for fileId = 1:height(files)
        [filename, folder, ext, ~, ~] = getFileInfo(fileId, files);
        if isIrrelevantFile(folder, filename, ext)
            irrelevantFiles = [irrelevantFiles fileId]; %#ok<AGROW>
        end
    end
    files(irrelevantFiles) = [];
end

function tf = isIrrelevantFile(folder, filename, ext)
    if length(filename) <= 4 || ~strcmp(ext, '.mat') || contains(filename, 'MF') ...
            || isfolder(fullfile(folder, filename))
        tf = true;
    else
        tf = ~(strcmp(filename(1:2), 'LT') || strcmp(filename(1:2), 'RT'));
    end
end

function dataInmV = convertTomV(rawVars, varStr)
    rawData = double(rawVars.(varStr));
    br = double(rawVars.(strcat(varStr, '_BitResolution')));
    gain = double(rawVars.(strcat(varStr, '_Gain')));
    dataInmV = (rawData * br / gain) / 1000;
end

function dataStruct = filterAllSites(b, a, dataStruct)
    for siteIdx = 1:length(dataStruct.data)
        dataStruct.data{siteIdx} = filtfilt(b, a, dataStruct.data{siteIdx});
    end
end

function dataStruct = sortDatastructByDepth(dataStruct)
    [dataStruct.depth, orderDescend] = sort(dataStruct.depth, 'descend');
    dataStruct.data = dataStruct.data(orderDescend);
end

function dataStruct = removeShortRecordings(dataStruct, minTime)
    dataLen = cellfun(@length, dataStruct.data);
    longEnoughIdx = find(dataLen >= dataStruct.sampleRate(1)*minTime);
    elec = dataStruct.Elec;
    dataStruct = rmfield(dataStruct, 'Elec');
    dataStruct = structfun(@(x) x(longEnoughIdx), dataStruct, 'un', 0);
    dataStruct.Elec = elec;
end
