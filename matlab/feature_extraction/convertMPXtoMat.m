function saveToPath = convertMPXtoMat(sourceFolder, sourceFile, dataTypes)
%CONVERTMPXTOMAT Convert an AlphaOmega .mpx recording to .mat with the AlphaOmega converter.
%   saveToPath = convertMPXtoMat(sourceFolder, sourceFile, dataTypes) writes
%   sourceFolder/MatFiles/<name>.mat (skipped if it already exists) with the
%   channels listed in dataTypes (DataTypes enumeration; all channels if
%   dataTypes is omitted).
%
%   Needs the AlphaOmega converter mapfile.exe (Windows). The command is
%     "<mapfile.exe>"=<source .mpx>=Matlab=<destination folder>=<channel IDs, comma separated>
%   Channel IDs: LFP01 = 10000 (Macro LFP01 = 10005), SPK01 = 10256,
%   RAW01 = 10384 (Macro RAW01 = 10389); see DataTypes.

executableFullPath = 'C:\Program Files (x86)\AlphaOmega\Converter\mapfile.exe'; % default install location
sourceFileFullPath = fullfile(sourceFolder, sourceFile);
conversionType = 'Matlab';
saveToPath = fullfile(sourceFolder, 'MatFiles');

if ~exist(saveToPath, 'dir')
    mkdir(saveToPath);
end
[~, fName, ~] = fileparts(sourceFile);
if exist(fullfile(saveToPath, strcat(fName, '.mat')), 'file')
    return;
end

commandString = sprintf('"%s"=%s=%s=%s=', executableFullPath, sourceFileFullPath, conversionType, saveToPath);
if nargin > 2
    channelIds = arrayfun(@(d) num2str(uint32(d)), dataTypes, 'UniformOutput', false);
    commandString = [commandString strjoin(channelIds, ',')];
end

dos(commandString);
fprintf('File %s converted to .mat\n', sourceFileFullPath);
end
