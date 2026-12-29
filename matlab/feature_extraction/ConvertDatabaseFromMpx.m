function ConvertDatabaseFromMpx(database)
%CONVERTDATABASEFROMMPX Convert all .mpx recordings in the database to .mat files.
%   Each recording is written to <Folder>/MatFiles/ by convertMPXtoMat, which
%   calls the AlphaOmega converter mapfile.exe (Windows).

% the set of data types to convert
dataTypes = [DataTypes.LFP01, DataTypes.LFP02, DataTypes.LFP03, DataTypes.LFP04,DataTypes.LFP05, DataTypes.MacroLFP01, DataTypes.MacroLFP02,...
    DataTypes.MacroLFP03, DataTypes.MacroLFP04, DataTypes.MacroLFP05, DataTypes.SPK01, DataTypes.SPK02, DataTypes.SPK03, ...
     DataTypes.SPK04,  DataTypes.SPK05, DataTypes.RAW01, DataTypes.RAW02, DataTypes.RAW03, DataTypes.RAW04, DataTypes.RAW05,...
     DataTypes.MacroRAW01, DataTypes.MacroRAW02, DataTypes.MacroRAW03, DataTypes.MacroRAW04, DataTypes.MacroRAW05];

for folder = 1:height(database) % for all folders in database
    fileList = dir(strcat(fullfile(database.Folder{folder},'*F*.mpx'))); % all MPX files
    for file = 1:length(fileList)
        [filepath,name,ext] = fileparts(fullfile(fileList(file).folder, fileList(file).name));
        thisFile = strcat(name, ext);
        convertMPXtoMat(filepath, thisFile, dataTypes); % convert to .mat
    end
end
end
