function database = LoadDatabase(isTestSet, databaseFolder)
%LOADDATABASE Load the surgery database with region borders marked by an expert electrophysiologist.
    if isTestSet
        databaseFile = fullfile(databaseFolder, 'SurgeryDatabase_testset_2.xlsx');
    else
        databaseFile = fullfile(databaseFolder, 'SurgeryDatabase_current_2.xlsx');
    end

    opt = detectImportOptions(databaseFile);
    opt = setvartype(opt,{'EphysThalamusStart','EphysThalamusEnd', ...
       'EphysSTNStart', 'EphysSTNEnd'}, 'double'); % ensure these columns are read as doubles

    database = readtable(databaseFile, opt);
end
