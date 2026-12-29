function [filename, folder,  ext, fileSize, depth] = getFileInfo(index, FileList)
%GETFILEINFO Name, folder, extension, size (MB) and depth of entry index in a dir() listing.
    fileSize=(FileList(index).bytes)/(1024)^2;
    filename=FileList(index).name;
    folder = FileList(index).folder;
    [ ~ , name , ext ] = fileparts(filename);
    depth = getDepth(name);
end
