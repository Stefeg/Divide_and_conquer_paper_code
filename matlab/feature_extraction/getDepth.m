function depth = getDepth(name)
%GETDEPTH Recording depth from an original recording file name.
%   The depth is the number between 'D' and 'F', e.g. RT1D-1.462F0001 -> -1.462.
    depth = str2double(name(find(name == 'D', 1)+1:find(name == 'F', 1)-1));
end
