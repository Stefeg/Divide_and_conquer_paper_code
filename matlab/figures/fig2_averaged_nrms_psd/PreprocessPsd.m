function [logPsd] = PreprocessPsd(psd)
%PREPROCESSPSD log10 of each trajectory's PSD matrix (frequencies x sites), as in the
%density plots shown in the operating room
    psdMatrices = cellfun(@cell2mat, psd, 'un', 0);
    logPsd = cellfun(@(x) log10(x), psdMatrices, 'un', 0);
end
