function X = naninterp(X,interp_edges, method)
%NANINTERP Replace NaNs in X by interpolation (default 'nearest').
%   If interp_edges is true, the first/last values are first set to the
%   first/last non-NaN values.
if nargin <2
    interp_edges=0;
end
if nargin < 3
    method = 'nearest';
end
if interp_edges % make the first/last value the first/last non-NaN values
    X(1)=X(min(find(~isnan(X))));
    X(end)=X(max(find(~isnan(X))));
end
% 'nearest' is used because with NaNs at the edges other methods can keep going up/down
X(isnan(X)) = interp1(find(~isnan(X)), X(~isnan(X)), find(isnan(X)), method);
end
