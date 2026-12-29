function [interpFeatures] = InterpolateFeatures(features, scaledDepths, requiredDepths)
%INTERPOLATEFEATURES Linear interpolation onto requiredDepths. For a matrix, rows
%are sites and columns are frequencies.
if length(scaledDepths) < 3
    interpFeatures = [];
    return;
end
interpFeatures = interp1(scaledDepths, features, requiredDepths, 'linear');
end
