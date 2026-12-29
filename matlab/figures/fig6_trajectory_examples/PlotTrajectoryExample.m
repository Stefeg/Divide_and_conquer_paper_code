function PlotTrajectoryExample(nrms, psd, f, depths, labels, numCalibSites, labelNames, outputFile)
%PLOTTRAJECTORYEXAMPLE One column per entry of nrms/psd/depths/labels: label and
%prediction bars (top), NRMS (middle) and smoothed PSD (bottom) against depth,
%and export the figure to outputFile.
    minDepth = min(cell2mat(depths));
    maxDepth = depths{1}(1);
    numPlots = length(nrms);
    fig = figure;
    set(fig, 'WindowState', 'maximized');
    fontsize = 30;
    for i = 1:numPlots
        subplot(3, numPlots, i);
        plotLabelPatches(depths{i}, labels{i}, maxDepth, minDepth, numCalibSites, labelNames, fontsize, i)
        subplot(3, numPlots, i + numPlots);
        plotRms(depths{i}, nrms{i}, fontsize, maxDepth, minDepth, i);
        subplot(3, numPlots, i + 2*numPlots);
        plotPsd(depths{i}, cell2mat(psd{i})', f, fontsize, maxDepth, minDepth, i, numPlots)
    end
    exportgraphics(gcf, outputFile, 'ContentType', 'vector')
end

function plotLabelPatches(depths, labels, maxDepth, minDepth, numCalibSites, labelNames, fontsize, plotNum)
% one bar per row of labels; gray = outside the thalamus and STN, blue = thalamus, red = STN
    customYTicks = [];
    labelMap = [0, 1, 3];
    colors = [0.8, 0.8, 0.8;
              0,   0,   1;
              1,   0,   0];
    barWidth = 0.1;
    depthsNoCalib = depths(numCalibSites+1:end);
    for labelsType = 1:size(labels, 1)
        theseLabels = labels(labelsType, :);
        theseLabels(ismember(theseLabels, [2, 4, 5])) = 0; % post-STN and STN-entry sites are drawn as gray
        labelsPresent = unique(theseLabels);

        % start and end of each run of the same label
        changePoints = [1, find(diff(theseLabels) ~= 0) + 1, length(theseLabels) + 1];
        lowerBorder = (labelsType-1)*(barWidth + 0.01);
        upperBorder = lowerBorder + barWidth;
        for i = 1:length(changePoints)-1
            startIdx = changePoints(i);
            endIdx = min([changePoints(i+1), length(depthsNoCalib)]);
            label = theseLabels(startIdx);
            if ismember(label, labelsPresent)
                fill([depthsNoCalib(startIdx), depthsNoCalib(endIdx), depthsNoCalib(endIdx), depthsNoCalib(startIdx)], ...
                     [lowerBorder, lowerBorder, upperBorder, upperBorder], colors(labelMap == label, :), 'EdgeColor', 'k');
                hold on;
            end
        end
        customYTicks = [customYTicks mean([lowerBorder, upperBorder])]; %#ok<AGROW>
    end

    if plotNum == 1
        yticklabels(labelNames)
    else
        yticklabels('')
    end
    yticks(customYTicks);
    xticks([])
    ylim([0, upperBorder]);
    xlim([minDepth, maxDepth]);
    set(gca, 'XDir', 'reverse', 'FontSize', fontsize)
    hold off;
end

function plotRms(x, y, fs, maxDepth, minDepth, plotIdx)
    h = bar(x, y, 0.5, 'k', 'EdgeColor', 'k');
    h.LineWidth = 1;
    set(gca, 'XDir', 'reverse', 'FontSize', fs)
    ylim([0, 5]);
    xticklabels([]);
    if plotIdx == 1
        ylabel({'Normalized', 'RMS'});
    else
        yticklabels([]);
    end
    xlim([minDepth, maxDepth])
end

function plotPsd(x, y, F, fs, maxDepth, minDepth, plotIdx, numPlots)
    y = bsxfun(@rdivide, y, sum(y, 2));
    y = smoothData(y); % in dB
    F_ticks = F(unique([1, find(F == 10), find(F == 40), find(F == 200)]));
    pcolor(log10(F), x, y);
    shading interp;
    set(gca, 'xtick', log10(F_ticks));
    set(gca, 'FontSize', fs)
    set(gca, 'xticklabels', {'1', '10', '40', '200'});
    pos = get(gca, 'Position');
    if plotIdx == numPlots
        cb = colorbar;
        cb.Position = cb.Position + [-cb.Position(1) + pos(1) + pos(3) + 0.01, 0, 0, 0];
        cb.Label.String = 'Power (% of total)';
        cb.FontSize = fs;
        cb.YTick = linspace(cb.Limits(1), cb.Limits(2), 3);
        tickLabels = num2cell(10.^(cb.YTick/10)*100); % dB back to % of total power
        cb.TickLabels = cellfun(@(x) num2str(x, '%0.1f'), tickLabels, 'un', 0);
    end
    colormap(jet(64));
    view(-90, 90);
    if plotIdx == 1
        xlabel('Frequency (Hz)')
    else
        xticklabels([]);
    end
    if plotIdx == 2
        % one depth label centered under both columns (position in data units of this axis)
        h = ylabel('Estimated distance from target (mm)', 'HorizontalAlignment', 'center');
        h.Position = [-0.545757103476349, 11.974136971148233, -1];
    end
    ylim([minDepth, maxDepth])
end

function smoothedData = smoothData(y)
% Gaussian smoothing across depth, then conversion to dB with a floor of -33.2 dB
    n = 1;
    SD = 1;
    win = normpdf(-n*SD:n*SD, 0, SD);
    y = [y(:, 3*SD:-1:1) y y(:, end:-1:end-3*SD+1)];
    y = naninterp(y);
    smoothedData = zeros(size(y, 1), size(y, 2) - 6*SD);
    for i = 1:size(y, 1)
        tempData = filtfilt(win, 1, y(i, :));
        smoothedData(i, :) = tempData(3*SD+1:end-3*SD);
    end
    smoothedData = 10*log10(smoothedData);
    TF = isnan(smoothedData);
    smoothedData = max(smoothedData, -33.2);
    smoothedData(TF) = NaN;
    smoothedData = naninterp(smoothedData, 1);
end
