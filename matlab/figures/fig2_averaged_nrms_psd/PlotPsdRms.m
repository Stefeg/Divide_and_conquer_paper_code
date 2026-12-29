function PlotPsdRms(F, requiredDepthsStn, requiredDepthsThal, interpRmsStn, ...
    interpRmsThal, interpPsdStn, interpPsdThal, stnRmsSd, thalRmsSd, outputFile)
%PLOTPSDRMS Plot averaged NRMS (top, error bars = SD) and log PSD (bottom) for the STN
%(left) and the thalamus (right), and export the figure to outputFile.
cb_lims = [min([interpPsdStn(:); interpPsdThal(:)]), max([interpPsdStn(:); interpPsdThal(:)])];

subplot(2,2,1)
bar(requiredDepthsStn,interpRmsStn, 0.5, 'b','EdgeColor','b');
hold on
er = errorbar(requiredDepthsStn, interpRmsStn,stnRmsSd,stnRmsSd);
er.Color = [0 0 0];
er.LineStyle = 'none';
hold off
xlabel('Normalized by total length of STN');
ylabel('NRMS');
ax = gca;
ax.FontSize = 18;
ylim([0 5]);
ax.XTick = [0 0.5 1];

subplot(2,2,2)
bar(requiredDepthsThal,interpRmsThal, 0.3, 'b','EdgeColor','b');
hold on
er = errorbar(requiredDepthsThal, interpRmsThal,thalRmsSd,thalRmsSd);
er.Color = [0 0 0];
er.LineStyle = 'none';
hold off
xlabel('Normalized by total length of thalamus');
ylabel('');
ax = gca;
ax.FontSize = 18;
ylim([0 5]);
ax.XTick = [0 0.5 1];
ax.YTickLabel = [];

if max(F) == 200
    tick_freqs = [1 10 40 200];
elseif max(F) == 70
    tick_freqs = [3 10 20 40 70];
end
[~,idx] = intersect(F, tick_freqs);
F_ticks = F(idx);
xtickLabels = arrayfun(@num2str, F_ticks, 'UniformOutput', 0);

subplot(2,2, 3);
pcolor(log10(F),requiredDepthsStn,interpPsdStn);
colormap('jet')
view(90,- 90);
shading interp;
set(gca,'xtick',log10(F_ticks));
set(gca, 'xticklabels', xtickLabels);
set(gca, 'YTick',  [0 0.5 1])
ylabel('Normalized by total length of STN');
xlabel('Frequency (Hz)');
ax = gca;
ax.FontSize = 18;

h = subplot(2,2, 4);
pcolor(log10(F),requiredDepthsThal,interpPsdThal);
view(90, -90);
shading interp;
colormap('jet')
origPos = h.Position;
cb2 = colorbar;
cb2.Position = [origPos(1) + origPos(3) + 0.01 cb2.Position(2) cb2.Position(3) cb2.Position(4)];
cb2.Label.String = 'Power (% of total)';
clim(cb_lims)
cb2.Ticks = linspace( cb2.Ticks(1), cb2.Ticks(end), 3 );
tickLabels = num2cell(10.^cb2.YTick*100);
tickLabelStr = cellfun(@(x) num2str(x, '%0.2f'), tickLabels, 'un', 0);
cb2.TickLabels = tickLabelStr;
cb2.FontSize = 18;
set(gca,'xtick',log10(F_ticks));
set(gca, 'xticklabels', []);
set(gca, 'YTick',  [0 0.5 1])
ylabel('Normalized by total length of thalamus');
ax = gca;
ax.FontSize = 18;

set(gcf, 'Color', 'w')
exportgraphics(gcf, outputFile, 'ContentType', 'vector')
end
