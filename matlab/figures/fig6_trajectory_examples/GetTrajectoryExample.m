function ex = GetTrajectoryExample(trajFolder, example, settings, results)
%GETTRAJECTORYEXAMPLE NRMS, PSD, depths, true labels and predictions of one
%electrode of one trajectory, cut at each of example.untilDepths.
%   Each output field is a cell with one entry per figure column. ex.labels{c}
%   has four rows: true labels, HaGuide, LSTM and SVM-GHMM, for the sites
%   after the normalization sites.
    [b, a] = butter(settings.filterOrderRmsPsd, settings.filterCutoffsRmsPsd/(settings.sampleRate/2), 'bandpass');
    electrodes = PrepareTrajectoryData(b, a, trajFolder, settings.minTime);
    elecData = electrodes{example.electrode};
    nrms = GetRmsClean(elecData, settings);
    [psd, ex.f] = GetPsdClean(elecData, settings);
    depths = elecData.depth;
    numCalibSites = max(settings.sitesForNormalization);

    numColumns = numel(example.untilDepths);
    [ex.nrms, ex.psd, ex.depths, ex.labels] = deal(cell(1, numColumns));
    for c = 1:numColumns
        lastSite = find(depths == example.untilDepths(c));
        ex.nrms{c} = nrms(1:lastSite);
        ex.psd{c} = psd(1:lastSite);
        ex.depths{c} = depths(1:lastSite);
        ex.labels{c} = getLabelsAndPredictions(results, example.trajIdx, lastSite, numCalibSites);
    end
end

function labels = getLabelsAndPredictions(results, trajIdx, lastSite, numCalibSites)
% true labels and the predictions made with the sites recorded up to lastSite
    resultIdx = lastSite - numCalibSites; % the HaGuide and SVM-GHMM results exclude the normalization sites
    trueLabels = results.haguide.all_true_states_m{trajIdx + 1}{resultIdx};
    haguidePreds = results.haguide.all_pred_m{trajIdx + 1}{resultIdx};
    lstmPreds = squeeze(results.lstm.preds(1, trajIdx + 1, :, :));
    lstmPreds = lstmPreds(lastSite, numCalibSites+1:lastSite); % the LSTM results include the normalization sites
    svmGhmmPreds = results.svmGhmm.preds{trajIdx + 1}(resultIdx, :);
    svmGhmmPreds = svmGhmmPreds(~isnan(svmGhmmPreds)); % NaN-padded to a common length when saved from Python
    labels = [trueLabels; haguidePreds; lstmPreds; svmGhmmPreds];
end
