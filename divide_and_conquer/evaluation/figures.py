"""Figures of the paper, made from the evaluation summaries of every algorithm.

Every function takes the dicts returned by
:func:`divide_and_conquer.evaluation.evaluate.evaluate_results_folder`, keyed by algorithm name
('HaGuide', 'LSTM', 'SVM-GHMM'). Figures are saved as SVG into figures/ in the repository folder.
"""

import os
from itertools import combinations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sp
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers the 3D projection
from scipy.stats import ttest_1samp, ttest_ind

from divide_and_conquer.config import REPO_FOLDER, default_data_root

FIGURES_FOLDER = os.path.join(REPO_FOLDER, 'figures')


def figure_path(file_name):
    """Where to save a figure: inside FIGURES_FOLDER, which is created if needed."""
    os.makedirs(FIGURES_FOLDER, exist_ok=True)
    return os.path.join(FIGURES_FOLDER, file_name)


def get_error_percentage_by_targ(results_dict, err, targ, iter):
    return results_dict[err]['targ'][iter].count(targ) / results_dict['num_' + targ.lower()]

def get_errs_by_targ(results_dict):
    err_dict = {}
    for err in ['fp', 'ee', 'exe', 'missed']:
        err_dict[err] = {}
        for targ in ['PSA', 'STN']:
            err_dict[err][targ] = []
            for iter in range(len(results_dict[err]['targ'])):
                err_dict[err][targ].append(get_error_percentage_by_targ(results_dict, err, targ, iter))

    return err_dict

def errs_to_df(err_dict, by_targ=True):
    if by_targ:
        data = []
        for algo, errors in err_dict.items():
            for error, target in errors.items():
                for target_, error_percentage in target.items():
                    for iter in range(len(error_percentage)):
                        data.append({
                            "Algorithm": algo,
                            "Error Type": error,
                            "Target": target_,
                            "Value": error_percentage[iter]
                    })
        df = pd.DataFrame(data)
    else:
        data = []
        for algo, errors in err_dict.items():
            for error, target in errors.items():
                for iter in range(len(target)):
                    data.append({
                        "Algorithm": algo,
                        "Error Type": error,
                        "Value": target[iter]
                    })
        df = pd.DataFrame(data)
    return df


def compare_pairs(df):
    algos_to_compare = df['Algorithm'].unique()
    # Generate all pairs of unique values
    algo_pairs = list(combinations(algos_to_compare, 2))

    for target in df['Target'].unique():
        for error_type in df['Error Type'].unique():
            for alg1, alg2 in algo_pairs:
                get_significance_levels(df, alg1, alg2, error_type, target)


def get_significance_levels(df, alg1, alg2, error_type, target):
    # Example: Get all 'Value' entries for a specific group (algo = 'A', error_type = 'False positive', target = 'T1')
    group1_values = df.loc[(df['Algorithm'] == alg1) &
                          (df['Error Type'] == error_type) &
                          (df['Target'] == target), 'Value']
    group2_values = df.loc[(df['Algorithm'] == alg2) &
                          (df['Error Type'] == error_type) &
                          (df['Target'] == target), 'Value']
    if len(group1_values) == 1: # This is true for HaGuide, only 1 value
        t_stat, p_value = ttest_1samp(group2_values, group1_values)
    elif len(group2_values) == 1:
        t_stat, p_value = ttest_1samp(group1_values, group2_values)
    else:
        t_stat, p_value = ttest_ind(group1_values, group2_values)
    if p_value < 0.05:
        if alg1 == 'HaGuide' or alg2 == 'HaGuide':
            if t_stat > 0:
                better_algorithm = "HaGuide"
                worse_algorithm = alg2 if alg1 == 'HaGuide' else alg1
            else:
                better_algorithm = alg2 if alg1 == 'HaGuide' else alg1
                worse_algorithm = "HaGuide"
        else:
            better_algorithm = alg2 if t_stat > 0 else alg1
            worse_algorithm = alg1 if t_stat > 0 else alg2
        print(f"{better_algorithm} is better than {worse_algorithm} for {error_type} at {target}, p_value={p_value}, t_stat={t_stat}")
    else:
        print(
            f"No significant difference between {alg1} and {alg2} for {error_type} at {target}, p_value={p_value}, t_stat={t_stat}")

    return t_stat, p_value


def draw_bar_plot(df, with_bottom_titles=False, with_top_titles=False, is_train=True, by_targ=True):
    # For paper, we want the top plot (i.e. training) to have top titles and the bottom plot (i.e. test) to have bottom titles

    if not by_targ:

        if is_train:

            # if is train, need highest mean value not actually highest value
            max_y = df.groupby(['Algorithm', 'Error Type']).mean().max()['Value']
        else:
            max_y = df["Value"].max()

        df.loc[
            df['Value'] == 0, 'Value'] = max_y / 200  # make zeros a very small value so they appear visible in the plot

        plt.figure(figsize=(12, 8))
        sns.barplot(
            data=df,
            x="Error Type",  # Bars grouped by Algorithm
            y="Value",  # Numeric values
            hue="Algorithm",  # Different colors for each Error Type
            dodge=True,  # Separate bars within groups
            palette=['dodgerblue', 'blueviolet', 'crimson'],
            linewidth=1.5,
            edgecolor='black',
        )

        plt.ylim(0, 1.1 * max_y)
        plt.ylabel("Fraction of trajectories\n with error", fontsize=20)
        plt.xlabel("Algorithm", fontsize=20)
        plt.legend(title="Error Type", fontsize=18, title_fontsize=20)
        plt.xticks(fontsize=18)
        plt.yticks(fontsize=18)
        # Add a legend and adjust titles and font sizes
        plt.tight_layout()
        plt.show()
    else:
        sns.set_theme(rc={'axes.facecolor': '#EAEAF2', 'figure.figsize': (24, 16)}, font_scale=3)

        if is_train:
            compare_pairs(df)

        # Create a FacetGrid for the subplots
        g = sns.FacetGrid(
            df,
            col="Error Type",
            col_wrap=4,
            sharey=True,
            height=6,
            aspect=1.2,
        )
        if is_train:
            # if is train, need highest mean value not actually highest value
            max_y = df.groupby(['Algorithm', 'Error Type', 'Target']).mean().max()['Value']
        else:
            max_y = df["Value"].max()

        g.set(ylim=(0, 1.1 * max_y))
        df.loc[df['Value'] == 0, 'Value'] = max_y / 200  # make zeros a very small value so they appear visible in the plot

        # Plot the bar plot in each subplot
        g.map_dataframe(
            sns.barplot,
            x="Target",
            y="Value",
            hue="Algorithm",
            hue_order=["HaGuide", "LSTM", "SVM-GHMM"],
            dodge=True,  # To separate bars within groups
            palette=['dodgerblue', 'blueviolet', 'crimson'],
            linewidth=1.5,
            edgecolor='black',
        )
        plt.subplots_adjust(wspace=0.02)

        # Add a legend and adjust titles and font sizes
        if with_top_titles:
            for ax, title in zip(g.axes.flat, ["False positive", "Entry error", "Exit error", "False negative"]):
                ax.set_title(title)
                g.set_xlabels('')
                g.set_ylabels("Fraction of trajectories\n with error", fontsize=32)
        else:
            for ax, title in zip(g.axes.flat, ["", "", "", ""]):
                ax.set_title(title, fontsize=1)
        if with_bottom_titles:
            g.set_axis_labels("Target", "Fraction of trajectories\n with error", fontsize=32)

        g.add_legend(title="Algorithm")
        legend = g._legend
        legend.set_title("Algorithm")

        g.fig.tight_layout()
        g.despine(left=True)
        sns.move_legend(g, 'upper right', bbox_to_anchor=(.995, .85))

    plt.savefig(figure_path('Fig6_train.svg' if is_train else 'Fig6_test.svg'), format='svg')
    plt.show()

def get_errs_by_algo(results_dict):
    err_dict = {}
    for err in ['fp', 'ee', 'exe', 'missed']:
        err_dict[err] = []
        for iter in range(len(results_dict[err]['targ'])):
            err_dict[err].append((results_dict[err][err][iter]).mean().item())

    return err_dict

def plot_test_bar(results_dict, by_targ=True):
    # input is dict with all data needed for bar
    # plot

    haguide_results = results_dict['HaGuide']
    lstm_results = results_dict['LSTM']
    svm_ghmm_results = results_dict['SVM-GHMM']
    # get data
    if by_targ:
        haguide_errors, svm_ghmm_errors, lstm_errors = [get_errs_by_targ(res) for res in [haguide_results, svm_ghmm_results, lstm_results]]
    else:
        haguide_errors, svm_ghmm_errors, lstm_errors = [get_errs_by_algo(res) for res in [haguide_results, svm_ghmm_results, lstm_results]]
    err_dict = {'HaGuide': haguide_errors, 'LSTM': lstm_errors, 'SVM-GHMM': svm_ghmm_errors}
    test_results_df = errs_to_df(err_dict, by_targ)
    draw_bar_plot(test_results_df, with_bottom_titles=True, with_top_titles=False, is_train=False, by_targ=by_targ)


def plot_train_bar(results_dict, by_targ=True):
    haguide_results = results_dict['HaGuide']
    lstm_results = results_dict['LSTM']
    svm_ghmm_results = results_dict['SVM-GHMM']

    if by_targ:
        haguide_errors, svm_ghmm_errors, lstm_errors = [get_errs_by_targ(res) for res in [haguide_results, svm_ghmm_results, lstm_results]]
    else:
        haguide_errors, svm_ghmm_errors, lstm_errors = [get_errs_by_algo(res) for res in [haguide_results, svm_ghmm_results, lstm_results]]
    err_dict = {'HaGuide': haguide_errors,  'LSTM': lstm_errors, 'SVM-GHMM': svm_ghmm_errors}

    test_results_df = errs_to_df(err_dict, by_targ=by_targ)
    draw_bar_plot(test_results_df, with_bottom_titles=False, with_top_titles=True, is_train=True, by_targ=by_targ)
    for target in test_results_df['Target'].unique():
        for error in test_results_df['Error Type'].unique():
                for algo in test_results_df['Algorithm'].unique():
                    vals = test_results_df[
                        (test_results_df["Algorithm"] == algo) &
                        (test_results_df["Error Type"] == error) &
                        (test_results_df["Target"] == target)]["Value"].to_numpy()
                    print(f'Average error for {algo} on {error} at {target} is {vals.mean()}')


def plot_svm_scores_scatter(svm_test_results_dict):
    # plot the svm scores for the training data in 3d since we now have 3 classes:
    sns.set_theme(font_scale=4)
    svm_for_scatter = svm_test_results_dict['svm_for_scatter']
    svm_scores = svm_for_scatter['svm_scores']
    labels = svm_for_scatter['true_labels']

    labels_flattened = np.array([item for sublist in labels for item in sublist])
    classes_present = np.unique(labels_flattened)
    scores = svm_scores[:, classes_present]

    # Create a 3D scatter plot
    fig = plt.figure(figsize=(20, 16))
    ax = fig.add_subplot(111, projection='3d')

    # Define colors for each label
    colors = {0: mcolors.CSS4_COLORS['aqua'], 1: mcolors.CSS4_COLORS['midnightblue'], 3: mcolors.CSS4_COLORS['lightcoral']}  # ,

    legend_labels = {0: 'NCA', 1: 'THAL', 3: 'STN'}
    # Plot data points grouped by train_labels
    for label in classes_present:  # Loop through unique labels
        indices = labels_flattened == label  # Get indices of the current label
        ax.scatter(
            scores[indices, 1],  # X-coordinates - I want the first two to be thal and STN
            scores[indices, 2],  # Y-coordinates
            scores[indices, 0],  # Z-coordinates
            label=f'{legend_labels[label]}',  # Legend label
            c=colors[label],  # Color for the group
            alpha=0.6,  # Transparency
            s=7,# Marker size
            marker = 'o' #Marker shape
        )

    # Add labels and title
    ax.set_xlabel("Thalamus", rotation=42, labelpad=35)
    ax.set_ylabel("STN",  rotation=-29, labelpad=35)
    ax.set_zlabel("NCA", rotation=95, labelpad=15)
    ax.set_zticks([-4, -2, 0, 2])

    ax.view_init(elev=35.06, azim=42.13)
    # Add legend inside the plot area (top-right corner)
    ax.legend(loc='upper right', bbox_to_anchor=(0.9, 0.9, 0, 0), borderpad=0.5, markerscale=10)
    fig.tight_layout(pad=.5)  # Increase padding around the plot area
    # Save the figure as an SVG file
    fig.savefig(figure_path('Fig5_scatter.svg'), format='svg')
    # Show the plot
    plt.show()


def plot_svs_vs_errors(train_results_dict, test_results_dict):
    sns.set_theme(font_scale=6, rc={'figure.figsize': (30, 25)})

    current_style = plt.rcParams.copy() #save previous style
    plt.style.use('seaborn-v0_8-dark') # set so it is grey background but no gridlines
    haguide_results_dict_train = train_results_dict['HaGuide']
    svs_stn = test_results_dict['SVM-GHMM']['svs'][-1] #stn is the last one
    errors = ['fp', 'ee', 'exe', 'missed']
    error_indices = [np.where(haguide_results_dict_train[error][error].squeeze()==1)[0] for error in errors]
    all_error_indices = np.concatenate(error_indices)
    error_indices.insert(0, (np.setdiff1d(np.arange(len(svs_stn)), all_error_indices)))

    svs_fraction = [svs_stn[error] for error in error_indices]

    sns.boxplot(data=svs_fraction, linewidth=10, fliersize=20)
    plt.xticks([0, 1, 2, 3, 4], ['No error', 'False Positive', 'Entry Error', 'Exit Error',
                                 'False negative'], rotation=30)  # Modify x-ticks to show the algorithm names
    plt.ylabel('Fraction of trajectory\n sites as support vectors')  # Modify the y-axis label according to your data
    plt.xlabel('Error type made by HaGuide')  # Modify the x-axis label according to your data
    plt.rcParams.update(current_style)
    plt.tight_layout()
    plt.savefig(figure_path('box_plot.svg'), format='svg')

    plt.show()


def plot_confusion_matrices(test_results_dict):
    # confusion_mat_dict contains confusion_mat for each algorithm

    confusion_dict = {'HaGuide': test_results_dict['HaGuide']['confusion_mat'],
                      'SVM-GHMM': test_results_dict['SVM-GHMM']['confusion_mat'],
     'LSTM': test_results_dict['LSTM']['confusion_mat']}
    num_subplots = len(confusion_dict.keys())

    #get max and min across all matrices
    vmin =0
    vmax =100
    classes = ['NCA', 'THAL', 'STN']
    current_style = plt.rcParams.copy() #save previous style
    sns.set_theme(font_scale=3, rc={'figure.figsize': (60, 30)})

    fig, axes = plt.subplots(2, num_subplots, figsize=(20, 12))
    # Custom column titles
    algo_titles = ['HaGuide', 'SVM-GHMM', 'LSTM']

    for idx, algo in enumerate(confusion_dict.keys()):

        confusion_mat = confusion_dict[algo]

        # Normalize by column
        column_sums = confusion_mat.sum(axis=0)  # Sum of each column
        row_sums = confusion_mat.sum(axis=1)  # Sum of each row
        # Divide element-wise, where divisor is zero, set the result to NaN
        norm_confusion_mat_precision = np.round(np.divide(confusion_mat, column_sums, where=column_sums != 0), 3)*100
        norm_confusion_mat_recall = np.round(np.divide(confusion_mat.T, row_sums).T, 3)*100

        if algo == 'HaGuide':
            norm_confusion_mat_precision[:, 1] = np.nan  # Set all values in of thal in HaGuide to NaN
        ax = axes[0, idx]
        ax.set_title(algo_titles[idx], fontsize=48)
        if idx == 0:
            yticklabels = classes
        else:
            yticklabels = []
        sns.heatmap(norm_confusion_mat_recall, annot=True, fmt='.1f', cmap='Blues', vmin=vmin,
                    vmax=vmax, ax=ax, cbar=False, xticklabels=[], yticklabels=yticklabels)

        ax = axes[1, idx]

        sns.heatmap(norm_confusion_mat_precision, annot=True, fmt='.1f', cmap='Blues', vmin=vmin, vmax=vmax, ax=ax, cbar=False,
                    xticklabels=classes, yticklabels=yticklabels)

    # Add a colorbar to the entire figure
    plt.subplots_adjust(right=0.9, bottom=0.15)  # Leave space on the right side of the figure

    cbar_ax = fig.add_axes([0.91, 0.15, 0.01, 0.7])  # Adjust the position of the colorbar
    fig.colorbar(axes[0, 0].collections[0], cax=cbar_ax)
    fig.text(0.5, 0.04, 'Predicted label', ha='center', fontsize=48)
    fig.text(0.04, 0.5, 'True label', va='center', rotation='vertical', fontsize=48)
    plt.savefig(figure_path('confusion_matrices.svg'), format='svg')
    plt.show()
    plt.rcParams.update(current_style)


def plot_pca_spikes(svm_ghmm_results_dict, is_norm=False, data_root=None):
    """Mean spike of each region, with marker size showing the spike PCA weight of every sample."""
    spikes_folder = os.path.join(data_root or default_data_root(), 'Matlab_features')
    if is_norm:
        spikes_file = os.path.join(spikes_folder, 'mean_spike_by_region_normalized.mat')
        pca_vals = svm_ghmm_results_dict['pca_weights']['normMeanSpk']
        ylab = 'Amplitude (arbitrary units)'
        y_ticks = [-1, -0.5, 0]
        fig_name = 'norm_spike_figure.svg'
    else:
        spikes_file = os.path.join(spikes_folder, 'mean_spike_by_region.mat')
        pca_vals = svm_ghmm_results_dict['pca_weights']['meanSpk']
        ylab = 'Amplitude (mV)'
        y_ticks = [-0.08, -0.04, 0]
        fig_name = 'spike_figure.svg'

    # Load the raw and normalized spike data
    mean_spk_dict = sp.loadmat(spikes_file)

    # Get the spike data
    mean_spks = {}
    mean_spks['NCA'] = -mean_spk_dict['yNca'][0]
    mean_spks['STN'] = -mean_spk_dict['yStn'][0]
    mean_spks['THAL'] = -mean_spk_dict['yThal'][0]
    mean_spks['PCA_weights'] = (((pca_vals - np.min(pca_vals)) / (np.max(pca_vals) - np.min(pca_vals)) * 10) ** 2)
    mean_spks['time_ms'] = np.linspace(-0.5, 1, len(mean_spks['NCA']))

    # Prepare data for melting into a long format for seaborn plotting
    spk_df = pd.DataFrame(mean_spks)
    spk_df = pd.DataFrame.melt(spk_df, id_vars=['time_ms', 'PCA_weights'], var_name='Region', value_name='Amplitude')

    # Plotting with both scatter and line plots

    # Create the figure and axes
    fig, ax = plt.subplots(figsize=(10, 6))

    # Scatter plot (replace sns.relplot with sns.scatterplot)
    sns.scatterplot(data=spk_df, x="time_ms", y='Amplitude', hue='Region', size='PCA_weights', sizes=(20, 200),
                    alpha=0.5, ax=ax)

    # Line plot on the same axes
    sns.lineplot(data=spk_df, x="time_ms", y='Amplitude', hue='Region', ax=ax)

    # Add a horizontal line at y=0
    ax.axhline(y=0, color='k', linestyle='-')

    # Customize the legend manually to only include 'NCA', 'STN', and 'THAL'
    handles, labels = ax.get_legend_handles_labels()

    # Keep only the first 3 entries (for NCA, STN, THAL)
    new_handles = [handles[-3], handles[-2], handles[-1]]
    new_labels = [labels[-3], labels[-2], labels[-1]]

    # Set the custom legend
    ax.legend(new_handles, new_labels, loc='lower right', bbox_to_anchor=(1, 0), fontsize=18,
              markerscale=0.8, borderpad=0.2, labelspacing=0.5, handletextpad=0.5,
              borderaxespad=0.5, handlelength=0.7)
    # Customize the axes
    ax.set(xticks=[-0.5, 0, 0.5, 1])
    ax.set(xlabel='Time (ms)', ylabel=ylab, yticks=y_ticks)
    for handle in ax.get_legend().get_lines():
        handle.set_linewidth(3)  # Adjust thickness of legend lines

    # Show the plot
    plt.tight_layout()

    # Save the figure
    plt.savefig(figure_path(fig_name), format='svg', transparent=False)

    # Show the plot (optional, for interactive display)
    plt.show()

    return None


def plot_acc_sens_spec(test_results_dict):
    # Set the regions and algorithms
    regions = ['NCA', 'Thal' , 'STN']
    algorithms = ['LSTM', 'SVM-GHMM', 'HaGuide']
    metrics = ['sens', 'spec']
    metrics_to_plot = ['FNR', 'FPR', 'Balanced average']

    # Create a 1x3 subplot
    fig, axes = plt.subplots(1, 3, figsize=(30, 7), sharey=False)

    # Bar width and space between groups
    bar_width = 0.2
    spacing = 0.4  # space between metrics

    # Colors for the algorithms
    colors = ['b', 'g', 'r']  # Blue for LSTM, Green for SVM-GHMM, Red for HaGuide

    # Loop through each region and plot
    for i, region in enumerate(regions):
        ax = axes[i]
        ax.grid(True, axis='y')
        # Get the metric values for each algorithm and region
        lstm_results = [1 - test_results_dict['LSTM'][metric][i].item() for metric in metrics]
        svm_ghmm_results = [1 - test_results_dict['SVM-GHMM'][metric][i].item() for metric in metrics]
        haguide_results = [1 - test_results_dict['HaGuide'][metric][i].item() for metric in metrics]
        lstm_results.extend([np.mean(lstm_results)])  # Balanced average
        svm_ghmm_results.extend([np.mean(svm_ghmm_results)])
        haguide_results.extend([np.mean(haguide_results)])

        #get rid of thal class for HaGuide
        if region == 'Thal':
            haguide_results = [0 for _ in haguide_results]
        # X positions for each group
        x_pos = np.arange(len(metrics_to_plot)) #evenly spaced, group by metric

        # Plot each metric as a group of bars
        ax.bar(x_pos - bar_width, haguide_results, width=bar_width, label='HaGuide', color='dodgerblue', edgecolor='black')
        ax.bar(x_pos, svm_ghmm_results, width=bar_width, label='SVM-GHMM', color='crimson', edgecolor='black')
        ax.bar(x_pos + bar_width, lstm_results, width=bar_width, label='LSTM', color='blueviolet', edgecolor='black')

        # Set the x-ticks, labels, and title for each region
        ax.set_xticks(x_pos)
        ax.set_xticklabels(metrics_to_plot)
        ax.set_title(f'{region}')
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Error rate')
        ax.set_ylim(0, max(lstm_results + svm_ghmm_results + haguide_results) * 1.1)  # adding the lists concatenates them
        # Disable horizontal gridlines (keep vertical gridlines)
        ax.grid(False, axis='x')  # Disable vertical gridlines

    # Create the legend on the rightmost subplot
    fig.legend(algorithms, title='Algorithm', loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0))
    # Adjust layout for better spacing
    fig.tight_layout()
    plt.subplots_adjust(bottom=0.3)

    # Show the plot
    plt.show()


def plot_acc_sens_spec_boxplots(test_results_dict, metric='sens_patient_wise'):
    sns.set_theme(font_scale=1)
    alg_names = [ 'HaGuide', 'LSTM', 'SVM-GHMM']
    algorithms = [test_results_dict[algo] for algo in alg_names]
    class_names=['NCA', 'THAL', 'STN']
    data_for_boxplot = []
    for class_idx in range(len(class_names)):
        for alg_idx, alg_results in enumerate(algorithms):
            data_to_plot = alg_results[metric][:, class_idx]
            data_for_boxplot.append(data_to_plot[~np.isnan(data_to_plot)])  # Append results for the current algorithm and class

    # Create the boxplot
    plt.figure(figsize=(10, 6))
    plt.boxplot(data_for_boxplot, patch_artist=True)

    # Set x-ticks and labels for clarity
    # Label x-axis categories
    x_ticks = [f'{alg_name} {class_name}' for class_name in class_names for alg_name in alg_names]
    plt.xticks(range(1, 10), x_ticks, rotation=45)

    # Set labels for the axes
    plt.xlabel('Algorithm and Class')
    plt.ylabel('Accuracy')

    # Add a title
    plt.title('Accuracy Across Patients by Algorithm and Brain Regions')

    # Show the plot
    plt.tight_layout()
    plt.show()
