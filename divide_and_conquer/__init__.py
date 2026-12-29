"""Classification of DBS microelectrode recording sites into NCA, thalamus and STN.

Code for Glowinsky et al., "Divide and Conquer: Automatic Detection of the Thalamus to Empower DBS
Physiological Navigation to the Subthalamic Region", IEEE TNSRE 33:2672-2683 (2025).

Subpackages: ``lstm`` (bidirectional LSTM with hyperparameter search), ``svm_ghmm`` (SVM scores decoded
by a Gaussian HMM), ``evaluation`` (error types, metrics, figures).
"""
