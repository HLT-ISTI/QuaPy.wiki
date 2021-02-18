import quapy as qp
from quapy.method.aggregative import CC
from sklearn.svm import LinearSVC
import numpy as np

qp.environ['SAMPLE_SIZE'] = 500

def gen_data():

    data = qp.datasets.fetch_reviews('imdb', tfidf=True, min_df=5)
    model = CC(LinearSVC())

    method_data = []
    for training_prevalence in np.linspace(0.1, 0.9, 9):
        training_size = 5000
        # since the problem is binary, it suffices to specify the negative prevalence, since the positive is constrained
        training = data.training.sampling(training_size, 1-training_prevalence)
        model.fit(training)
        true_prev, estim_prev = qp.evaluation.artificial_sampling_prediction(
            model, data.test, qp.environ['SAMPLE_SIZE'], n_repetitions=100, n_prevpoints=21
        )
        method_name = 'CC$_{'+f'{int(100*training_prevalence)}' + '\%}$'
        method_data.append((method_name, true_prev, estim_prev, training.prevalence()))

    return zip(*method_data)


method_names, true_prevs, estim_prevs, tr_prevs = gen_data()

qp.plot.binary_diagonal(method_names, true_prevs, estim_prevs, savepath='./plots2/bin_diag_cc.png')
qp.plot.error_by_drift(method_names, true_prevs, estim_prevs, tr_prevs, n_bins=10, savepath='./plots2/err_drift_cc.png')
qp.plot.binary_bias_global(method_names, true_prevs, estim_prevs, savepath='./plots2/bin_bias_cc.png')
qp.plot.binary_bias_bins(method_names, true_prevs, estim_prevs, nbins=3, savepath='./plots2/bin_bias_bin_cc.png')
