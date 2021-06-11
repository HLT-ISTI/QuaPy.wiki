import quapy as qp
from quapy.method.aggregative import CC, ACC, PCC, PACC
from sklearn.svm import LinearSVC
#import itertools

qp.environ['SAMPLE_SIZE'] = 500

def gen_data():

    def base_classifier():
        return LinearSVC(class_weight='balanced')

    def models():
        yield 'CC', CC(base_classifier())
        #yield 'ACC', ACC(base_classifier())
        #yield PCC(base_classifier())
        #yield 'PACC', PACC(base_classifier())

    #def datasets():
    #    for reviews in qp.datasets.REVIEWS_SENTIMENT_DATASETS:
    #        yield qp.datasets.fetch_reviews(reviews, tfidf=True, min_df=5)
    data = qp.datasets.fetch_reviews('kindle', tfidf=True, min_df=5)

    method_names, true_prevs, estim_prevs, tr_prevs = [], [], [], []

    for method_name, model in models():
    #for model, data in itertools.product(models(), datasets()):
        model.fit(data.training)
        true_prev, estim_prev = qp.evaluation.artificial_sampling_prediction(
            model, data.test, qp.environ['SAMPLE_SIZE'], n_repetitions=100, n_prevpoints=21
        )

        #method_name = model.__class__.__name__
        method_names.append(method_name)
        true_prevs.append(true_prev)
        estim_prevs.append(estim_prev)
        tr_prevs.append(data.training.prevalence())

    return method_names, true_prevs, estim_prevs, tr_prevs

#method_names, true_prevs, estim_prevs, tr_prevs = qp.util.pickled_resource('./plots/plot_data_across.pkl', gen_data)
method_names, true_prevs, estim_prevs, tr_prevs = gen_data()

qp.plot.binary_diagonal(method_names, true_prevs, estim_prevs, train_prev=tr_prevs[0], savepath='./plots/CCbias.png')
#qp.plot.error_by_drift(method_names, true_prevs, estim_prevs, tr_prevs, n_bins=10, savepath='./plots/err_drift.png')
#qp.plot.binary_bias_global(method_names, true_prevs, estim_prevs, savepath='./plots/bin_bias.png')
#qp.plot.binary_bias_bins(method_names, true_prevs, estim_prevs, nbins=3, savepath='./plots/bin_bias_bin.png')
