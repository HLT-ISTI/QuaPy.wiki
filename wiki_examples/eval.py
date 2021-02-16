import quapy as qp
import quapy.functional as F
from sklearn.linear_model import LogisticRegression

import numpy as np
qp.environ['SAMPLE_SIZE'] = 100
true_prev = np.asarray([0.5, 0.3, 0.2])
estim_prev = np.asarray([0.1, 0.3, 0.6])
error = qp.error.mrae(true_prev, estim_prev)
print(f'mrae({F.strprev(true_prev)}, {F.strprev(estim_prev)})={error:.3f}')

n_prevpoints = 21
n_classes = 4
n = F.num_prevalence_combinations(n_prevpoints, n_classes, n_repeats=1)
print(n)

budget = 5000
n_prevpoints = F.get_nprevpoints_approximation(budget, n_classes, n_repeats=1)
n = F.num_prevalence_combinations(n_prevpoints, n_classes, n_repeats=1)
print(f'by setting n_prevpoints={n_prevpoints} the number of evaluations for {n_classes} classes will be {n}')



qp.environ['SAMPLE_SIZE'] = 500

dataset = qp.datasets.fetch_reviews('kindle')
qp.data.preprocessing.text2tfidf(dataset, min_df=5, inplace=True)

training = dataset.training
test = dataset.test

lr = LogisticRegression()
pacc = qp.method.aggregative.PACC(lr)

pacc.fit(training)

df = qp.evaluation.artificial_sampling_report(
    pacc,  # the quantification method
    test,  # the test set on which the method will be evaluated
    sample_size=qp.environ['SAMPLE_SIZE'],  #indicates the size of samples to be drawn
    n_prevpoints=11,  # how many prevalence points will be extracted from the interval [0, 1] for each category
    n_repetitions=1,  # number of times each prevalence will be used to generate a test sample
    n_jobs=-1,  # indicates the number of parallel workers (-1 indicates, as in sklearn, all CPUs)
    random_seed=42,  # setting a random seed allows to replicate the samples (if the method is stochastic, results might vary)
    error_metrics=['mae', 'mrae', 'mkld'],  # specify the evaluation metrics
    verbose=True  # set to True to show some standard-line outputs
)

import pandas as pd
pd.set_option('display.expand_frame_repr', False)
pd.set_option("precision", 3)
df['estim-prev'] = df['estim-prev'].map(F.strprev)
print(df)
print(df.mean())

#qp.evaluation.artificial_sampling_prediction()