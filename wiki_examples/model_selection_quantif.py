import quapy as qp
from quapy.method.aggregative import PCC
from sklearn.linear_model import LogisticRegression
import numpy as np


np.random.seed(0)
qp.environ['SAMPLE_SIZE'] = 500

dataset = qp.datasets.fetch_reviews('hp', tfidf=True, min_df=5, pickle=True)

model = qp.model_selection.GridSearchQ(
    model=PCC(LogisticRegression()),
    param_grid={'C': np.logspace(-4,5,10), 'class_weight': ['balanced', None]},
    sample_size=qp.environ['SAMPLE_SIZE'],
    eval_budget=1000,
    error='mae',
    refit=True,
    val_split=0.4,
    verbose=True
).fit(dataset.training)

print(f'model selection ended: best hyper-parameters={model.best_params_}')
model = model.best_model_

# evaluation
results = qp.evaluation.artificial_sampling_eval(
    model,
    dataset.test,
    sample_size=qp.environ['SAMPLE_SIZE'],
    n_prevpoints=101,
    n_repetitions=10,
    error_metric='mae'
)

print(f'MAE={results:.5f}')

