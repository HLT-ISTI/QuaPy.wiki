from sklearn.linear_model import LogisticRegression
import quapy as qp
import numpy as np


MODEL_SELECTION = True

np.random.seed(0)
qp.environ['SAMPLE_SIZE'] = 100

model = qp.method.aggregative.PACC(LogisticRegression())

if MODEL_SELECTION:
    dataset = qp.datasets.fetch_twitter('sanders', for_model_selection=True, min_df=5, pickle=True)
    model = qp.model_selection.GridSearchQ(
        model=model,
        param_grid={'C': np.logspace(-4,5,10), 'class_weight': ['balanced', None]},
        sample_size=qp.environ['SAMPLE_SIZE'],
        eval_budget=1000,
        error='mae',
        refit=False,
        val_split=dataset.test,
        verbose=True
    ).fit(dataset.training)

    print(f'model selection ended: best hyper-parameters={model.best_params_}')

    model = model.best_model_

dataset = qp.datasets.fetch_twitter('sanders', for_model_selection=False, min_df=5, pickle=True)
model.fit(dataset.training)

print('evaluation')
results = qp.evaluation.artificial_sampling_eval(
    model,
    dataset.test,
    sample_size=qp.environ['SAMPLE_SIZE'],
    n_prevpoints=21,
    n_repetitions=10,
    error_metric='mae'
)
print(f'MAE={results:.3f}')

#w/o=MAE=0.129