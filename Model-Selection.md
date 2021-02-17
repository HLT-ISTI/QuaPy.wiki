# Model Selection
Hyperparameter optimization

## Targeting a Quantification-oriented loss

## Targeting a Classification-oriented loss

Some concrete ensembles were proposed and tested in _Pérez-Gállego et al. 2017, 2019_ that
can be instantiated using this interface. For example, the ensemble called _EAC_ (an ensemble
of ACCs) in which the classifier (a LR) is optimized via grid-search on the hyperparameter
space, can be obtained by instantiating the classifier as:

```python
from sklearn.model_selection import GridSearchCV
import numpy as np
lr = GridSearchCV(LogisticRegression(), param_grid={'C': np.logspace(-3,-3, 6)}, cv=5, n_jobs=-1)
model = Ensemble(quantifier=ACC(lr), size=30, red_size=15, policy='mse')
```

QuaPy offers a simplified interface for achieving this:


