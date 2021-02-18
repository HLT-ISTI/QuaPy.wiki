# Plotting

The module _qp.plot_ implements some basic plotting functions
that can help analyse the performance of a quantification method.

All plotting functions receive as inputs the outcomes of 
some experiments and include, for each experiment, 
the following three main arguments:

* _method_names_ a list containing the names of the quantification methods
* _true_prevs_ a list containing matrices of true prevalences
* _estim_prevs_ a list containing matrices of estimated prevalences 
(should be of the same shape as the corresponding matrix in _true_prevs_)

Note that a method (as indicated by a name in _method_names_) can
appear more than once. This could occur when various datasets are
involved in the experiments. In this case, all experiments for the
method will be merged and the plot will represent the method's
performance across various datasets.

This is a very simple example of a valid input for the plotting functions:
```python
method_names = ['classify & count', 'EMQ', 'classify & count']
true_prevs = [
    np.array([[0.5, 0.5], [0.25, 0.75]]),
    np.array([[0.0, 1.0], [0.25, 0.75], [0.0, 0.1]]),
    np.array([[0.0, 1.0], [0.25, 0.75], [0.0, 0.1]]),
]
estim_prevs = [
    np.array([[0.45, 0.55], [0.6, 0.4]]),
    np.array([[0.0, 1.0], [0.5, 0.5], [0.2, 0.8]]),
    np.array([[0.1, 0.9], [0.3, 0.7], [0.0, 0.1]]),
]
```
in which the _classify & count_ has been tested in two datasets and
the _EMQ_ method has been tested only in one dataset. For the first
experiment, only two (binary) quantifications have been tested, 
while for the second and third experiments three instances have
been tested.

In general, we would like to test the performance of the
quantification methods across different scenarios showcasing
the accuracy of the quantifier in predicting class prevalences
for a wide range of prior distributions. This can easily be
achieved by means of the 
[artificial sampling protocol](https://github.com/HLT-ISTI/QuaPy/wiki/Evaluation)
that is implemented in QuaPy.

The following code shows how to perform one simple experiment
in which the 4 _CC-variants_, all equipped with a linear SVM, are 
applied to one binary dataset of reviews about _Kindle_ devices and
tested across the entire spectrum of class priors (taking 21 split 
of the interval [0,1], i.e., using prevalence steps of 0.05, and
generating 100 random samples at each prevalence).

```python
import quapy as qp
from quapy.method.aggregative import CC, ACC, PCC, PACC
from sklearn.svm import LinearSVC

qp.environ['SAMPLE_SIZE'] = 500

def gen_data():

    def base_classifier():
        return LinearSVC()

    def models():
        yield CC(base_classifier())
        yield ACC(base_classifier())
        yield PCC(base_classifier())
        yield PACC(base_classifier())

    data = qp.datasets.fetch_reviews('kindle', tfidf=True, min_df=5)

    method_names, true_prevs, estim_prevs, tr_prevs = [], [], [], []

    for model in models():
        model.fit(data.training)
        true_prev, estim_prev = qp.evaluation.artificial_sampling_prediction(
            model, data.test, qp.environ['SAMPLE_SIZE'], n_repetitions=100, n_prevpoints=21
        )

        method_names.append(model.__class__.__name__)
        true_prevs.append(true_prev)
        estim_prevs.append(estim_prev)
        tr_prevs.append(data.training.prevalence())

    return method_names, true_prevs, estim_prevs, tr_prevs

method_names, true_prevs, estim_prevs, tr_prevs = gen_data()
````
the plots that can be generated are explained below.

## Diagonal Plot

The _diagonal_ plot shows a very insightful view of the 
quantifier's performance. It plots the predicted class
prevalence (in the y-axis) against the true class prevalence
(in the x-axis). Unfortunately, is limited to binary quantification,
although one can simply generate as many _diagonal_ plots as 
classes there are by indicating which class should be considered
the target of the plot. 

The following call will produce the plot:

```python
qp.plot.binary_diagonal(method_names, true_prevs, estim_prevs, train_prev=tr_prevs[0], savepath='./plots/bin_diag.png')
```

the last argument is optional, and indicates the path where to save
the plot (the file extension will determine the format -- typical extensions
are '.png' or '.pdf'). If this path is not provided, then the plot
will be shown but not saved. 
The resulting plot should look like:

![diagonal plot on Kindle](./wiki_examples/selected_plots/bin_diag.png)

Note that in this case, we are also indicating the training 
prevalence, which is plotted in the diagonal a as cyan dot.
Note how most quantifiers, and specially the "unadjusted" 
variants CC and PCC, are strongly biased towards the 
prevalence seen during training. 

## Quantification bias

## Error by Drift