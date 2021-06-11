from sklearn.calibration import CalibratedClassifierCV

import quapy as qp
import quapy.functional as F
from sklearn.linear_model import LogisticRegression
from classification.methods import PCALR
from method.meta import QuaNet
from method.non_aggregative import MaximumLikelihoodPrevalenceEstimation
from quapy.method.aggregative import CC, ACC, PCC, PACC, EMQ, OneVsAll, SVMQ, SVMKLD, SVMNKLD, SVMAE, SVMRAE, HDy
from quapy.method.meta import EPACC, EHDy
import numpy as np
import os
import pickle
import itertools
from joblib import Parallel, delayed
import multiprocessing
import argparse
import torch
import shutil
from uci_common import SAMPLE_SIZE, N_FOLDS, N_REPEATS

N_JOBS = -2  #multiprocessing.cpu_count()
CUDA_N_JOBS = 2
ENSEMBLE_N_JOBS = -2

qp.environ['SAMPLE_SIZE'] = SAMPLE_SIZE



def newLR():
    return LogisticRegression(max_iter=1000, solver='lbfgs', n_jobs=-1)


def calibratedLR():
    return CalibratedClassifierCV(LogisticRegression(max_iter=1000, solver='lbfgs', n_jobs=-1))


__C_range = np.logspace(-4, 5, 10)
lr_params = {'C': __C_range, 'class_weight': [None, 'balanced']}
svmperf_params = {'C': __C_range}


def quantification_models():
    yield 'cc', CC(newLR()), lr_params
    # yield 'acc', ACC(newLR()), lr_params
    # yield 'pcc', PCC(newLR()), lr_params
    # yield 'pacc', PACC(newLR()), lr_params
    # yield 'paccc', PACC(calibratedLR()), lr_params
    # yield 'sld', EMQ(newLR()), lr_params
    # yield 'sldc', EMQ(calibratedLR()), lr_params
    # yield 'svmq', SVMQ(), svmperf_params
    # yield 'svmkld', SVMKLD(), svmperf_params
    # yield 'svmnkld', SVMNKLD(), svmperf_params
    # yield 'svmmae', SVMAE(), svmperf_params
    # yield 'svmmrae', SVMRAE(), svmperf_params
    # yield 'hdy', HDy(newLR()), lr_params


def quantification_cuda_models():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Running QuaNet in {device}')
    learner = PCALR(**newLR().get_params())
    yield 'quanet', QuaNet(learner, SAMPLE_SIZE, checkpointdir=args.checkpointdir, device=device), lr_params


def quantification_ensembles():
    param_mod_sel = {
        'sample_size': SAMPLE_SIZE,
        'n_prevpoints': 21,
        'n_repetitions': 5,
        'verbose': False
    }
    common = {
        'max_sample_size': None,  # same as training set
        'n_jobs': ENSEMBLE_N_JOBS,
        'param_grid': lr_params,
        'param_mod_sel': param_mod_sel,
        'val_split': 0.4,
        'min_pos': 5
    }

    # hyperparameters will be evaluated within each quantifier of the ensemble, and so the typical model selection
    # will be skipped (by setting hyperparameters to None)
    hyper_none = None
    # yield 'epaccmaeave', EPACC(newLR(), optim='mae', policy='ave', **common), hyper_none
    # yield 'epaccmaeptr', EPACC(newLR(), optim='mae', policy='ptr', **common), hyper_none
    # yield 'epaccmaemae', EPACC(newLR(), optim='mae', policy='mae', **common), hyper_none
    yield 'ehdymaeds',  EHDy(newLR(), optim='mae', policy='ds', **common), hyper_none
    # yield 'ehdymaeptr', EHDy(newLR(), optim='mae', policy='ptr', **common), hyper_none
    # yield 'ehdymaemae', EHDy(newLR(), optim='mae', policy='mae', **common), hyper_none
    # yield 'ehdymaeave', EHDy(newLR(), optim='mae', policy='ave', **common), hyper_none


def evaluate_experiment(true_prevalences, estim_prevalences):
    print('\nEvaluation Metrics:\n' + '=' * 22)
    for eval_measure in [qp.error.mae, qp.error.mrae]:
        err = eval_measure(true_prevalences, estim_prevalences)
        print(f'\t{eval_measure.__name__}={err:.4f}')
    print()


def result_path(path, dataset_name, model_name, run, optim_loss):
    return os.path.join(path, f'{dataset_name}-{model_name}-run{run}-{optim_loss}.pkl')


def is_already_computed(dataset_name, model_name, run, optim_loss):
    return os.path.exists(result_path(args.results, dataset_name, model_name, run, optim_loss))


def save_results(dataset_name, model_name, run, optim_loss, *results):
    rpath = result_path(args.results, dataset_name, model_name, run, optim_loss)
    qp.util.create_parent_dir(rpath)
    with open(rpath, 'wb') as foo:
        pickle.dump(tuple(results), foo, pickle.HIGHEST_PROTOCOL)


def run(experiment):
    optim_loss, dataset_name, (model_name, model, hyperparams) = experiment
    if dataset_name in ['acute.a', 'acute.b', 'iris.1']: return

    collection = qp.datasets.fetch_UCILabelledCollection(dataset_name)
    for run, data in enumerate(qp.data.Dataset.kFCV(collection, nfolds=N_FOLDS, nrepeats=N_REPEATS)):
        if is_already_computed(dataset_name, model_name, run=run, optim_loss=optim_loss):
            print(f'result for dataset={dataset_name} model={model_name} loss={optim_loss} already computed.')
            return

        print(f'running dataset={dataset_name} model={model_name} loss={optim_loss}')
        # model selection (hyperparameter optimization for a quantification-oriented loss)
        if hyperparams is not None:
            model_selection = qp.model_selection.GridSearchQ(
                model,
                param_grid=hyperparams,
                sample_size=SAMPLE_SIZE,
                n_prevpoints=21,
                n_repetitions=5,
                error=optim_loss,
                refit=False,
                timeout=60 * 60,
                verbose=True
            )
            model_selection.fit(data.training)
            model = model_selection.best_model()
            best_params = model_selection.best_params_
        else:
            model.fit(data.training)
            best_params = {}

        # model evaluation
        true_prevalences, estim_prevalences = qp.evaluation.artificial_sampling_prediction(
            model,
            test=data.test,
            sample_size=SAMPLE_SIZE,
            n_prevpoints=21,
            n_repetitions=25,
            n_jobs=-1 if isinstance(model, qp.method.meta.Ensemble) else 1
        )
        test_true_prevalence = data.test.prevalence()

        evaluate_experiment(true_prevalences, estim_prevalences)
        save_results(dataset_name, model_name, run, optim_loss,
                     true_prevalences, estim_prevalences,
                     data.training.prevalence(), test_true_prevalence,
                     best_params)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run experiments for Tweeter Sentiment Quantification')
    parser.add_argument('results', metavar='RESULT_PATH', type=str,
                        help='path to the directory where to store the results')
    parser.add_argument('--svmperfpath', metavar='SVMPERF_PATH', type=str, default='./svm_perf_quantification',
                        help='path to the directory with svmperf')
    parser.add_argument('--checkpointdir', metavar='PATH', type=str, default='./checkpoint',
                        help='path to the directory where to dump QuaNet checkpoints')
    args = parser.parse_args()

    print(f'Result folder: {args.results}')
    np.random.seed(0)

    qp.environ['SVMPERF_HOME'] = args.svmperfpath

    optim_losses = ['mae', 'mrae']
    datasets = qp.datasets.UCI_DATASETS

    # models = quantification_models()
    # qp.util.parallel(run, itertools.product(optim_losses, datasets, models), n_jobs=N_JOBS)

    # models = quantification_cuda_models()
    # qp.util.parallel(run, itertools.product(optim_losses, datasets, models), n_jobs=CUDA_N_JOBS)

    models = quantification_ensembles()
    qp.util.parallel(run, itertools.product(optim_losses, datasets, models), n_jobs=1)
    # Parallel(n_jobs=1)(
    #     delayed(run)(experiment) for experiment in itertools.product(optim_losses, datasets, models)
    # )

    shutil.rmtree(args.checkpointdir, ignore_errors=True)