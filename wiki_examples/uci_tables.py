import quapy as qp
import numpy as np
from os import makedirs
import sys, os
import pickle
import argparse
from uci_common import nicename
from uci_experiments import result_path
from tabular import Table
from uci_common import SAMPLE_SIZE, N_FOLDS, N_REPEATS

tables_path = './tables_uci'
MAXTONE = 50  # sets the intensity of the maximum color reached by the worst (red) and best (green) results

makedirs(tables_path, exist_ok=True)

qp.environ['SAMPLE_SIZE'] = SAMPLE_SIZE


def save_table(path, table):
    print(f'saving results in {path}')
    with open(path, 'wt') as foo:
        foo.write(table)


def experiment_errors(path, dataset, method, run, loss):
    path = result_path(path, dataset, method, run, 'm'+loss if not loss.startswith('m') else loss)
    if os.path.exists(path):
        true_prevs, estim_prevs, _, _, _ = pickle.load(open(path, 'rb'))
        err_fn = getattr(qp.error, loss)
        errors = err_fn(true_prevs, estim_prevs)
        return errors
    return None



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate tables for Tweeter Sentiment Quantification')
    parser.add_argument('results', metavar='RESULT_PATH', type=str,
                        help='path to the directory where to store the results')
    args = parser.parse_args()

    datasets = qp.datasets.UCI_DATASETS
    datasets.remove('acute.a')
    datasets.remove('acute.b')
    datasets.remove('iris.1')
    evaluation_measures = [qp.error.ae] #, qp.error.rae]

    for i, eval_func in enumerate(evaluation_measures):
        eval_name = eval_func.__name__
        METHODS = ['cc', 'acc', 'pcc', 'pacc', 'paccc', 'sld', 'sldc', 'svmq', 'svmkld', 'svmnkld', 'svmm' + eval_name, 'hdy']#, 'quanet',
                       #, f'epaccm{eval_name}ptr', f'epaccm{eval_name}m{eval_name}']

        # Tables evaluation scores for the evaluation measure
        # ----------------------------------------------------
        # fill data table
        table = Table(benchmarks=datasets, methods=METHODS)
        for dataset in datasets:
            for method in METHODS:
                for run in range(N_FOLDS*N_REPEATS):
                    table.add(dataset, method, experiment_errors(args.results, dataset, method, run, eval_name))

        # write the latex table
        nmethods = len(METHODS)
        tabular = """
                \\resizebox{\\textwidth}{!}{%
                        \\begin{tabular}{|c||""" + ('c|' * nmethods) + '|' + """} \hline
                          & \multicolumn{""" + str(nmethods) + """}{c||}{Quantification methods} \\\\ \hline
                  """
        rowreplace={dataset: nicename(dataset) for dataset in datasets}
        colreplace={method: nicename(method, eval_name, side=True) for method in METHODS}

        tabular += table.latexTabular(benchmark_replace=rowreplace, method_replace=colreplace)
        tabular += 'Rank Average & ' + table.getRankTable().latexAverage()
        tabular += """
            \end{tabular}%
            }
        """

        rank_ave = table.getRankTable().latexAverage()
        print(rank_ave)

        save_table(f'{tables_path}/tab_results_{eval_name}.tex', tabular)

    print("[Done]")