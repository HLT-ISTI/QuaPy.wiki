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
    evaluation_measures = [qp.error.ae] #, qp.error.rae]

    for i, eval_func in enumerate(evaluation_measures):
        eval_name = eval_func.__name__
        methods = ['cc', 'acc', 'pcc', 'pacc', 'sld', 'svmq', 'svmkld', 'svmnkld', 'svmm' + eval_name, 'hdy']#, 'quanet',
                       #, f'epaccm{eval_name}ptr', f'epaccm{eval_name}m{eval_name}']

        # Tables evaluation scores for the evaluation measure
        # ----------------------------------------------------
        # fill data table
        table = Table(benchmarks=datasets, methods=methods)
        for dataset in datasets:
            for method in methods:
                for run in range(N_FOLDS*N_REPEATS):
                    table.add(dataset, method, experiment_errors(args.results, dataset, method, run, eval_name))

        # write the latex table
        nmethods = len(methods)
        tabular = """
                \\resizebox{\\textwidth}{!}{%
                        \\begin{tabular}{|c||""" + ('c|' * nmethods) + '|' + """} \hline
                          & \multicolumn{""" + str(nmethods) + """}{c||}{Quantification methods} \\\\ \hline
                  """
        rowreplace={dataset: nicename(dataset) for dataset in datasets}
        colreplace={method: nicename(method, eval_name, side=True) for method in methods}

        tabular += table.latexTabular(benchmark_replace=rowreplace, method_replace=colreplace)
        tabular += """
            \end{tabular}%
            }
        """

        save_table(f'{tables_path}/tab_results_{eval_name}.tex', tabular)

        # Tables ranks for the evaluation metric
        # ----------------------------------------------------

        # fill the data table
        ranktable = Table(benchmarks=datasets, methods=methods, missing='--')
        for dataset in datasets:
            for method in methods:
                ranktable.add(dataset, method, values=table.get(dataset, method, 'rank'))

        # write the latex table
        tabular = """
        \\resizebox{\\textwidth}{!}{%
        \\begin{tabular}{|c||""" + ('c|' * nmethods) + """} \hline
              & \multicolumn{""" + str(nmethods) + """}{c|}{Quantification Methods}  \\\\ \hline
        """
        for method in methods:
            tabular += ' & ' + nicename(method, eval_name, side=True)
        tabular += "\\\\\hline\n"

        for dataset in datasets:
            tabular += nicename(dataset) + ' '
            for method in methods:
                newrank = ranktable.get(dataset, method)
                if newrank != '--':
                    newrank = f'{int(newrank)}'
                color = ranktable.get_color(dataset, method)
                if color == '--':
                    color = ''
                tabular += ' & ' + f'{newrank}' + color
            tabular += '\\\\\hline\n'
        tabular += '\hline\n'

        tabular += 'Average '
        for method in methods:
            newrank = ranktable.get_average(method)
            if newrank != '--':
                newrank = f'{newrank:.1f}'
            color = ranktable.get_average(method, 'color')
            if color == '--':
                color = ''
            tabular += ' & ' + f'{newrank}' + color
        tabular += '\\\\\hline\n'
        tabular += """
        \end{tabular}%
        }
        """

        save_table(f'{tables_path}/tab_rank_{eval_name}.new.tex', tabular)

    print("[Done]")