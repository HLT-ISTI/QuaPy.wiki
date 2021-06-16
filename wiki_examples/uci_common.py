
SAMPLE_SIZE = 100

N_FOLDS = 5
N_REPEATS = 1

METHODS = ['cc', 'cc2', 'acc', 'acc2', 'pcc', 'pacc',
           'MAX', 'MS', 'MS2',
           'sldc',
           'svmmae',
           'hdy',
           'ehdymaeds']

nice = {
    'mae':'AE',
    'ae':'AE',
    'svmkld': 'SVM(KLD)',
    'svmnkld': 'SVM(NKLD)',
    'svmq': 'SVM(Q)',
    'svmae': 'SVM(AE)',
    'svmmae': 'SVM(AE)',
    'svmmrae': 'SVM(RAE)',
    'hdy': 'HDy',
    'sldc': 'SLD',
    'X': 'TSX',
    'T50': 'TS50',
    'ehdymaeds': 'E(HDy)$_\mathrm{DS}$',
    'Average': 'Average'
}


def nicerm(key):
    return '\mathrm{'+nice[key]+'}'


def nicename(method, eval_name=None, side=False):
    m = nice.get(method, method.upper())
    if eval_name is not None:
        m = m.replace('$$','')
    if side:
        m = '\side{'+m+'}'
    return m