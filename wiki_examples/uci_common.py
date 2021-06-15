
SAMPLE_SIZE = 100

N_FOLDS = 5
N_REPEATS = 1

METHODS = ['cc', 'acc', 'pcc', 'pacc',
           'MAX', 'MS', 'MS2', 'T50', 'X',
           'sldc',
           'svmmae',
           'hdy', 'ehdymaeds']  # , 'quanet',
# , f'epaccm{eval_name}ptr', f'epaccm{eval_name}m{eval_name}']


nice = {
    'mae':'AE',
    'mrae':'RAE',
    'ae':'AE',
    'rae':'RAE',
    'svmkld': 'SVM(KLD)',
    'svmnkld': 'SVM(NKLD)',
    'svmq': 'SVM(Q)',
    'svmae': 'SVM(AE)',
    'svmnae': 'SVM(NAE)',
    'svmmae': 'SVM(AE)',
    'svmmrae': 'SVM(RAE)',
    'quanet': 'QuaNet',
    'hdy': 'HDy',
    'sld': 'sld$_\mathrm{noC}$',
    'sldc': 'SLD',
    'X': 'TSX',
    'T50': 'TS50',
    'dys': 'DyS',
    'epaccmaeptr': 'E(PACC)$_\mathrm{Ptr}$',
    'epaccmaemae': 'E(PACC)$_\mathrm{AE}$',
    'epaccmraeptr': 'E(PACC)$_\mathrm{Ptr}$',
    'epaccmraemrae': 'E(PACC)$_\mathrm{RAE}$',
    'ehdymaeds': 'E(HDy)$_\mathrm{DS}$',
    'svmperf':'',
    'Average': 'Average'
}


def nicerm(key):
    return '\mathrm{'+nice[key]+'}'


def nicename(method, eval_name=None, side=False):
    m = nice.get(method, method.upper())
    if eval_name is not None:
        #o = '$^{' + nicerm(eval_name) + '}$'
        o = ''
        m = (m+o).replace('$$','')
    if side:
        m = '\side{'+m+'}'
    return m