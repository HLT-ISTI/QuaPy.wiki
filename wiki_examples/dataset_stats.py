import quapy as qp

"""
tab = ['| Dataset | classes | train size | test size  | train prev | test prev | type |',
       '|---|:---:|:---:|:---:|:---:|:---:|---| ']
for datasetname in qp.datasets.REVIEWS_SENTIMENT_DATASETS:
    data = qp.datasets.fetch_reviews(datasetname)
    stats = data.stats()
    tr, te = stats['train'], stats['test']
    datatype = 'text'
    tab.append('| '+' | '.join(str(x) for x in [data.name, tr['classes'], tr['instances'],  tr['prevs'], te['prevs'], datatype]) + ' |')
print('\n'.join(tab))

"""
tab = ['| Dataset | classes | train size | test size | features | train prev | test prev | type |',
       '|---|:---:|:---:|:---:|:---:|:---:|:---:|---| ']
for datasetname in qp.datasets.TWITTER_SENTIMENT_DATASETS_TEST:
    #data = qp.datasets.fetch_reviews(datasetname)
    data = qp.datasets.fetch_twitter(datasetname, pickle=True)
    stats = data.stats()
    tr, te = stats['train'], stats['test']
    datatype = 'sparse'
    tab.append('| '+' | '.join(str(x) for x in [data.name, tr['classes'], tr['instances'], te['instances'], te['features'], tr['prevs'], te['prevs'], datatype]) + ' |')
print('\n'.join(tab))

tab = ['| Dataset | classes | instances | features | prev | type |',
       '|---|:---:|:---:|:---:|:---:|---| ']
for datasetname in qp.datasets.UCI_BINARY_DATASETS:
    data = qp.datasets.fetch_UCIBinaryLabelledCollection(datasetname)
    stats = data.stats()
    datatype = 'dense'
    tab.append('| '+' | '.join(str(x) for x in [datasetname, stats['classes'], stats['instances'], stats['features'], stats['prevs'], datatype]) + ' |')

print('\n'.join(tab))
