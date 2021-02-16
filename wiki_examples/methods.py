
import quapy as qp
import quapy.functional as F
from sklearn.svm import LinearSVC

#dataset = qp.datasets.fetch_twitter('hcr', pickle=True)
#training = dataset.training
#test = dataset.test

# instantiate a classifier learner, in this case a SVM
#svm = LinearSVC()

# instantiate a Classify & Count with the SVM
# (an alias is found in qp.method.aggregative.ClassifyAndCount
#model = qp.method.aggregative.CC(svm)
#model.fit(training)
#estim_prevalence = model.quantify(test.instances)

#print(F.strprev(estim_prevalence))

# instantiate a Adjusted Classify & Count with the SVM
# (an alias is found in qp.method.aggregative.AdjustedClassifyAndCount
#model = qp.method.aggregative.ACC(svm)
#model.fit(training, val_split=5)
#estim_prevalence = model.quantify(test.instances)

#print(F.strprev(estim_prevalence))

# model = qp.method.aggregative.PCC(svm)
# model.fit(training)
# estim_prevalence = model.quantify(test.instances)
# print(model.learner)
#
# print(F.strprev(estim_prevalence))
#
# import quapy as qp
# from sklearn.linear_model import LogisticRegression
#
# dataset = qp.datasets.fetch_twitter('hcr', pickle=True)
#
# model = qp.method.aggregative.EMQ(LogisticRegression())
# model.fit(dataset.training)
# estim_prevalence = model.quantify(dataset.test.instances)
# print(model.learner)
#
# print(F.strprev(estim_prevalence))


# import quapy as qp
# from sklearn.linear_model import LogisticRegression
#
# dataset = qp.datasets.fetch_reviews('hp', pickle=True)
# qp.data.preprocessing.text2tfidf(dataset, min_df=5, inplace=True)
#
# model = qp.method.aggregative.HDy(LogisticRegression())
# model.fit(dataset.training)
# estim_prevalence = model.quantify(dataset.test.instances)


# import quapy as qp
# from sklearn.linear_model import LogisticRegression
#
# dataset = qp.datasets.fetch_reviews('hp', pickle=True)
# qp.data.preprocessing.text2tfidf(dataset, min_df=5, inplace=True)
#
# # you can either set the path to your custom svm_perf_quantification implementation
# # in the environment variable, or as an argument to the constructor of ELM
# qp.environ['SVMPERF_HOME'] = './path/to/svm_perf_quantification'
#
# # assign an alias to your custom loss and the id you have assigned to it
# svmperf = qp.classification.svmperf.SVMperf
# svmperf.valid_losses['mycustomloss'] = 28
#
# # instantiate the ELM method indicating the loss
# model = qp.method.aggregative.ELM(loss='mycustomloss')

import quapy as qp
from quapy.method.aggregative import SVMQ, OneVsAll

# load a single-label dataset (this one contains 3 classes)
dataset = qp.datasets.fetch_twitter('hcr', pickle=True)

# let qp know where svmperf is
qp.environ['SVMPERF_HOME'] = '../svm_perf_quantification'

model = OneVsAll(SVMQ(), n_jobs=-1)  # run them on parallel
model.fit(dataset.training)
estim_prevalence = model.quantify(dataset.test.instances)