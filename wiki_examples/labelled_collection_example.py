import quapy as qp
import quapy.functional as F

instances = [
    '1st positive document', '2nd positive document',
    'the only negative document',
    '1st neutral document', '2nd neutral document', '3rd neutral document'
]
labels = [2, 2, 0, 1, 1, 1]

data = qp.data.LabelledCollection(instances, labels)

print(F.strprev(data.prevalence(), prec=2))

sample_size = 10
prev = [0.4, 0.1, 0.5]
sample = data.sampling(sample_size, *prev)

print('instances:', sample.instances)
print('labels:', sample.classes)
print('prevalence:', F.strprev(sample.prevalence(), prec=2))

methods = []

#index = data.sampling_index(sample_size, *prev)
#for method in methods:
#    sample = data.sampling_from_index(index)
#    ...

for sample in data.artificial_sampling_generator(sample_size=100, n_prevalences=5):
    print(F.strprev(sample.prevalence(), prec=2))