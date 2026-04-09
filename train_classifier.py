import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm


with open('./data.pickle', 'rb') as dataset_file:
    data_dict = pickle.load(dataset_file)

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])
class_names = data_dict.get('class_names', sorted(set(labels.tolist())))

x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    shuffle=True,
    stratify=labels,
    random_state=42,
)

num_trees = 100
model = RandomForestClassifier(warm_start=True, random_state=42)

for tree_count in tqdm(range(1, num_trees + 1), desc='Training random forest', unit='tree'):
    model.n_estimators = tree_count
    model.fit(x_train, y_train)

y_predict = model.predict(x_test)

score = accuracy_score(y_predict, y_test)

print('{}% of samples were classified correctly !'.format(score * 100))

with open('model.p', 'wb') as model_file:
    pickle.dump({'model': model, 'class_names': class_names}, model_file)
