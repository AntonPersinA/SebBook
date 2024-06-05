import numpy as np
import re
from nltk.corpus import stopwords
stop = stopwords.words('english')

def tokenizer(text):
    text = re.sub('<[^>]*>', '', text)
    emoticons = re.findall('(?::|;|=)(?:-)?(?:\)|\(|D|P)', text)
    text = re.sub('[\W]+', ' ', text.lower()) + ' '.join(emoticons).replace('-', '')
    tokenized = [w for w in text.split() if w not in stop]
    return tokenized

def stream_docs(path):
    with open(path, 'r', encoding='utf-8') as csv:
        next(csv)
        for line in csv:
            text, label = line[:-3], int(line[-2])
            yield text, label

# print(next(stream_docs('movie_data.csv')))

def get_minibatch(doc_streaam, size):
    docs, y = [], []
    try:
        for _ in range(size):
            text, label = next(doc_streaam)
            docs.append(text)
            y.append(label)
    except StopIteration:
        return None, None
    return docs, y

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
vect = HashingVectorizer(decode_error='ignore',
                         n_features=2**21,
                         preprocessor=None,
                         tokenizer=tokenizer)
clf = SGDClassifier(loss='log_loss',
                    random_state=1)
doc_stream = stream_docs(path='movie_data.csv')



import pyprind
iter = 15
pbar = pyprind.ProgBar(iter)
classes = np.array([0, 1])
for _ in range(iter):
    X_train, y_train = get_minibatch(doc_stream, int(45000/iter))
    if not X_train:
        break
    X_train = vect.transform(X_train)
    clf.partial_fit(X_train, y_train, classes=[classes])
    pbar.update(1)

X_test, y_test = get_minibatch(doc_stream, 5000)
X_test = vect.transform(X_test)
print('accuracy: %.3f' % clf.score(X_test, y_test))
clf.partial_fit(X_test, y_test)

import pickle
import os

dest = os.path.join('movieclassifier', 'pkl_objects')
if not os.path.exists(dest):
    os.makedirs(dest)

pickle.dump(stop, open(os.path.join(dest, 'stopwords.pkl'), 'wb'), protocol=4)
pickle.dump(clf, open(os.path.join(dest, 'classifier.pkl'), 'wb'), protocol=4)


from shutil import copyfile
import time
orig_path = os.path.join(
    'movieclassifier', 'pkl_objects', "classifier.pkl"
)
backup_path = os.path.join(
    'movieclassifier', 'pkl_objects', "classifier_%s.pkl" % time.strftime("%Y%m%d-%H%M%S")
)

copyfile(orig_path, backup_path)































































