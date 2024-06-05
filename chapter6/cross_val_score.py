import pandas as pd

df = pd.read_csv(
    "/home/anton/PycharmProjects/pytorch_test1/Sebastian_Book/chapter6/wdbc.data",
    header=None)


from sklearn.preprocessing import LabelEncoder
X = df.loc[:, 2:].values
y = df.loc[:, 1].values
le = LabelEncoder()
y = le.fit_transform(y)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.20,
                                                    stratify=y,
                                                    random_state=1)



from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
pipe_lr = make_pipeline(StandardScaler(),
                        PCA(n_components=2),
                        LogisticRegression(random_state=1,
                                           solver='lbfgs',
                                           C=1,
                                           ))


from sklearn.model_selection import cross_val_score
import numpy as np
import time

a = time.time()
scores = cross_val_score(estimator=pipe_lr,
                         X=X_train,
                         y=y_train,
                         cv=10,
                         n_jobs=1)
# print("sec::: ", time.time() - a)
# print(scores)
print("mean: %.3f , std: %.3f " % (np.mean(scores), np.std(scores)))

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
gs = GridSearchCV(estimator=DecisionTreeClassifier(
    random_state=0),
param_grid=[{'max_depth':[1,2,3,4,5,6,7,None]}],
scoring='accuracy', cv=2)

scores = cross_val_score(gs, X_train, y_train,
                         scoring='accuracy', cv=5)
print('accuracy %.3f +/- %.3f' % (np.mean(scores),
      np.std(scores)))

from sklearn.svm import SVC
pipe_svc = make_pipeline(StandardScaler(),
                         SVC(random_state=1))

from sklearn.metrics import confusion_matrix
pipe_svc.fit(X_train, y_train)
y_pred = pipe_svc.predict(X_test)
confmat = confusion_matrix(y_true=y_test, y_pred=y_pred)
print(confmat)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(2.5, 2.5))
ax.matshow(confmat, cmap=plt.cm.Blues, alpha=0.3)
for i in range(confmat.shape[0]):
    for j in range(confmat.shape[1]):
        ax.text(x=j, y=i, s=confmat[i, j], va='center', ha='center')

plt.xlabel('Predicted label')
plt.ylabel('True label')

plt.tight_layout()
#plt.savefig('images/06_09.png', dpi=300)
plt.show()

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score, f1_score

print('Precision(сколько из предсказанных как 1 действительно 1): %.3f' % precision_score(y_true=y_test, y_pred=y_pred))
print('Recall(сколько из всех 1 угадано как 1): %.3f' % recall_score(y_true=y_test, y_pred=y_pred))
print('F1(среднее между Precision и Recall): %.3f' % f1_score(y_true=y_test, y_pred=y_pred))



































