import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


df_wine = pd.read_csv('https://archive.ics.uci.edu/'
                      'ml/machine-learning-databases/wine/wine.data',
                      header=None)

df_wine.columns = ['Метка класса', 'Алкоголь', 'Яблочная кислота', 'Зола',
                   'Щелочность золы', 'Магний', 'Всего фенолов',
                   'Флавоноиды', 'Нефлавонодные фенолы', 'Проантоцианидины',
                   'Интенсивность света', 'Оттенок', 'OD280/OD315 разбавленных вин',
                   'Пролин']


X, y = df_wine.iloc[:, 1:].values, df_wine.iloc[:, 0].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                    random_state=0, stratify=y)

from sklearn.preprocessing import StandardScaler
stdsc = StandardScaler()
X_train_std = stdsc.fit_transform(X_train)
X_test_std = stdsc.transform(X_test)




from sklearn.ensemble import RandomForestClassifier

feat_labels = df_wine.columns[1:]
forest = RandomForestClassifier(n_estimators=200,
                                random_state=1)

forest.fit(X_train, y_train)
importances = forest.feature_importances_

indices = np.argsort(importances)[::-1]

import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

sfm = SelectFromModel(forest, threshold=0.1, prefit=True)
X_train_selected = sfm.transform(X_train)
X_test_selected = sfm.transform(X_test)
print("Numders of features: ", X_train_selected.shape[1])

for f in range(X_train_selected.shape[1]):
    print("%2d) %-*s %f" % (f + 1, 30,
                            feat_labels[indices[f]],
                            importances[indices[f]]))

from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(penalty='l2',
                        solver='lbfgs',
                        multi_class='ovr',
                        random_state=0,
                        C=0.5,
                        max_iter=500)
lr.fit(X_train_selected, y_train)

print(lr.score(X_train_selected, y_train))
print(lr.score(X_test_selected, y_test))







