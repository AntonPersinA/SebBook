import pandas as pd
df_wine = pd.read_csv("/home/anton/PycharmProjects/pytorch_test1/Sebastian_Book/chapter7/wine.data",
                      header=None)
df_wine.columns = ['Class label', 'Alcohol', 'Malic acid', 'Ash',
                   'Alcalinity of ash', 'Magnesium', 'Total phenols',
                   'Flavanoids', 'Nonflavanoid phenols', 'Proanthocyanins',
                   'Color intensity', 'Hue', 'OD280/OD315 of diluted wines',
                   'Proline']

df_wine = df_wine[df_wine['Class label'] != 1]
y = df_wine['Class label'].values
X = df_wine[['Alcohol', "OD280/OD315 of diluted wines"]].values

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

le = LabelEncoder()
y = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    random_state=1,
                                                    stratify=y)


from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
sc = sc.fit(X_train)
X_train = sc.transform(X_train)
X_test = sc.transform(X_test)



from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import cross_val_score

clf1 = LogisticRegression(penalty='l2',
                          C=1,
                          solver='lbfgs',
                          random_state=1,
                          tol=1e-3,
                          max_iter=30)

clf2 = DecisionTreeClassifier(max_depth=3,
                              random_state=0,
                              criterion='gini')

clf3 = KNeighborsClassifier(n_neighbors=3,
                            p=1,
                            metric='minkowski')

clf4 = SVC(kernel='rbf', gamma=0.1, C=0.01,
           random_state=0)

t = 3
array1 = [("clf1%d" %i, clf1) for i in range(t)]

array2 = [("clf2%d" %i, clf2) for i in range(int(t))]

array3 = [("clf3%d" %i, clf3) for i in range(t)]

array4 = [("clf4%d" %i, clf4) for i in range(t)]

array = []
array += array1
array += array2
array += array3
array += array4



clf_ = LogisticRegression(penalty='l2',
                          C=0.1,
                          solver='lbfgs',
                          random_state=1,
                          tol=1e-4,
                          max_iter=1000)


stcl = StackingClassifier(estimators=array, final_estimator=clf_, cv=5, n_jobs=-1)



# scores = cross_val_score(estimator=stcl,
#                          X=X_test,
#                          y=y_test,
#                          cv=10,
#                          scoring='roc_auc')
#
# print("ROC AUC: %0.2f (+/- %0.2f) [StackingClassifier]"
#       % (scores.mean(), scores.std()))


clf_labels = ['Logistic Regression', 'Decision Tree', 'KNN', 'SVC', 'StackingClassifier']
print("CVS: \n")
for clf, label in zip([clf1, clf2, clf3, clf4, stcl], clf_labels):
    scores = cross_val_score(estimator=clf,
                             X=X_test,
                             y=y_test,
                             cv=5,
                             scoring='roc_auc')
    print("ROC AUC: %0.2f (+/- %0.2f) [%s]"
          % (scores.mean(), scores.std(), label))



from sklearn.metrics import accuracy_score
stcl = stcl.fit(X_train, y_train)
y_train_pred = stcl.predict(X_train)
y_test_pred = stcl.predict(X_test)

bag_train = accuracy_score(y_train, y_train_pred)
bag_test = accuracy_score(y_test, y_test_pred)
print('Bagging image500/test accuracies %.3f/%.3f'
      % (bag_train, bag_test))







