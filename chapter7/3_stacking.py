from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

iris = datasets.load_iris()
X, y = iris.data[50:, [1, 2]], iris.target[50:]
le = LabelEncoder()
y = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    stratify=y,
                                                    test_size=0.4,
                                                    random_state=1)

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
                          C=0.1,
                          solver='lbfgs',
                          random_state=1,
                          tol=1e-5,
                          max_iter=100)

clf1_ = LogisticRegression(penalty='l2',
                          C=1,
                          solver='lbfgs',
                          random_state=1,
                          tol=1e-5,
                          max_iter=100)

clf2 = DecisionTreeClassifier(max_depth=1,
                              random_state=0,
                              criterion='gini')

clf3 = KNeighborsClassifier(n_neighbors=3,
                            p=2,
                            metric='minkowski')

clf4 = SVC(kernel='rbf', gamma='auto', C=0.01,
           random_state=0)

stcl = StackingClassifier(estimators=[
    ('clf1', clf1),
    ('clf2', clf2),
    ('clf3', clf3),
    ('clf4', clf4)
], final_estimator=clf1_, cv=10)

# stcl = stcl.fit(X_train, y_train)


clf_labels = ['Logistic Regression', 'Decision Tree', 'KNN', 'SVC', 'StackingClassifier']
print("CVS: \n")
for clf, label in zip([clf1, clf2, clf3, clf4, stcl], clf_labels):
    scores = cross_val_score(estimator=clf,
                             X=X_test,
                             y=y_test,
                             cv=10,
                             scoring='roc_auc')
    print("ROC AUC: %0.2f (+/- %0.2f) [%s]"
          % (scores.mean(), scores.std(), label))



