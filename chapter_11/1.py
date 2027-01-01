from sklearn.datasets import make_blobs
from sklearn.datasets import make_moons

X, y = make_moons(n_samples=150,
                  noise=0.05,
                  random_state=0)

import matplotlib.pyplot as plt
plt.scatter(X[:, 0],
            X[:, 1],
            c='blue',
            marker='o',
            edgecolor='black',
            s=50)
plt.grid()
plt.tight_layout()
plt.legend(loc='best')
plt.show()


a = 0.6
X, y = make_blobs(n_samples=150,
                  n_features=2,
                  centers=3,
                  cluster_std=a,
                  shuffle=True,
                  random_state=0)


plt.scatter(X[:, 0],
            X[:, 1],
            c='blue',
            marker='o',
            edgecolor='black',
            s=50,
            label="cluster_std=%.2f" % (a))
plt.grid()
plt.tight_layout()
plt.legend(loc='best')
# plt.show()

from sklearn.cluster import KMeans
km = KMeans(n_clusters=3,
            init='k-means++', #init='random'
            n_init=10,
            max_iter=1,
            tol=1e-04,
            random_state=0)
y_km = km.fit_predict(X)



plt.scatter(X[y_km == 0, 0],
            X[y_km == 0, 1],
            s=50, c='lightgreen',
            marker='s', edgecolor='black',
            label='Cluster 1')
plt.scatter(X[y_km == 1, 0],
            X[y_km == 1, 1],
            s=50, c='orange',
            marker='o', edgecolor='black',
            label='Cluster 2')
plt.scatter(X[y_km == 2, 0],
            X[y_km == 2, 1],
            s=50, c='lightblue',
            marker='v', edgecolor='black',
            label='Cluster 3')
plt.scatter(km.cluster_centers_[:, 0],
            km.cluster_centers_[:, 1],
            s=250, marker='*',
            c='red', edgecolor='black',
            label='Centroids')
plt.legend(scatterpoints=1)
plt.grid()
plt.tight_layout()
#plt.savefig('images/11_02.png', dpi=300)
# plt.show()





# ниже что называется метод локтя
print("Искажение: %.2f" % km.inertia_)


distortions = []
for i in range(1, 11):
    km = KMeans(n_clusters=i,
                init='k-means++',
                max_iter=300,
                random_state=0)
    km.fit(X)
    distortions.append(km.inertia_) #Значение SSE для данного количества кластеров

plt.plot(range(1, 11), distortions, marker='o', label="метод локтя")
plt.legend(loc='best')
plt.xlabel('Number of clusters')
plt.ylabel('Искажение(почти SSE, смотри стр 428)')
plt.tight_layout()
#plt.savefig('images/11_03.png', dpi=300)
# plt.show()



























