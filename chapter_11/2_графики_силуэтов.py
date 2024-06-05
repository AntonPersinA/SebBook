from sklearn.datasets import make_blobs
abcd = 0.5
X, y = make_blobs(n_samples=150,
                  n_features=2,
                  centers=3,
                  cluster_std=abcd,
                  shuffle=True,
                  random_state=0)

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import numpy as np
from sklearn.metrics import silhouette_score

distortions = []
for i in range(2, 11):
    km = KMeans(n_clusters=i,
                init='k-means++',
                max_iter=300,
                random_state=0)
    y_km = km.fit_predict(X)
    a = silhouette_score(X, y_km,
                         metric='euclidean',
                         random_state=0)

    distortions.append(a)

plt.plot(range(2, 11), distortions, marker='o', label='cluster_std %.3f' % abcd)
plt.xlabel('Number of clusters')
plt.ylabel('среднее по всем кожф силуэта образца')
plt.tight_layout()
plt.legend(loc='best')
#plt.savefig('images/11_03.png', dpi=300)
plt.show()








from matplotlib import cm
from sklearn.metrics import silhouette_samples

km = KMeans(n_clusters=3,
            init='k-means++',
            max_iter=300,
            random_state=0,
            n_init=10,
            tol=1e-04)
y_km = km.fit_predict(X)


#Ниже считается график силуэтов, в 6_DBSCAN я сделал функцию для этого отдельную
cluster_labels = np.unique(y_km)
n_clusters = cluster_labels.shape[0]
silhouette_vals = silhouette_samples(X, y_km, metric='euclidean')
y_ax_lower, y_ax_upper = 0, 0
yticks = []
for i, c in enumerate(cluster_labels):
    c_silhouette_vals = silhouette_vals[y_km == c]
    c_silhouette_vals.sort()
    y_ax_upper += len(c_silhouette_vals)
    color = cm.jet(float(i) / n_clusters)
    plt.barh(range(y_ax_lower, y_ax_upper), c_silhouette_vals, height=1.0,
             edgecolor='none', color=color)

    yticks.append((y_ax_lower + y_ax_upper) / 2.)
    y_ax_lower += len(c_silhouette_vals)

silhouette_avg = np.mean(silhouette_vals)
plt.axvline(silhouette_avg, color="red", linestyle="--")

plt.yticks(yticks, cluster_labels + 1)
plt.ylabel('Cluster')
plt.xlabel('Silhouette coefficient(Коэффицент силуэтов)')

plt.tight_layout()
# plt.savefig('images/11_04.png', dpi=300)
plt.show()



















