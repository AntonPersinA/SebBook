from sklearn.datasets import make_moons, make_circles

noise = 0.05
X, y = make_moons(n_samples=200,
                  noise=noise, random_state=0)

# from sklearn.datasets import make_blobs
# a = 0.2
# X, y = make_blobs(n_samples=200,
#                   n_features=2,
#                   centers=2,
#                   cluster_std=a,
#                   shuffle=True,
#                   random_state=0)

from matplotlib import pyplot as plt
plt.scatter(X[:, 0], X[:, 1], label="dataset, noise = %.3f" % noise)
plt.tight_layout()
plt.legend()
plt.show()


from sklearn.cluster import KMeans, AgglomerativeClustering
f, (ax1, ax2) = plt.subplots(1, 2, figsize = (8, 3))
km = KMeans(n_clusters = 2,
            random_state=0)
y_km = km.fit_predict(X)
ax1.scatter(X[y_km == 0, 0],
            X[y_km == 0, 1],
            c='lightblue',
            edgecolors='black',
            marker='o', s=40,
            label='cluster 1')

ax1.scatter(X[y_km == 1, 0],
            X[y_km == 1, 1],
            c='red',
            edgecolors='black',
            marker='s', s=40,
            label='cluster 2')

ax1.set_title('KMeans clustering')
ac = AgglomerativeClustering(
    n_clusters=2,
    metric="euclidean",
    linkage="complete"
)

y_ac = ac.fit_predict(X)
ax2.scatter(X[y_ac == 0, 0],
            X[y_ac == 0, 1],
            c='lightblue',
            edgecolors='black',
            marker='o', s=40,
            label='cluster 1')

ax2.scatter(X[y_ac == 1, 0],
            X[y_ac == 1, 1],
            c='red',
            edgecolors='black',
            marker='s', s=40,
            label='cluster 2')

ax2.set_title("Agglomerative clustering")
plt.legend()
plt.tight_layout()
plt.show()






from sklearn.cluster import DBSCAN
db = DBSCAN(eps=0.3,
            min_samples=5,
            metric='euclidean')
y_db = db.fit_predict(X)

plt.scatter(X[y_db == 0, 0],
            X[y_db == 0, 1],
            c='lightblue',
            edgecolors='black',
            marker='o', s=40,
            label='cluster 1')

plt.scatter(X[y_db == 1, 0],
            X[y_db == 1, 1],
            c='red',
            edgecolors='black',
            marker='s', s=40,
            label='cluster 2')

plt.scatter(X[y_db == -1, 0],
            X[y_db == -1, 1],
            c='black',
            edgecolors='black',
            marker='s', s=40,
            label='никуда не определил')

plt.suptitle("DBSCAN clustering")
plt.legend()
plt.tight_layout()
plt.show()







import numpy as np
from matplotlib import cm
from sklearn.metrics import silhouette_samples
def plt_silhouette(X, y, metric='euclidean', label=" "):
    cluster_labels = np.unique(y)
    n_clusters = cluster_labels.shape[0]
    silhouette_vals = silhouette_samples(X, y, metric='euclidean')
    y_ax_lower, y_ax_upper = 0, 0
    yticks = []
    for i, c in enumerate(cluster_labels):
        c_silhouette_vals = silhouette_vals[y == c]
        c_silhouette_vals.sort()
        y_ax_upper += len(c_silhouette_vals)
        color = cm.jet(float(i) / n_clusters)
        plt.barh(range(y_ax_lower, y_ax_upper), c_silhouette_vals, height=1.0,
                 edgecolor='none', color=color)

        yticks.append((y_ax_lower + y_ax_upper) / 2.)
        y_ax_lower += len(c_silhouette_vals)

    silhouette_avg = np.mean(silhouette_vals)
    plt.axvline(silhouette_avg, color="red", linestyle="--", label=label)

    plt.yticks(yticks, cluster_labels + 1)
    plt.ylabel('Cluster')
    plt.xlabel('Silhouette coefficient(Коэффицент силуэтов)')
    if (label != " "):
        plt.legend()
    plt.tight_layout()
    # plt.savefig('images/11_04.png', dpi=300)
    plt.show()

plt_silhouette(X, y_km, label="KMeans silhouette")
plt_silhouette(X, y_ac, label="Agglomerative silhouette")
plt_silhouette(X, y_db, label="DBSCAN silhouette")

# print(y_db[:10])





