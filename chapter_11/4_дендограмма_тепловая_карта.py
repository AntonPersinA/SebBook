import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

np.random.seed(123)
variables = ["X", 'Y', 'Z']
labels = ['ID_0', 'ID_1', 'ID_2', 'ID_3', 'ID_4']
X = np.random.random_sample([5, 3]) * 10
df = pd.DataFrame(X, columns=variables, index=labels)

# print(df)

from scipy.spatial.distance import pdist, squareform

row_dist = pd.DataFrame(squareform(pdist(X, metric='minkowski', p=2)),
                        columns=labels, index=labels)
# print(row_dist)

from scipy.cluster.hierarchy import linkage

row_clusters = linkage(df.values, method='complete',
                       metric='euclidean')
# print(pd.DataFrame(row_clusters,
#                    columns=['row label 1', 'row label 2',
#                             'distance', 'items in clust.'],
#                    index=['cluster %d' % (i + 1)
#                           for i in range(row_clusters.shape[0])])
# )

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

fig = plt.figure(figsize=(10, 10), facecolor='white')
axd = fig.add_axes([0.09, 0.1, 0.2, 0.6])
row_dendr = dendrogram(row_clusters,
                       orientation='left')

df_rowclust = df.iloc[row_dendr['leaves'][::-1]]
print(df_rowclust)

axm = fig.add_axes([0.23, 0.1, 0.6, 0.6])
cax = axm.matshow(df_rowclust, cmap='hot_r', interpolation='nearest')



axd.set_xticks([])
axd.set_yticks([])

# remove axes spines from dendrogram
for i in axd.spines.values():
    i.set_visible(False)

fig.colorbar(cax)
axm.set_xticklabels([''] + list(df_rowclust.columns))
axm.set_yticklabels([''] + list(df_rowclust.index))

#plt.savefig('images/11_12.png', dpi=300)
plt.show()






















