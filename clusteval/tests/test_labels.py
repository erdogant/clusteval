import numpy as np
import pytest
from sklearn.datasets import make_blobs
import clusteval.dbindex as dbindex
import clusteval.silhouette as silhouette


@pytest.mark.parametrize('method', [silhouette, dbindex])
@pytest.mark.parametrize('cluster', ['agglomerative', 'kmeans'])
def test_labels_start_at_zero(method, cluster):
    X, _ = make_blobs(n_samples=150, centers=[[0, 0], [20, 0], [0, 20]], cluster_std=0.5, random_state=1)
    results = method.fit(X, cluster=cluster, max_clust=6)
    # -1 is the label for noise
    assert sorted(np.unique(results['labx']))==[0, 1, 2]
