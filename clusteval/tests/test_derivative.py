import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
import clusteval.derivative as derivative


def _blobs(n_clusters):
    # Well separated clusters, on a circle
    angle = 2 * np.pi * np.arange(n_clusters) / n_clusters
    centers = 20 * np.c_[np.cos(angle), np.sin(angle)]
    return make_blobs(n_samples=200, centers=centers, cluster_std=0.5, random_state=1)


def test_derivative_does_not_change_linkage():
    X, _ = _blobs(4)
    Z = linkage(X, method='ward')
    Z_before = Z.copy()
    derivative.fit(X, Z=Z, max_clust=10)
    assert np.array_equal(Z, Z_before)


@pytest.mark.parametrize('n_clusters', [4, 5])
def test_derivative_labels(n_clusters):
    X, y = _blobs(n_clusters)
    results = derivative.fit(X, max_clust=10)
    assert len(np.unique(results['labx']))==n_clusters
    assert adjusted_rand_score(y, results['labx'])==1
