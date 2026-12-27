import numpy as np
import pytest
from clusteval import clusteval
from clusteval.dbindex import _dbindex_score


def test_dbindex_two_clusters_matches_hand_calculation():
    X = np.array([[-1.], [1.], [9.], [11.]])
    labels = np.array([-4, -4, 17, 17])

    # Both clusters have mean distance 1 from their centers, which are 10 apart.
    assert _dbindex_score(X, labels) == pytest.approx((1. + 1.) / 10.)


def test_dbindex_fit_selects_cluster_count_from_cluster_maxima():
    X = np.array([[-1.], [1.], [3.], [5.], [9.], [11.]])
    model = clusteval(evaluate='dbindex', linkage='ward', min_clust=2,
                      max_clust=4, verbose='warning')

    results = model.fit(X)

    np.testing.assert_array_equal(results['score']['clusters'], [2, 3])
    # The three-cluster worst similarities are 1/2, 1/2 and 1/3.
    np.testing.assert_allclose(results['score']['score'], [3. / 8., 4. / 9.])
    assert np.unique(results['labx']).size == 2
