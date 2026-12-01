import pandas as pd
import pytest

from src.cluster.archetypes import fit_kmeans
from src.common.exceptions import InvalidParameterError


def test_kmeans_separates_two_clear_groups():
    features = pd.DataFrame({
        "x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2],
        "y": [0.1, 0.0, 0.2, 10.1, 10.0, 10.2],
    })

    model = fit_kmeans(features, k=2)
    labels = model.labels_

    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4] == labels[5]
    assert labels[0] != labels[3]


@pytest.mark.parametrize("k", [0, 3, True])
def test_kmeans_rejects_invalid_group_counts(k):
    features = pd.DataFrame({"x": [0.0, 1.0]})

    with pytest.raises(InvalidParameterError):
        fit_kmeans(features, k=k)