import numpy as np
import pytest

import compass2d.directions


def fitted() -> compass2d.directions.Directions:
    rng = np.random.default_rng(0)
    return compass2d.directions.Directions(
        pca_components=rng.normal(size=(2, 4)),
        pca_mean=rng.normal(size=4),
        pca_explained_variance=np.ones(2),
        svm_w=rng.normal(size=4),
    )


def test_the_directions_callers_name_their_methods_after_keep_their_order() -> None:
    assert list(compass2d.directions.DIRECTIONS)[:2] == ["pca", "svm"]


def test_every_registered_direction_gives_one_delta_per_cell_and_channel() -> None:
    jacobians = np.random.default_rng(1).normal(size=(3, 4))
    for direction in compass2d.directions.DIRECTIONS:
        delta = compass2d.directions.cell_deltas(direction, jacobians, fitted())
        assert delta.shape == jacobians.shape, direction


def test_an_unknown_or_repeated_direction_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown direction: 'lda'; known: pca, svm"):
        compass2d.directions.cell_deltas("lda", np.zeros((1, 4)), fitted())
    with pytest.raises(ValueError, match="registered twice"):
        compass2d.directions.register_direction("pca")(lambda jacobians, _: jacobians)
