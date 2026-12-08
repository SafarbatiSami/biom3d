import numpy as np
import pytest
import torch

from biom3d.utils import (
    instances_to_3class,
    instance_volumes,
    estimate_min_size,
    probabilities_to_instances,
    smallest_label_dtype,
)
from biom3d.predictors import instance_postprocessing
from biom3d import register


def two_touching_cubes():
    """Two 6x6x6 objects touching along one face, in a 10x10x16 volume."""
    inst = np.zeros((10, 10, 16), dtype=np.uint16)
    inst[2:8, 2:8, 2:8] = 1
    inst[2:8, 2:8, 8:14] = 2
    return inst


def one_hot_probs(sem, eps=0.01):
    """Turn a background/interior/edge mask into almost-certain probabilities."""
    prob = np.full((3, *sem.shape), eps, dtype=np.float32)
    for c in range(3):
        prob[c][sem == c] = 1 - 2 * eps
    return prob


class TestInstancesTo3Class:
    def test_values_and_shape(self):
        inst = two_touching_cubes()
        sem = instances_to_3class(inst)
        assert sem.shape == inst.shape
        assert sem.dtype == np.uint8
        assert set(np.unique(sem)) == {0, 1, 2}
        # background stays background
        assert np.all(sem[inst == 0] == 0)

    def test_touching_objects_are_separated_by_edges(self):
        sem = instances_to_3class(two_touching_cubes())
        # the contact faces of both objects are edges
        assert np.all(sem[2:8, 2:8, 7] == 2)
        assert np.all(sem[2:8, 2:8, 8] == 2)
        # the interior of each object is not connected to the other one
        assert sem[4, 4, 4] == 1 and sem[4, 4, 11] == 1

    def test_leading_singleton_and_2d(self):
        inst = two_touching_cubes()
        sem4d = instances_to_3class(inst[None])
        np.testing.assert_array_equal(sem4d[0], instances_to_3class(inst))

        img2d = inst[4]
        sem2d = instances_to_3class(img2d)
        # a (1,H,W) mask is a 2D image: same result as the 2D computation
        np.testing.assert_array_equal(instances_to_3class(img2d[None])[0], sem2d)


class TestSizes:
    def test_instance_volumes(self):
        np.testing.assert_array_equal(instance_volumes(two_touching_cubes()), [216, 216])

    def test_estimate_min_size(self):
        assert estimate_min_size([100] * 20) == 50
        # a few stray tiny annotations barely lower the estimate
        assert estimate_min_size([100] * 95 + [2] * 5) == 47
        assert estimate_min_size([]) == 0
        assert estimate_min_size([1]) == 1

    def test_smallest_label_dtype(self):
        assert smallest_label_dtype(255) == np.uint8
        assert smallest_label_dtype(256) == np.uint16
        assert smallest_label_dtype(70000) == np.uint32


class TestProbabilitiesToInstances:
    def test_recovers_touching_objects(self):
        inst = two_touching_cubes()
        out = probabilities_to_instances(one_hot_probs(instances_to_3class(inst)))
        assert out.max() == 2
        # each recovered object matches exactly one ground truth object
        for label in (1, 2):
            gt_ids = np.unique(inst[out == label])
            assert len(gt_ids) == 1 and gt_ids[0] != 0
        # edges are given back to the objects: the full foreground is recovered
        np.testing.assert_array_equal(out > 0, inst > 0)

    def test_min_size_removes_small_objects(self):
        inst = two_touching_cubes()
        inst[0:2, 0:2, 14:16] = 3  # small 8-voxel object
        prob = one_hot_probs(instances_to_3class(inst))
        prob[0][0:2, 0:2, 14:16] = 0.02  # make it foreground with a seed
        prob[1][0:2, 0:2, 14:16] = 0.96
        prob[2][0:2, 0:2, 14:16] = 0.02
        assert probabilities_to_instances(prob).max() == 3
        out = probabilities_to_instances(prob, min_size=50)
        assert out.max() == 2  # removed and labels kept consecutive

    def test_empty_prediction(self):
        prob = one_hot_probs(np.zeros((4, 4, 4), dtype=np.uint8))
        assert probabilities_to_instances(prob).max() == 0


class TestInstancePostprocessing:
    def test_registered(self):
        assert register.postprocessors.Instance.fct is instance_postprocessing

    def test_from_logits_with_resampling(self):
        inst = two_touching_cubes()
        logit = torch.from_numpy(np.log(one_hot_probs(instances_to_3class(inst))))
        out = instance_postprocessing(logit, original_shape=(1, 10, 10, 16), min_size=10)
        assert out.dtype == np.uint8
        assert out.max() == 2

        # model output at half resolution is resampled to the original shape
        out = instance_postprocessing(logit, original_shape=(20, 20, 32))
        assert out.shape == (20, 20, 32)
        assert out.max() == 2

    def test_return_logit(self):
        logit = torch.zeros((3, 4, 4, 4))
        prob = instance_postprocessing(logit, original_shape=(4, 4, 4), return_logit=True)
        assert prob.shape == (3, 4, 4, 4)
        np.testing.assert_allclose(prob.sum(0), 1, rtol=1e-5)

    def test_wrong_number_of_channels(self):
        with pytest.raises(AssertionError):
            instance_postprocessing(torch.zeros((2, 4, 4, 4)), original_shape=(4, 4, 4))
