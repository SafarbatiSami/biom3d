"""
Instance segmentation helpers.

biom3d trains semantic segmentation models. To get instance segmentation out of
them, instance masks (one integer ID per object) are converted into a 3-class
semantic target before training:

- 0: background,
- 1: object interior,
- 2: object edge.

The edge class separates touching objects. At prediction time, the interiors are
used as seeds and a watershed grows them back into individual objects.
"""

from typing import Iterable

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries, relabel_sequential, watershed

from biom3d.utils.data_handler import DataHandlerFactory

__all__ = [
    "INSTANCE_NUM_CLASSES",
    "instances_to_3class",
    "instance_volumes",
    "estimate_min_size",
    "instance_fingerprint",
    "probabilities_to_instances",
    "smallest_label_dtype",
]

INSTANCE_NUM_CLASSES = 2 # interior and edge, background not included (biom3d convention)

def instances_to_3class(inst:np.ndarray)->np.ndarray:
    """
    Convert an instance mask into a background/interior/edge mask.

    Parameters
    ----------
    inst : numpy.ndarray
        Instance mask, 0 is background and every other value is one object.
        Shape (D,H,W) or (H,W). A leading singleton dimension, e.g. (1,D,H,W)
        or (1,H,W), is preserved in the output.

    Returns
    -------
    numpy.ndarray
        uint8 mask with 0 for background, 1 for object interior and 2 for
        object edges, same shape as `inst`.
    """
    inst = np.asarray(inst)
    if inst.ndim >= 3 and inst.shape[0] == 1:
        return instances_to_3class(inst[0])[None]
    out = (inst > 0).astype(np.uint8)
    out[find_boundaries(inst, mode="inner")] = 2
    return out

def instance_volumes(inst:np.ndarray)->np.ndarray:
    """Return the size, in voxels, of every object of an instance mask."""
    _, counts = np.unique(inst[inst > 0], return_counts=True)
    return counts

def estimate_min_size(
    sizes:Iterable[int],
    percentile:float=5,
    factor:float=0.5,
    )->int:
    """
    Estimate the minimum object size used to remove small fragments after prediction.

    The value is `factor` times the `percentile`-th percentile of the object sizes
    found in the training masks. The percentile ignores a few abnormally small
    annotated objects (stray voxels, objects cut by the image border) and the factor
    leaves a safety margin so that small real objects are kept.

    Parameters
    ----------
    sizes : iterable of int
        Sizes, in voxels, of the annotated objects.
    percentile : float, default=5
        Percentile of the object sizes used as reference.
    factor : float, default=0.5
        Multiplying factor applied to the percentile.

    Returns
    -------
    int
        Minimum object size, in voxels. 0 if no object was found.
    """
    sizes = np.asarray(list(sizes))
    if len(sizes) == 0:
        return 0
    return int(max(1, np.floor(factor * np.percentile(sizes, percentile))))

def instance_fingerprint(msk_path:str)->np.ndarray:
    """
    Collect the sizes of all objects in a collection of instance masks.

    Parameters
    ----------
    msk_path : str
        Path to the collection of instance masks.

    Returns
    -------
    numpy.ndarray
        Sizes, in voxels, of all annotated objects.
    """
    handler = DataHandlerFactory.get(msk_path, read_only=True, output=None)
    sizes = []
    for path, _, _ in handler:
        msk, _ = handler.load(path)
        sizes.append(instance_volumes(msk))
    return np.concatenate(sizes) if len(sizes) > 0 else np.array([], dtype=int)

def probabilities_to_instances(
    prob:np.ndarray,
    seed_threshold:float=0.5,
    min_size:int=0,
    )->np.ndarray:
    """
    Split a background/interior/edge probability map into individual objects.

    Interior voxels above `seed_threshold` form the seeds, one per connected
    component. A watershed on the edge probability grows the seeds inside the
    predicted foreground. Objects smaller than `min_size` are removed.

    Parameters
    ----------
    prob : numpy.ndarray
        Probabilities of shape (3, ...) for background, interior and edge.
    seed_threshold : float, default=0.5
        Minimum interior probability for a voxel to be part of a seed.
    min_size : int, default=0
        Objects smaller than this number of voxels are removed.

    Returns
    -------
    numpy.ndarray
        Instance mask with consecutive labels, 0 being the background.
    """
    assert prob.shape[0] == 3, f"[Error] Instance post-processing expects 3 channels (background, interior, edge), got {prob.shape[0]}."
    foreground = prob[0] < 0.5
    seeds, _ = ndi.label((prob[1] > seed_threshold) & foreground)
    inst = watershed(prob[2], markers=seeds, mask=foreground)

    if min_size > 0:
        ids, counts = np.unique(inst, return_counts=True)
        small = ids[(counts < min_size) & (ids > 0)]
        if len(small) > 0:
            inst[np.isin(inst, small)] = 0

    inst, _, _ = relabel_sequential(inst)
    return inst

def smallest_label_dtype(max_label:int)->type:
    """Return the smallest unsigned integer type able to store `max_label`."""
    for dtype in (np.uint8, np.uint16, np.uint32):
        if max_label <= np.iinfo(dtype).max:
            return dtype
    return np.uint64
