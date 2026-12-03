import pytest

import numpy as np

import topotoolbox as tt3

rng = np.random.default_rng(210057042403268582692858923958297081890)

@pytest.fixture
def dem():
    sz = (11, 13)
    z = tt3.GridObject()
    z.z = rng.random(sz, dtype=np.float32)
    z.cellsize = 1.0
    return z

def bitmap(z):
    sz = z.shape
    edges = np.zeros(sz, dtype=np.uint8)

    ei = np.array([0, -1, -1, -1, 0, 1, 1, 1])
    ej = np.array([1, 1, 0, -1, -1, -1, 0, 1])

    for (index, x) in np.ndenumerate(z):
        for (n, (ni, nj)) in enumerate(zip(index[0] + ei, index[1] + ej)):
            if ((ni < 0) or (ni >= sz[0]) or (nj < 0) or (nj >= sz[1])):
                continue

            if z[ni, nj] < z[index]:
                edges[index] ^= 1 << n

    return edges

@pytest.fixture
def edgeset1(dem):
    directions = bitmap(dem)
    scan = np.zeros_like(directions, dtype=np.int64)
    tt3._flow.edgeset_scan(scan, directions)
    weights = uniform_weights(directions)

    return tt3.EdgeSet(directions, scan, weights)

@pytest.fixture
def edgeset2(dem):
    directions = bitmap(dem)
    scan = np.zeros_like(directions, dtype=np.int64)
    tt3._flow.edgeset_scan(scan, directions)
    weights = uniform_weights(directions)

    return tt3.EdgeSet(directions, scan, weights)

def uniform_weights(bitmap):
    np.seterr(divide='ignore')
    c = np.bitwise_count(bitmap)
    w = 1 / c.flatten()
    return np.asarray(np.repeat(w, c.flatten()), np.float32)

# Numpy has a popcnt primitive that should be identical to
# edgeset_count
def test_edgeset_count(edgeset1):
    c1 = edgeset1.count
    c2 = np.sum(np.bitwise_count(edgeset1.directions))
    assert c1 == c2

# The bitmap scan should be identical to the cumsum of the popcnt
# array
def test_edgeset_scan(edgeset1):
    assert np.array_equal(np.cumsum(np.bitwise_count(edgeset1.directions))[0:-1], edgeset1.scan.flatten()[1:])

def test_edgeset_merge(edgeset1, edgeset2):
    merged_edges = edgeset1.merge(edgeset2)

    assert np.array_equal(merged_edges.scan.flatten()[1:], np.cumsum(np.bitwise_count(merged_edges.directions).flatten())[0:-1])
    assert np.array_equal(np.bitwise_or(edgeset1.directions, edgeset2.directions), merged_edges.directions)

def test_edgeset_tsort(edgeset1):
    (stream, source, target, sweight) = edgeset1.tsort()

    visited = np.zeros_like(edgeset1.directions)

    # If the edge lists are topologically sorted, no pixel will be
    # visited before all of its upstream neighbors are visited
    visited[:] = 0
    for (u, v) in zip(source, target):
        visited[np.unravel_index(u, edgeset1.shape)] += 1

        assert visited[np.unravel_index(v, edgeset1.shape)] == 0

    # Make sure that the weight for each edge is the same as that
    # given by the initial weights array. Because each outgoing edge
    # from a pixel has the same weight, we check the weight of the
    # first outgoing edge of each source. This may not be the same
    # edge, but it should have the same weight.
    assert np.array_equal(sweight, edgeset1.weights[edgeset1.scan[np.unravel_index(source, edgeset1.shape)]])

# MFD directions point to every strictly lower neighbor, as in bitmap
def test_mfd_directions(dem):
    directions = np.zeros_like(dem.z, dtype=np.uint8)
    tt3._flow.flow_routing_mfd_directions_f32(directions, dem.z)
    assert np.array_equal(directions, bitmap(dem.z))

    tt3._flow.flow_routing_mfd_directions_f64(directions, dem.z.astype(np.float64))
    assert np.array_equal(directions, bitmap(dem.z))

# The weights of the outgoing edges of each pixel should sum to one
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("freeman", [True, False])
def test_mfd_weights(dem, dtype, freeman):
    z = dem.z.astype(dtype)
    directions = bitmap(z)
    scan = np.zeros_like(directions, dtype=np.int64)
    c = tt3._flow.edgeset_scan(scan, directions)
    weights = np.zeros(c, dtype=np.float32)

    suffix = "f32" if dtype == np.float32 else "f64"
    if freeman:
        getattr(tt3._flow, f"flow_routing_mfd_freeman_weights_{suffix}")(
            weights, directions, z, 1.0, 0.0, 1.1)
    else:
        getattr(tt3._flow, f"flow_routing_mfd_weights_{suffix}")(
            weights, directions, z, 1.0, 0.0)

    counts = np.bitwise_count(directions).flatten()
    pixels = np.repeat(np.arange(counts.size), counts)
    sums = np.bincount(pixels, weights, minlength=counts.size)
    assert np.allclose(sums[counts > 0], 1.0)

def test_edgeset_mask_targets(dem):
    directions = bitmap(dem.z)
    mask = np.asarray(rng.random(dem.shape) > 0.3, dtype=np.uint8)
    masked = directions.copy()
    tt3._flow.edgeset_mask_targets(masked, mask)

    ei = np.array([0, -1, -1, -1, 0, 1, 1, 1])
    ej = np.array([1, 1, 0, -1, -1, -1, 0, 1])

    # An edge is kept if and only if its target is not masked
    for (index, d) in np.ndenumerate(directions):
        for n in range(8):
            kept = bool(masked[index] & (1 << n))
            if d & (1 << n):
                assert kept == (mask[index[0] + ei[n], index[1] + ej[n]] == 1)
            else:
                assert not kept

def test_traverse_add_mul(edgeset1):
    (stream, source, target, sweight) = edgeset1.tsort()

    # Downstream: f64 should match f32
    acc = np.ones(edgeset1.shape, dtype=np.float32)
    acc64 = np.ones(edgeset1.shape, dtype=np.float64)
    tt3._stream.traverse_down_f32_add_mul(acc, sweight, source, target)
    tt3._stream.traverse_down_f64_add_mul(acc64, sweight.astype(np.float64),
                                          source, target)
    assert np.allclose(acc, acc64)

    # Upstream: all the flow ends in a sink, so starting from ones at
    # the sinks should give ones everywhere
    sinks = edgeset1.directions == 0
    reached = np.asarray(sinks, dtype=np.float32)
    reached64 = np.asarray(sinks, dtype=np.float64)
    tt3._stream.traverse_up_f32_add_mul(reached, sweight, source, target)
    tt3._stream.traverse_up_f64_add_mul(reached64, sweight.astype(np.float64),
                                        source, target)
    assert np.allclose(reached, 1.0)
    assert np.allclose(reached64, 1.0)

def test_edgelist_max(dem, edgeset1):
    (stream, source, target, sweight) = edgeset1.tsort()
    z = dem.z.flatten()
    drop = z[source] - z[target]

    output = np.full(z.size, -np.inf, dtype=np.float32)
    idx = np.full(z.size, -1, dtype=np.int64)
    tt3._stream.edgelist_max_f32(output, idx, drop, source)

    expected = np.full(z.size, -np.inf, dtype=np.float32)
    np.maximum.at(expected, source, drop)
    assert np.array_equal(output, expected)

    # idx is an outgoing edge of each node with the maximum value
    has_edges = idx >= 0
    assert np.array_equal(source[idx[has_edges]], np.flatnonzero(has_edges))
    assert np.array_equal(drop[idx[has_edges]], output[has_edges])

    output64 = np.full(z.size, -np.inf, dtype=np.float64)
    idx64 = np.full(z.size, -1, dtype=np.int64)
    tt3._stream.edgelist_max_f64(output64, idx64, drop.astype(np.float64), source)
    assert np.array_equal(idx64, idx)

def test_flow_routing_edgelist(dem, edgeset1):
    (stream, source, target, sweight) = edgeset1.tsort()

    # Pixels sorted by decreasing elevation are in topological order
    node = np.argsort(-dem.z, axis=None)

    c = edgeset1.count
    lsource = np.zeros(c, dtype=np.int64)
    ltarget = np.zeros(c, dtype=np.int64)
    lweight = np.zeros(c, dtype=np.float32)
    n = tt3._flow.flow_routing_edgelist(lsource, ltarget, lweight, node,
                                        edgeset1.directions, edgeset1.weights,
                                        edgeset1.scan)
    assert n == c

    acc = np.ones(edgeset1.shape, dtype=np.float32)
    lacc = np.ones(edgeset1.shape, dtype=np.float32)
    tt3._stream.traverse_down_f32_add_mul(acc, sweight, source, target)
    tt3._stream.traverse_down_f32_add_mul(lacc, lweight, lsource, ltarget)
    assert np.allclose(acc, lacc)
