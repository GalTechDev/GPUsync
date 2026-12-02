"""gs.compile: capture on first call, replay afterwards (wgpu devices)."""

import gc
import warnings

import numpy as np
import pytest

import gpusync as gs

A = gs.autograd
WG = [d.id for d in gs.devices() if d.backend in ("metal", "vulkan", "dx12")]
pytestmark = pytest.mark.skipif(not WG, reason="graph capture needs a wgpu device")


def _dev(x, dev):
    return gs.nn.to_device(np.ascontiguousarray(x, np.float32), dev)


@pytest.fixture(params=WG)
def dev(request):
    with gs.device(request.param):
        yield request.param


def test_replay_matches_eager_bit_for_bit(dev):
    rng = np.random.default_rng(0)

    def f(x, w):
        y = gs.matmul(x, w)
        for _ in range(6):                      # temporaries of one size: reused inside the capture
            y = y * 0.5 + 1.0
        return y.sum(axis=-1), gs.autograd.softmax(A.Tensor(y), axis=-1).data

    cf = gs.compile(f)
    for _ in range(4):
        x, w = _dev(rng.standard_normal((40, 64)), dev), _dev(rng.standard_normal((64, 72)), dev)
        got, ref = cf(x, w), f(x, w)
        for g, r in zip(got, ref):
            np.testing.assert_array_equal(np.asarray(g), np.asarray(r))
    (graph,) = cf.graphs.values()
    assert graph.dispatches > 6 and graph.host_reads == 0


def test_outputs_are_refreshed_after_a_read(dev):
    cf = gs.compile(lambda x: x * 3.0)
    y1 = cf(_dev(np.ones(10), dev))
    np.testing.assert_array_equal(np.asarray(y1), 3.0)       # read: cached on the host
    y2 = cf(_dev(np.full(10, 2.0), dev))
    assert y2 is y1                                          # same array, rewritten by the replay
    np.testing.assert_array_equal(np.asarray(y2), 6.0)


def test_autograd_step(dev):
    rng = np.random.default_rng(1)

    def step(x, w):
        wt = A.Tensor(w, requires_grad=True)
        loss = A.sum(A.matmul(A.Tensor(x), wt) * 0.25)
        loss.backward()
        return loss.data, wt.grad

    cs = gs.compile(step)
    for _ in range(3):
        x, w = _dev(rng.standard_normal((16, 32)), dev), _dev(rng.standard_normal((32, 8)), dev)
        (l, g), (rl, rg) = cs(x, w), step(x, w)
        np.testing.assert_array_equal(np.asarray(l), np.asarray(rl))
        np.testing.assert_array_equal(np.asarray(g), np.asarray(rg))


def test_buffers_of_the_graph_are_never_reused_elsewhere(dev):
    """A closure array dropped by its owner after the capture keeps its contents for the replay: its buffer
    is pinned, not handed to the next allocation of the same size."""
    holder = [_dev(np.full(4096, 7.0), dev)]
    cf = gs.compile(lambda x: x + holder[0])
    cf(_dev(np.zeros(4096), dev))
    holder.clear()
    gc.collect()
    junk = [_dev(np.full(4096, -1.0), dev) for _ in range(8)]   # same size: would reuse a freed buffer
    np.testing.assert_array_equal(np.asarray(cf(_dev(np.ones(4096), dev))), 8.0)
    del junk


def test_host_data_inside_the_function_is_a_constant(dev):
    """An upload during the capture is replayed in order, even into a buffer reused by the graph."""
    def f(x):
        t = x * 2.0                                       # freed below: its buffer may be reused
        u = t + 1.0
        del t
        c = gs.nn.to_device(np.arange(256, dtype=np.float32))
        return u + c

    cf = gs.compile(f)
    for k in range(3):
        x = _dev(np.full(256, float(k)), dev)
        np.testing.assert_array_equal(np.asarray(cf(x)), 2.0 * k + 1.0 + np.arange(256))


def test_new_signature_captures_a_new_graph(dev):
    cf = gs.compile(lambda x, s: x * s)
    np.testing.assert_array_equal(np.asarray(cf(_dev(np.ones(8), dev), 2.0)), 2.0)
    np.testing.assert_array_equal(np.asarray(cf(_dev(np.ones(16), dev), 2.0)), 2.0)
    np.testing.assert_array_equal(np.asarray(cf(_dev(np.ones(8), dev), 3.0)), 3.0)
    np.testing.assert_array_equal(np.asarray(cf(_dev(np.full(8, 5.0), dev), 2.0)), 10.0)
    assert len(cf.graphs) == 3


def test_view_inputs_are_accepted(dev):
    base = _dev(np.arange(64).reshape(8, 8), dev)
    cf = gs.compile(lambda x: x + 1.0)
    cf(_dev(np.zeros((8, 4)), dev))
    np.testing.assert_array_equal(np.asarray(cf(base[:, ::2])), np.arange(64).reshape(8, 8)[:, ::2] + 1)


def test_host_read_during_capture_warns_or_raises(dev):
    def f(x):
        return x * float(np.asarray(x.sum()))

    with pytest.warns(UserWarning, match="read"):
        gs.compile(f)(_dev(np.ones(4), dev))
    with pytest.raises(RuntimeError, match="read"):
        gs.compile(f, strict=True)(_dev(np.ones(4), dev))


def test_error_during_capture_leaves_the_device_usable(dev):
    def bad(x):
        x * 2.0
        raise ValueError("boom")

    with pytest.raises(ValueError):
        gs.compile(bad)(_dev(np.ones(4), dev))
    np.testing.assert_array_equal(np.asarray(_dev(np.ones(4), dev) + 1.0), 2.0)
    cf = gs.compile(lambda x: x - 1.0)                     # a new capture can start
    np.testing.assert_array_equal(np.asarray(cf(_dev(np.ones(4), dev))), 0.0)


def test_replay_inside_a_batch_sees_earlier_work(dev):
    cf = gs.compile(lambda x: x * 2.0)
    cf(_dev(np.ones(32), dev))
    with gs.batch():
        x = _dev(np.ones(32), dev) + 4.0                      # recorded in the batch, not yet submitted
        y = cf(x)
    np.testing.assert_array_equal(np.asarray(y), 10.0)


def test_dropping_the_graph_frees_its_buffers(dev):
    cf = gs.compile(lambda x: (x * 2.0) * 3.0)
    y = cf(_dev(np.ones(1024), dev))
    (graph,) = cf.graphs.values()
    assert graph.owned_bytes > 0
    del graph
    cf.reset()
    gc.collect()
    np.testing.assert_array_equal(np.asarray(y), 6.0)       # the output array lives on, unpinned
    z = _dev(np.ones(1024), dev) * 5.0
    np.testing.assert_array_equal(np.asarray(z), 5.0)


def test_zero_copy_closure_arrays_are_snapshotted(dev):
    """Arrays made from host memory (zero-copy on Metal) and read by the graph are copied once at capture:
    the replay never touches that host memory."""
    host = np.arange(1000, dtype=np.float32)
    c = gs.nn.to_device(host)
    cf = gs.compile(lambda x: x + c)
    np.testing.assert_array_equal(np.asarray(cf(_dev(np.ones(1000), dev))), host + 1)
    del c
    gc.collect()
    np.testing.assert_array_equal(np.asarray(cf(_dev(np.full(1000, 2.0), dev))), host + 2)


def test_slice_gradient_in_one_pass(dev):
    """The gradient of x[key] is written in a single kernel (zeros outside the region)."""
    from gpusync import _tensor
    r = np.random.default_rng(5)
    g = _dev(r.standard_normal((3, 4, 6)), dev)
    for key, shape in [((slice(None), slice(1, 5)), (3, 6, 6)), ((1, slice(None, None, 2)), (2, 8, 4, 6)),
                       ((Ellipsis, slice(2, 8)), (3, 4, 10))]:
        sub = np.zeros(shape, np.float32)[key].shape
        gv = _dev(r.standard_normal(sub), dev)
        ref = np.zeros(shape, np.float32)
        ref[key] = np.asarray(gv)
        np.testing.assert_array_equal(np.asarray(_tensor.slice_into_zeros(shape, key, gv, dev)), ref)
    x = A.Tensor(_dev(r.standard_normal((5, 7)), dev), requires_grad=True)
    A.sum(x[1:4, ::2] * 3.0).backward()
    ref = np.zeros((5, 7), np.float32)
    ref[1:4, ::2] = 3.0
    np.testing.assert_array_equal(np.asarray(x.grad), ref)


def test_fusion_merges_element_wise_chains(dev):
    r = np.random.default_rng(6)
    x, y = _dev(r.standard_normal((32, 50)), dev), _dev(r.standard_normal(50), dev)

    def f(x, y):
        t = x * 2.0 + y                       # two uses: computed once
        return (t * x - 1.0) / (y * y + 1.0) + t.reshape(1600).reshape(32, 50)

    ref = np.asarray(f(x, y))
    cf, cu = gs.compile(f, fuse=True), gs.compile(f)
    np.testing.assert_allclose(np.asarray(cf(x, y)), ref, rtol=1e-6, atol=1e-6)
    cu(x, y)
    assert list(cf.graphs.values())[0].dispatches < list(cu.graphs.values())[0].dispatches
    x2 = _dev(r.standard_normal((32, 50)), dev)
    np.testing.assert_allclose(np.asarray(cf(x2, y)), np.asarray(f(x2, y)), rtol=1e-6, atol=1e-6)


def test_fusion_keeps_autograd_exact_enough(dev):
    r = np.random.default_rng(7)

    def step(x, w):
        wt = A.Tensor(w, requires_grad=True)
        h = A.matmul(A.Tensor(x), wt)
        loss = A.sum(A.tanh(h * 0.5 + 1.0) * h - h * h * 0.1)
        loss.backward()
        return loss.data, wt.grad

    x, w = _dev(r.standard_normal((16, 32)), dev), _dev(r.standard_normal((32, 8)), dev)
    (l, g), (rl, rg) = gs.compile(step, fuse=True)(x, w), step(x, w)
    np.testing.assert_allclose(np.asarray(l), np.asarray(rl), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g), np.asarray(rg), rtol=1e-5, atol=1e-5)


def test_fusion_survives_a_different_second_pass(dev):
    """If the capture does not repeat the first pass's calls, deferral stops and results stay correct."""
    calls = [0]

    def f(x):
        calls[0] += 1
        y = x * 3.0
        if calls[0] % 2 == 0:                 # the capture takes another branch than the first pass
            y = y - 1.0
        return (y + 2.0) * 0.5

    x = _dev(np.arange(12.0), dev)
    out = np.asarray(gs.compile(f, fuse=True)(x))
    np.testing.assert_allclose(out, ((np.arange(12.0) * 3 - 1) + 2) * 0.5)


def test_concurrent_replay_of_independent_launches(dev):
    """Independent launches of a graph (one dependency level) replay concurrently on Metal; results unchanged."""
    xs = [_dev(np.full(4096, float(i)), dev) for i in range(50)]
    cf = gs.compile(lambda: [x * 2.0 for x in xs])        # one kernel each, all results kept: one level
    out = cf()
    (graph,) = cf.graphs.values()
    assert graph.levels < graph.dispatches
    out = cf()
    for i, y in enumerate(out):
        np.testing.assert_array_equal(np.asarray(y), 2.0 * i)


def test_output_passed_back_as_its_own_input(dev):
    """A function that returns some inputs unchanged: passing its outputs back is a no-op copy, not an error."""
    cf = gs.compile(lambda a, b: (a, b * 2.0))
    a, b = _dev(np.ones(8), dev), _dev(np.ones(8), dev)
    for k in range(3):
        a, b = cf(a, b)
    np.testing.assert_array_equal(np.asarray(a), 1.0)
    np.testing.assert_array_equal(np.asarray(b), 8.0)


def test_slice_gradients_are_assembled(dev):
    """Gradients of several slices of one tensor: tiling slices give one concatenation, others are summed."""
    r = np.random.default_rng(8)
    xv = r.standard_normal((4, 9, 5)).astype(np.float32)
    w1, w2, w3 = (_dev(r.standard_normal(s), dev) for s in ((4, 3, 5), (4, 6, 5), (4, 5, 5)))
    x = A.Tensor(_dev(xv, dev), requires_grad=True)
    loss = A.sum(x[:, :3] * w1) + A.sum(x[:, 3:] * w2) + A.sum(x[:, 2:7] * w3)    # tiling + overlap
    loss.backward()
    ref = np.zeros_like(xv)
    ref[:, :3] += np.asarray(w1); ref[:, 3:] += np.asarray(w2); ref[:, 2:7] += np.asarray(w3)
    np.testing.assert_allclose(np.asarray(x.grad), ref, rtol=1e-6, atol=1e-6)
    y = A.Tensor(_dev(xv, dev), requires_grad=True)
    (A.sum(y[:, :4] * 2.0) + A.sum(y[:, 4:] * 3.0)).backward()
    ref = np.full_like(xv, 3.0); ref[:, :4] = 2.0
    np.testing.assert_array_equal(np.asarray(y.grad), ref)
