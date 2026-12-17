import numpy as np
import torch

from scripts.add_response_features import WIDTHS, atom_pairs, shuffled_donors, train_scaler
from src.modules.add_response_fusion import DescriptorFusion, GROUP_WIDTHS
from src.modules.glt_dual import mean_pool


def test_fusion_uses_same_parameters_with_distinct_query_order():
    assert WIDTHS == GROUP_WIDTHS
    model = DescriptorFusion()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.query.weight[0, 0] = 16.
        model.keys[0].weight[0, 0] = 1.
        model.values[0].weight[0, 0] = 2.
    atoms = torch.zeros(3, 256)
    atoms[0, 0], atoms[1, 0] = 2., 0.
    index = torch.tensor([0, 0, 1])
    values = torch.zeros(2, sum(WIDTHS))
    values[:, 0] = 1.
    available = torch.tensor([[True, True, False, False, False], [False] * 5])
    after_pool = model(atoms, index, values, available, pooled=True)
    before_pool = model(atoms, index, values, available, pooled=False)
    torch.testing.assert_close(after_pool[0, 0], 1. + torch.tensor(1.).sigmoid())
    torch.testing.assert_close(before_pool[0, 0], 1. + (torch.tensor(2.).sigmoid() + .5) / 2)
    assert torch.equal(after_pool[1], atoms[2]) and torch.equal(before_pool[1], atoms[2])
    values[:, sum(WIDTHS[:2]):] = 12000.
    assert torch.equal(model(atoms, index, values, available, pooled=True), after_pool)
    assert torch.equal(model(atoms, index, values, available, pooled=False), before_pool)


def test_all_unavailable_is_exact_pooled_residual():
    model = DescriptorFusion()
    atoms = torch.linspace(-1., 1., 3 * 256).reshape(3, 256).requires_grad_()
    index = torch.tensor([0, 0, 1])
    values = torch.zeros(2, sum(WIDTHS))
    available = torch.zeros(2, 5, dtype=torch.bool)
    expected = mean_pool(atoms, index, 2)
    for pooled in (True, False):
        out = model(atoms, index, values, available, pooled=pooled)
        assert torch.equal(out, expected)
        assert torch.isfinite(torch.autograd.grad(out.sum(), atoms)[0]).all()


def test_shuffling_preserves_electronic_joint_payload_and_role():
    keys = np.array(['b', 'a', 'a', 'c', 'b', 'a', 'd', 'f'])
    mask = np.ones((8, 3), dtype=bool)
    mask[[3, 7], 2] = False
    mask[6] = False
    roles = {'train': [0, 1, 2, 3], 'validation': [4, 5], 'test': [6, 7]}
    donors, singletons = shuffled_donors(keys, mask, roles)
    np.testing.assert_array_equal(donors, [1, 0, 0, 3, 5, 4, 6, 7])
    np.testing.assert_array_equal(mask[donors], mask)
    assert [(item['role'], item['key']) for item in singletons] == [('train', 'c'), ('test', 'f')]


def test_scaler_only_reads_available_train_rows():
    values = np.repeat(np.array([[1.], [3.], [100.], [200.]]), sum(WIDTHS), axis=1)
    available = np.ones((4, 5), dtype=bool)
    available[2, 0] = False
    mean, scale = train_scaler(values, available, np.array([0, 1, 2]))
    np.testing.assert_array_equal(mean[:200], 2.)
    np.testing.assert_array_equal(scale[:200], 1.)
    np.testing.assert_allclose(mean[200:], 104. / 3)
    np.testing.assert_allclose(scale[200:], np.std([1., 3., 100.]))


def test_c0_pairs_are_rigid_and_relabeling_invariant_and_use_coordinates():
    numbers = np.array([6, 8, 7, 6])
    offsets = np.array([-1, 0, 0, 1])
    edges = np.array([[0, 1, 2], [1, 2, 3]])
    xyz = np.array([[0., 0., 0.], [1.2, 0., 0.], [2.5, 0., 0.], [2.5, 1.5, 0.]])
    original = atom_pairs(numbers, offsets, edges, xyz)
    order = np.array([3, 2, 0, 1])
    relabeled = atom_pairs(numbers[order], offsets[order], np.argsort(order)[edges],
                           xyz[order][:, [1, 0, 2]] + 7.)
    np.testing.assert_allclose(original, relabeled, atol=1.e-12)
    assert original.shape == (512,)
    xyz[-1, 1] *= 2.
    assert not np.allclose(original, atom_pairs(numbers, offsets, edges, xyz))
