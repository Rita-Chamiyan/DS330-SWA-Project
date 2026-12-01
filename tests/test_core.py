"""Fast unit checks; run with: python -m pytest -q"""
import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from run import (CIFARResNet20, Config, average_states_fast, atomic_torch_save,
                 cpu_state, cyclic_lr, evaluate, model_from_state, recalibrate_bn,
                 standard_lr, stratified_indices)


def test_paper_standard_schedule():
    assert standard_lr(0, 120, .1) == pytest.approx(.1)
    assert standard_lr(60, 120, .1) == pytest.approx(.1)
    assert standard_lr(84, 120, .1) == pytest.approx(.0505)
    assert standard_lr(108, 120, .1) == pytest.approx(.001)
    assert standard_lr(120, 120, .1) == pytest.approx(.001)


def test_paper_cyclical_schedule_exact_and_reset():
    vals = [cyclic_lr(i, 4, .10, .02) for i in range(8)]
    assert vals == pytest.approx([.08, .06, .04, .02, .08, .06, .04, .02])


def test_split_disjoint_stratified_reproducible():
    labels = [i % 10 for i in range(200)]
    a, b = stratified_indices(labels, 40, 99)
    a2, b2 = stratified_indices(labels, 40, 99)
    assert a == a2 and b == b2
    assert set(a).isdisjoint(b)
    assert len(a) == 160 and len(b) == 40
    assert all(sum(labels[i] == c for i in b) == 4 for c in range(10))


def test_model_shape_and_parameters():
    net = CIFARResNet20()
    net.eval()
    with torch.no_grad():
        assert net(torch.rand(2,3,32,32)).shape == (2,10)
    assert sum(p.numel() for p in net.parameters()) < 300_000


def test_parameter_only_averaging_and_bn_buffers(tmp_path: Path):
    a, b = CIFARResNet20(), CIFARResNet20()
    with torch.no_grad():
        for p in a.parameters(): p.fill_(2)
        for p in b.parameters(): p.fill_(4)
        a.bn.running_mean.fill_(50)
        b.bn.running_mean.fill_(70)
    p1, p2 = tmp_path / "a.pt", tmp_path / "b.pt"
    atomic_torch_save(cpu_state(a), p1)
    atomic_torch_save(cpu_state(b), p2)
    avg = average_states_fast([p1,p2])
    assert avg["fc.weight"].mean().item() == pytest.approx(3)
    assert avg["bn.weight"].mean().item() == pytest.approx(3)
    # BN running mean is NOT averaged as a learned parameter.
    assert avg["bn.running_mean"].mean().item() == pytest.approx(70)
    assert avg["bn.num_batches_tracked"].dtype == torch.int64
    assert avg["bn.num_batches_tracked"].item() == b.bn.num_batches_tracked.item()


def test_bn_recalibration_does_not_change_weights():
    net = CIFARResNet20()
    before = cpu_state(net)
    images = torch.rand(6,3,32,32) * .3 + .4
    data = DataLoader(TensorDataset(images, torch.zeros(6,dtype=torch.long)), batch_size=2)
    seconds = recalibrate_bn(net, data, torch.device("cpu"))
    after = cpu_state(net)
    assert seconds >= 0
    assert all(torch.equal(before[k],after[k]) for k in dict(net.named_parameters()))
    assert not torch.equal(before["bn.running_mean"],after["bn.running_mean"])
    assert net.bn.num_batches_tracked.item() == 3


def test_config_checks():
    Config().validate()
    with pytest.raises(ValueError):
        Config(epochs=100,warmup_epochs=70,cycle_epochs=4).validate()
    with pytest.raises(ValueError):
        Config(primary_k=11).validate()
