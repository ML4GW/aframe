import torch
from architectures.supervised import SupervisedMultiModalResNet


def test_embed():
    arch = SupervisedMultiModalResNet(
        num_ifos=2,
        time_classes=4,
        freq_classes=4,
        time_layers=[1, 1],
        freq_layers=[1, 1],
    )
    X = (torch.randn(8, 2, 2048), torch.randn(8, 6, 513))
    traced = torch.jit.trace_module(arch, {"forward": X, "embed": X})
    assert traced.embed(*X).shape == (8, 256)
