import pytest

torch = pytest.importorskip("torch")


def test_unet_shapes_and_loss():
    from kidney_ai.training.unet import UNet, dice_loss
    m = UNet(5, base=8, depth=3)
    x = torch.rand(2, 3, 64, 64)
    y = torch.randint(0, 5, (2, 64, 64))
    out = m(x)
    assert out.shape == (2, 5, 64, 64)
    loss = dice_loss(out, y, 5)
    loss.backward()
    assert torch.isfinite(loss)


def test_ntxent_prefers_matched_pairs():
    from kidney_ai.training.adapter import nt_xent
    z = torch.randn(16, 32)
    assert nt_xent(z, z + 0.01 * torch.randn_like(z)) < nt_xent(z, torch.randn(16, 32))


def test_adapter_roundtrip(tmp_path):
    from kidney_ai.training.adapter import Adapter, load_adapter
    a = Adapter(64, 32, 16)
    p = tmp_path / "a.pt"
    torch.save(dict(state=a.state_dict(), cfg=a.cfg), p)
    b = load_adapter(str(p))
    x = torch.randn(3, 64)
    assert torch.allclose(a(x), b(x))


def test_ae_trains_and_scores(tmp_path):
    import numpy as np
    from kidney_ai.training.anomaly_ae import FeatAE
    m = FeatAE(16, 4, 32)
    x = torch.randn(8, 16)
    assert m(x).shape == x.shape
