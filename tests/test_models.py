"""La arquitectura cumple la Tabla 9 de la tesis."""

import torch

from tomate.models import TemporalModel, ViewFusion, change_features


def test_gru_input_dims_match_table9():
    assert TemporalModel("M0").gru_input_dim == 128
    assert TemporalModel("M1").gru_input_dim == 384


def test_output_shapes():
    B, T, F = 4, 3, 1280
    for mode in ("M0", "M1"):
        m = TemporalModel(mode)
        logits, days = m(torch.randn(B, T, 2, F), torch.randn(B, 2, F))
        assert logits.shape == (B, 3)
        assert days.shape == (B,)


def test_change_features_equations_2_to_4():
    z = torch.tensor([[[1.0], [3.0], [6.0]]])  # [B=1, T=3, d=1]
    z0 = torch.tensor([[0.5]])
    x = change_features(z, z0)
    assert torch.equal(x[0, :, 0], torch.tensor([1.0, 3.0, 6.0]))  # z_t
    assert torch.equal(x[0, :, 1], torch.tensor([0.0, 2.0, 3.0]))  # Δz_t (0 en la primera)
    assert torch.equal(x[0, :, 2], torch.tensor([0.5, 2.5, 5.5]))  # Δz_t⁽⁰⁾


def test_fusion_projects_2560_to_128():
    f = ViewFusion(1280, 128)
    assert f.proj.in_features == 2560 and f.proj.out_features == 128
    assert f(torch.randn(2, 3, 2, 1280)).shape == (2, 3, 128)


def test_m0_m1_differ_only_in_gru_input():
    m0, m1 = TemporalModel("M0"), TemporalModel("M1")
    s0 = {k: v.shape for k, v in m0.state_dict().items()}
    s1 = {k: v.shape for k, v in m1.state_dict().items()}
    assert s0.keys() == s1.keys()
    diff = {k for k in s0 if s0[k] != s1[k]}
    assert diff == {"gru.weight_ih_l0"}
