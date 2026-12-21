from __future__ import annotations

import pytest
import torch

from sightline.projector import Projector, calibrate_output_scale


def test_parameter_count_matches_formula() -> None:
    projector = Projector(input_width=4096, reader_width=2048)
    expected = 2 * 4096 + 4096 * 4096 + 4096 + 4096 * 2048 + 2048
    assert projector.parameter_count() == expected == 25_180_160


def test_parameter_count_k26_width() -> None:
    projector = Projector(input_width=4608, reader_width=2048)
    expected = 2 * 4608 + 4608 * 4608 + 4608 + 4608 * 2048 + 2048
    assert projector.parameter_count() == expected == 30_686_720


def test_output_width_equals_reader_hidden() -> None:
    projector = Projector(input_width=4096, reader_width=2048)
    out = projector(torch.randn(2, 5, 4096))
    assert out.shape == (2, 5, 2048)


def test_forward_accepts_4d_merged_features() -> None:
    projector = Projector(input_width=4096, reader_width=2048)
    out = projector(torch.randn(2, 5, 4, 1024))
    assert out.shape == (2, 5, 2048)


def test_hidden_width_override() -> None:
    projector = Projector(input_width=4096, reader_width=2048, hidden_width=8192)
    expected = 2 * 4096 + 4096 * 8192 + 8192 + 8192 * 2048 + 2048
    assert projector.parameter_count() == expected


def test_random_init_is_the_default() -> None:
    projector = Projector(input_width=4096, reader_width=2048)
    assert projector.init == "random"


def test_embedding_alignment_init_is_a_later_ablation() -> None:
    with pytest.raises(NotImplementedError, match="embedding"):
        Projector(input_width=4096, reader_width=2048, init="embedding_alignment")


def test_norm_ratio_is_positive_and_finite() -> None:
    projector = Projector(input_width=4096, reader_width=2048)
    features = torch.randn(2, 5, 4096)
    embedding_weight = torch.randn(128, 2048)
    ratio = projector.norm_ratio(features, embedding_weight)
    assert ratio > 0
    assert torch.isfinite(ratio)


def test_calibrate_output_scale_matches_the_reference_rms() -> None:
    torch.manual_seed(0)
    projector = Projector(input_width=8, reader_width=8)
    reference = torch.randn(64, 8) * 0.02
    features = torch.randn(4, 3, 8) * 5.0

    scale = calibrate_output_scale(projector, reference, features)

    produced = projector(features)
    rms_out = produced.float().pow(2).mean().sqrt()
    rms_ref = reference.float().pow(2).mean().sqrt()
    assert scale < 1.0
    assert torch.allclose(rms_out, rms_ref, rtol=1e-4)


def test_output_scale_multiplies_the_output() -> None:
    projector = Projector(input_width=8, reader_width=8)
    features = torch.randn(2, 3, 8)
    baseline = projector(features)
    projector.output_scale.fill_(0.0)
    assert torch.count_nonzero(projector(features)) == 0
    assert baseline.abs().sum() > 0


def test_build_projector_takes_widths_from_the_modules() -> None:
    from sightline.config import ProjectorConfig
    from sightline.projector import build_projector

    projector = build_projector(ProjectorConfig(), 4096, 2048)
    assert (projector.input_width, projector.hidden_width, projector.reader_width) == (
        4096,
        4096,
        2048,
    )
    assert build_projector(ProjectorConfig(hidden_width=512), 64, 32).hidden_width == 512


def test_unknown_projector_is_rejected() -> None:
    import pytest

    from sightline.config import ProjectorConfig
    from sightline.projector import build_projector

    with pytest.raises(ValueError, match="unknown projector"):
        build_projector(ProjectorConfig(name="qformer"), 64, 32)


# DECISIONS/0096: Kimi's own projector layout, retargeted (the replication).


def kimi(tmp_path=None, init_file=None):
    from sightline.projector import KimiProjector

    return KimiProjector(16, 6, init_file=init_file, merge=4)


def test_kimi_projector_maps_merged_tokens_to_the_reader_width() -> None:
    p = kimi()
    assert p(torch.randn(5, 16)).shape == (5, 6)
    assert p(torch.randn(2, 5, 16)).shape == (2, 5, 6)
    assert p.input_width == 16 and p.hidden_width == 16 and p.reader_width == 6


def test_kimi_projector_normalises_each_patch_not_the_concatenation() -> None:
    p = kimi()
    # Scaling one of the four 4-wide patches changes nothing after a per-patch norm.
    x = torch.randn(3, 16)
    y = x.clone()
    y[:, :4] *= 7.0
    assert torch.allclose(p.pre_norm(x.view(3, 4, 4)), p.pre_norm(y.view(3, 4, 4)), atol=1e-5)
    assert p.pre_norm.normalized_shape == (4,)


def test_kimi_projector_runs_fp32_on_bf16_input() -> None:
    p = kimi()
    out = p(torch.randn(2, 16, dtype=torch.bfloat16))
    assert out.dtype == torch.float32


def test_kimi_projector_loads_its_init_strictly(tmp_path) -> None:
    from safetensors.torch import save_file

    source = kimi()
    state = {k: v.to(torch.bfloat16) for k, v in source.state_dict().items()}
    save_file(state, str(tmp_path / "init.safetensors"))
    loaded = kimi(init_file=str(tmp_path / "init.safetensors"))
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, state[k].float())
    save_file({"fc1.weight": state["fc1.weight"]}, str(tmp_path / "bad.safetensors"))
    with pytest.raises(RuntimeError):
        kimi(init_file=str(tmp_path / "bad.safetensors"))


# DECISIONS/0112: stage 2 starts from a trained projector's checkpoint.


def test_build_projector_starts_from_a_checkpoint_strictly(tmp_path) -> None:
    from sightline.config import ProjectorConfig
    from sightline.projector import build_projector

    torch.manual_seed(0)
    trained = Projector(8, 4)
    trained.output_scale.fill_(0.11)
    path = tmp_path / "projector.pt"
    torch.save({"projector": trained.state_dict(), "step": 1500}, path)
    cfg = ProjectorConfig(start_from=str(path), calibrate_output_scale=False)
    built = build_projector(cfg, 8, 4)
    for name, value in trained.state_dict().items():
        assert torch.equal(built.state_dict()[name], value), name


def test_start_from_with_another_shape_is_refused(tmp_path) -> None:
    from sightline.config import ProjectorConfig
    from sightline.projector import build_projector

    path = tmp_path / "projector.pt"
    torch.save({"projector": Projector(8, 4).state_dict(), "step": 1}, path)
    cfg = ProjectorConfig(start_from=str(path), calibrate_output_scale=False)
    with pytest.raises(RuntimeError):
        build_projector(cfg, 8, 6)
