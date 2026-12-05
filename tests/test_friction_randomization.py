"""Offline unit tests for two-layer Newton/MJWarp floor friction randomization."""
import torch

from thunder_lab3.tasks.thunder.config import (
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    NORMAL_FLOOR_FRICTION_RANGE,
    TERRAIN_BASE_FRICTION,
    sample_ceramic_tile_floor_friction,
)


def test_friction_constants_prevent_mjwarp_max_masking():
    assert TERRAIN_BASE_FRICTION <= 0.02
    assert 0.70 <= DEFAULT_ROBOT_FRICTION <= 1.0
    assert CERAMIC_TILE_FRICTION_RANGE[0] == 0.20
    assert CERAMIC_TILE_FRICTION_RANGE[1] == 0.45
    assert CERAMIC_TILE_FRICTION_PROB == 0.40
    assert NORMAL_FLOOR_FRICTION_RANGE == (0.45, 1.60)


def test_shared_env_floor_friction_mixture_and_wheel_consistency():
    torch.manual_seed(0)
    mu = sample_ceramic_tile_floor_friction(num_envs=4096, num_shapes=43)
    assert mu.shape == (4096, 43)
    assert float(mu.min()) < 0.23
    assert float(mu.max()) > 1.50

    # Per-env wheel/shape spread must stay within +-5% jitter (~10.5% max/min ratio)
    env_min = mu.min(dim=1).values
    env_max = mu.max(dim=1).values
    rel_spread = (env_max - env_min) / mu.mean(dim=1)
    assert float(rel_spread.max()) <= 0.11

    # ~40% of envs must simultaneously have all shapes below 0.48 (ceramic tile regime)
    tile_frac = float((env_max < 0.48).float().mean())
    assert 0.36 <= tile_frac <= 0.44, f"tile_frac={tile_frac:.3f}"
