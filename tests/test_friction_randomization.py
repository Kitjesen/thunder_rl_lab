"""Offline unit tests for two-layer Newton/MJWarp floor friction randomization."""
import math
import torch

from thunder_lab3.tasks.thunder.config import (
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    NORMAL_FLOOR_FRICTION_RANGE,
    PER_SHAPE_FRICTION_JITTER_RANGE,
    TERRAIN_BASE_FRICTION,
    UPHILL_SLOPE_LOW_FRICTION_RANGE,
    sample_ceramic_tile_floor_friction,
)


def test_friction_constants_prevent_mjwarp_max_masking():
    assert TERRAIN_BASE_FRICTION <= 0.02
    assert 0.70 <= DEFAULT_ROBOT_FRICTION <= 1.0
    assert CERAMIC_TILE_FRICTION_PROB == 0.0
    assert NORMAL_FLOOR_FRICTION_RANGE == (0.35, 1.50)
    assert PER_SHAPE_FRICTION_JITTER_RANGE == (0.85, 1.15)
    # 40-deg slope remains physically climbable even at minimum per-wheel jitter (1.00 * 0.85 = 0.850 > 0.8391)
    assert UPHILL_SLOPE_LOW_FRICTION_RANGE[0] * PER_SHAPE_FRICTION_JITTER_RANGE[0] > math.tan(math.radians(40.0))


def test_shared_env_floor_friction_mixture_and_wheel_consistency():
    torch.manual_seed(0)
    # Default Stage-1 distribution: uniform realistic floor grip [0.35, 1.50] with +-15% per-wheel jitter
    mu = sample_ceramic_tile_floor_friction(num_envs=4096, num_shapes=43)
    assert mu.shape == (4096, 43)
    assert float(mu.min()) >= 0.35 * PER_SHAPE_FRICTION_JITTER_RANGE[0] - 1e-4
    assert float(mu.max()) <= 1.50 * PER_SHAPE_FRICTION_JITTER_RANGE[1] + 1e-4

    # Per-env wheel/shape spread must stay within +-15% jitter (~30% max/min spread around env mean)
    env_min = mu.min(dim=1).values
    env_max = mu.max(dim=1).values
    rel_spread = (env_max - env_min) / mu.mean(dim=1)
    assert float(rel_spread.max()) <= 0.32

    # Explicit two-layer mixture helper still works when low_prob > 0 is requested
    mu_mix = sample_ceramic_tile_floor_friction(
        num_envs=4096, num_shapes=43, low_prob=0.40, low_range=(0.20, 0.45), high_range=(0.45, 1.60),
        shape_jitter=(0.95, 1.05),
    )
    tile_frac = float((mu_mix.max(dim=1).values < 0.48).float().mean())
    assert 0.36 <= tile_frac <= 0.44, f"tile_frac={tile_frac:.3f}"
