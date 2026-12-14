"""CPU contracts for native Go2 randomization on the Thunder wheel-leg layout."""

import re
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch
from isaaclab_newton.physics import NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab.utils.string import ResolvableString
from scripts.probe_alignment import qualified_class

from go2_rl_lab.physics.randomize import apply_body_com_buckets
from go2_rl_lab.tasks.mixed.mdp.events import randomize_action_joint_pos_offset
from thunder_lab3.tasks.thunder.config import (
    BASE_MASS_ADD_RANGE_KG,
    BODY_COM_X_RANGE_M,
    BODY_COM_Y_RANGE_M,
    BODY_COM_Z_RANGE_M,
    CERAMIC_TILE_FRICTION_PROB,
    CERAMIC_TILE_FRICTION_RANGE,
    DEFAULT_ROBOT_FRICTION,
    FRICTION_RANGE,
    INERTIA_SCALE_RANGE,
    LEG_DAMPING_SCALE_RANGE,
    LEG_JOINT_FRICTION_RANGE_NM,
    LEG_STIFFNESS_SCALE_RANGE,
    MOTOR_STRENGTH_EFFORT_SCALE_RANGE,
    NORMAL_FLOOR_FRICTION_RANGE,
    OTHER_MASS_SCALE_RANGE,
    PER_SHAPE_FRICTION_JITTER_RANGE,
    PUSH_ANG_RANGE_RAD_S,
    PUSH_VEL_RANGE_MPS,
    SLOPE_BRIDGE_FRICTION_RANGE,
    SOLVER_NJMAX,
    TERRAIN_BASE_FRICTION,
    UPHILL_SLOPE_HIGH_FRICTION_RANGE,
    UPHILL_SLOPE_LOW_FRICTION_RANGE,
    WHEEL_DAMPING_SCALE_RANGE,
    WHEEL_JOINT_FRICTION_RANGE_NM,
    WHEEL_RADIUS_MARGIN_COMPENSATION_M,
)
from thunder_lab3.tasks.thunder.mdp.randomization import (
    NewtonThunderMJWarpManager,
    apply_wheel_radius_margin_compensation,
    configure_randomization,
    randomize_correlated_base_mass,
    randomize_floor_material,
    randomize_joint_friction,
    randomize_motor_strength,
)
from thunder_lab3.tasks.thunder.mdp.privileged import LEG_JOINTS, JOINTS


def configured():
    cfg = NS(events=NS(reset_scene=object(), reset_root=object()),
             sim=NS(physics=NewtonCfg(collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
                                     default_shape_cfg=NewtonShapeCfg(margin=.01), num_substeps=1)))
    configure_randomization(cfg)
    return cfg


class RandomizationTest(unittest.TestCase):
    def test_actual_lazy_manager_is_resolved_before_reporting_its_class(self):
        from collections import Counter
        proxy = ResolvableString('collections:Counter')
        self.assertIsNone(proxy._resolved_callable)
        self.assertEqual(qualified_class(proxy), 'collections:Counter')
        self.assertIs(proxy._resolved_callable, Counter)

    def test_parent_manager_dispatch_tracks_custom_solver_and_preserves_physics(self):
        from go2_rl_lab.physics import NewtonMJWarpResettableManager

        physics = configured().sim.physics
        expected = 'thunder_lab3.tasks.thunder.mdp.randomization:NewtonThunderMJWarpManager'
        self.assertEqual(physics.solver_cfg.class_type, expected)
        self.assertEqual(physics.class_type, expected)
        self.assertTrue(NewtonThunderMJWarpManager.__name__.startswith('Newton'))
        self.assertTrue(issubclass(NewtonThunderMJWarpManager, NewtonMJWarpResettableManager))
        self.assertEqual(physics.collision_cfg.max_triangle_pairs, 2_500_000)
        self.assertEqual(physics.default_shape_cfg.margin, .01)
        self.assertEqual(physics.num_substeps, 1)
        self.assertEqual(
            physics.solver_cfg.wheel_radius_compensation.radius_offset_m,
            WHEEL_RADIUS_MARGIN_COMPENSATION_M,
        )

    def test_preserves_reset_events_and_scales_mass_with_inertia(self):
        cfg = configured()
        previous = (cfg.events.reset_scene, cfg.events.reset_root)
        configure_randomization(cfg)
        self.assertEqual((cfg.events.reset_scene, cfg.events.reset_root), previous)
        base = cfg.events.randomize_rigid_body_mass_base
        self.assertEqual(base.mode, "startup")
        self.assertEqual(base.params["mass_distribution_params"], BASE_MASS_ADD_RANGE_KG)
        self.assertEqual(base.params["operation"], "add")
        self.assertTrue(base.params["recompute_inertia"])
        others = cfg.events.randomize_rigid_body_mass_others
        self.assertEqual(others.mode, "startup")
        self.assertEqual(others.params["mass_distribution_params"], OTHER_MASS_SCALE_RANGE)
        self.assertEqual(others.params["operation"], "scale")
        self.assertTrue(others.params["recompute_inertia"])
        inertia = cfg.events.randomize_rigid_body_inertia
        self.assertEqual(inertia.mode, "startup")
        self.assertEqual(inertia.params["inertia_distribution_params"], INERTIA_SCALE_RANGE)
        self.assertEqual(inertia.params["operation"], "scale")
        self.assertTrue(inertia.params["diagonal_only"])
        pattern = others.params["asset_cfg"].body_names
        self.assertIsNone(re.fullmatch(pattern, "base_link"))
        self.assertIsNotNone(re.fullmatch(pattern, "fr_foot_Link"))

    def test_leg_and_wheel_gains_have_disjoint_ownership(self):
        cfg = configured()
        legs = cfg.events.randomize_actuator_gains
        wheels = cfg.events.randomize_wheel_gains
        leg_eff = cfg.events.randomize_leg_motor_strength
        wheel_eff = cfg.events.randomize_wheel_motor_strength
        self.assertEqual((legs.mode, wheels.mode), ("reset", "startup"))
        self.assertEqual((leg_eff.mode, wheel_eff.mode), ("reset", "startup"))
        self.assertIs(leg_eff.func, randomize_motor_strength)
        self.assertIs(wheel_eff.func, randomize_motor_strength)
        self.assertEqual(legs.params["asset_cfg"].joint_names, list(LEG_JOINTS))
        self.assertEqual(wheels.params["asset_cfg"].joint_names, list(JOINTS[12:]))
        self.assertEqual(leg_eff.params["asset_cfg"].joint_names, list(LEG_JOINTS))
        self.assertEqual(wheel_eff.params["asset_cfg"].joint_names, list(JOINTS[12:]))
        self.assertTrue(set(legs.params["asset_cfg"].joint_names).isdisjoint(
            wheels.params["asset_cfg"].joint_names))
        self.assertEqual(legs.params["stiffness_distribution_params"], LEG_STIFFNESS_SCALE_RANGE)
        self.assertEqual(legs.params["damping_distribution_params"], LEG_DAMPING_SCALE_RANGE)
        self.assertIsNone(wheels.params["stiffness_distribution_params"])
        self.assertEqual(wheels.params["damping_distribution_params"], WHEEL_DAMPING_SCALE_RANGE)
        self.assertEqual(leg_eff.params["effort_distribution_params"], MOTOR_STRENGTH_EFFORT_SCALE_RANGE)
        self.assertEqual(wheel_eff.params["effort_distribution_params"], MOTOR_STRENGTH_EFFORT_SCALE_RANGE)
        offset = cfg.events.randomize_motor_zero_offset
        self.assertIs(offset.func, randomize_action_joint_pos_offset)
        self.assertEqual(offset.params["action_term_name"], "joint_pos")
        leg_fric = cfg.events.randomize_leg_joint_friction
        whl_fric = cfg.events.randomize_wheel_joint_friction
        self.assertEqual((leg_fric.mode, whl_fric.mode), ("startup", "startup"))
        self.assertIs(leg_fric.func, randomize_joint_friction)
        self.assertIs(whl_fric.func, randomize_joint_friction)
        self.assertEqual(leg_fric.params["asset_cfg"].joint_names, list(LEG_JOINTS))
        self.assertEqual(whl_fric.params["asset_cfg"].joint_names, list(JOINTS[12:]))
        self.assertEqual(leg_fric.params["friction_distribution_params"], LEG_JOINT_FRICTION_RANGE_NM)
        self.assertEqual(whl_fric.params["friction_distribution_params"], WHEEL_JOINT_FRICTION_RANGE_NM)

    def test_upstream_motor_zero_offset_is_partial_and_does_not_accumulate(self):
        torch.manual_seed(42)
        baseline = torch.arange(36, dtype=torch.float32).reshape(3, 12) / 20
        action = NS(_offset=baseline.clone())
        env = NS(scene=NS(num_envs=3), device="cpu",
                 action_manager=NS(get_term=lambda name: action if name == "joint_pos" else None))
        term = configured().events.randomize_motor_zero_offset
        for _ in range(20):
            term.func(env, [0, 2], **term.params)
            self.assertLessEqual((action._offset - baseline).abs().max().item(), 0.035001)
            torch.testing.assert_close(action._offset[1], baseline[1], rtol=0, atol=0)

    def test_material_and_push_use_official_ranges(self):
        from go2_rl_lab.tasks.mixed.env_cfg import EventCfg
        cfg = configured()
        official = EventCfg()
        self.assertEqual(cfg.sim.physics.solver_cfg.njmax, SOLVER_NJMAX)
        self.assertEqual(cfg.sim.physics.solver_cfg.terrain_friction_floor.terrain_mu, TERRAIN_BASE_FRICTION)
        self.assertEqual(cfg.sim.physics.solver_cfg.terrain_friction_floor.default_robot_mu, DEFAULT_ROBOT_FRICTION)
        mat = cfg.events.randomize_rigid_body_material
        self.assertIs(mat.func, randomize_floor_material)
        self.assertEqual(mat.mode, "startup")
        self.assertEqual(mat.params["low_friction_range"], CERAMIC_TILE_FRICTION_RANGE)
        self.assertEqual(mat.params["high_friction_range"], NORMAL_FLOOR_FRICTION_RANGE)
        self.assertEqual(mat.params["low_friction_prob"], CERAMIC_TILE_FRICTION_PROB)
        self.assertEqual(mat.params["shape_jitter_range"], PER_SHAPE_FRICTION_JITTER_RANGE)
        push = cfg.events.randomize_push_robot
        self.assertIs(push.func, official.randomize_push_robot.func)
        self.assertEqual(push.mode, "interval")
        self.assertEqual(push.params["velocity_range"], {
            "x": (-PUSH_VEL_RANGE_MPS, PUSH_VEL_RANGE_MPS),
            "y": (-PUSH_VEL_RANGE_MPS, PUSH_VEL_RANGE_MPS),
            "roll": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
            "pitch": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
            "yaw": (-PUSH_ANG_RANGE_RAD_S, PUSH_ANG_RANGE_RAD_S),
        })
        self.assertEqual(cfg.events.randomize_push_robot.interval_range_s, (3.0, 5.0))

    def test_actual_com_bucket_assignment_is_bounded_and_idempotent(self):
        cfg = configured().sim.physics.solver_cfg.body_com_buckets
        count = 1001
        builder = NS(world_count=count, body_world=list(range(count)) + [-1],
                     body_label=[f"/World/envs/env_{i}/Robot/Geometry/base_link" for i in range(count)] + ["ground"],
                     body_com=[(0., 0., 0.) for _ in range(count)] + [(9., 9., 9.)])
        report = apply_body_com_buckets(builder, cfg)
        values = np.asarray([list(v) for v in builder.body_com[:count]])
        self.assertTrue(np.all((values >= [BODY_COM_X_RANGE_M[0], BODY_COM_Y_RANGE_M[0], BODY_COM_Z_RANGE_M[0]])
                               & (values <= [BODY_COM_X_RANGE_M[1], BODY_COM_Y_RANGE_M[1], BODY_COM_Z_RANGE_M[1]])))
        self.assertTrue(np.any(values[:, 0] < 0.) and np.any(values[:, 0] > 0.))
        self.assertLessEqual(max(report.joint_bucket_counts) - min(report.joint_bucket_counts), 1)
        self.assertEqual(builder.body_com[-1], (9., 9., 9.))
        self.assertTrue(apply_body_com_buckets(builder, cfg).already_applied)
        np.testing.assert_array_equal(values, np.asarray([list(v) for v in builder.body_com[:count]]))

    def test_v0722_correlated_heavy_forward_com_base_mass_disjoint_split(self):
        from unittest.mock import patch
        from thunder_lab3.tasks.thunder.config import (
            BODY_COM_NUM_BUCKETS,
            HEAVY_FORWARD_COM_PAYLOAD_PROB,
            HEAVY_FORWARD_COM_X_THRESHOLD_M,
            HEAVY_FORWARD_MASS_ADD_RANGE_KG,
        )

        cfg = configured()
        self.assertEqual(cfg.sim.physics.solver_cfg.body_com_buckets.num_buckets, BODY_COM_NUM_BUCKETS)
        self.assertEqual(BODY_COM_NUM_BUCKETS, 32)
        self.assertIs(cfg.events.randomize_rigid_body_mass_base.func, randomize_correlated_base_mass)

        torch.manual_seed(7)
        n = 400
        dx = np.linspace(-0.05, 0.065, n, dtype=np.float32)
        robot = NS(device="cpu")
        env = NS(num_envs=n, device="cpu", scene={"robot": robot})
        term_cfg = NS(params={
            "asset_cfg": NS(name="robot", body_ids=[0]),
            "mass_distribution_params": BASE_MASS_ADD_RANGE_KG,
            "operation": "add",
            "distribution": "uniform",
            "recompute_inertia": True,
            "min_mass": 1e-6,
        })
        term = randomize_correlated_base_mass(term_cfg, env)
        calls = []

        def fake_super_call(self_obj, e, env_ids, *, asset_cfg, mass_distribution_params, operation, distribution, recompute_inertia, min_mass):
            calls.append((torch.as_tensor(env_ids).tolist(), mass_distribution_params, operation, recompute_inertia))

        prev_dx = NewtonThunderMJWarpManager._last_base_com_dx
        try:
            NewtonThunderMJWarpManager._last_base_com_dx = dx
            with patch("thunder_lab3.tasks.thunder.mdp.randomization.mdp.randomize_rigid_body_mass.__call__", side_effect=fake_super_call, autospec=True):
                term(
                    env,
                    None,
                    asset_cfg=term_cfg.params["asset_cfg"],
                    mass_distribution_params=BASE_MASS_ADD_RANGE_KG,
                    operation="add",
                    recompute_inertia=True,
                    heavy_forward_com_prob=HEAVY_FORWARD_COM_PAYLOAD_PROB,
                    heavy_forward_com_threshold_m=HEAVY_FORWARD_COM_X_THRESHOLD_M,
                    heavy_mass_add_range_kg=HEAVY_FORWARD_MASS_ADD_RANGE_KG,
                )
        finally:
            NewtonThunderMJWarpManager._last_base_com_dx = prev_dx

        self.assertEqual(len(calls), 2)
        normal_ids, normal_range, _, _ = calls[0]
        heavy_ids, heavy_range, _, _ = calls[1]
        # Disjoint union covering all n envs (zero double-adding!)
        self.assertEqual(len(set(normal_ids) & set(heavy_ids)), 0)
        self.assertEqual(len(set(normal_ids) | set(heavy_ids)), n)
        self.assertEqual(normal_range, BASE_MASS_ADD_RANGE_KG)
        self.assertEqual(heavy_range, HEAVY_FORWARD_MASS_ADD_RANGE_KG)
        self.assertGreater(len(heavy_ids), 20)
        # Every heavy_id strictly has forward CoM dx >= threshold!
        self.assertTrue(all(dx[i] >= HEAVY_FORWARD_COM_X_THRESHOLD_M for i in heavy_ids))

    def test_com_bucket_rejects_unmatched_robot_asset(self):
        cfg = configured().sim.physics.solver_cfg.body_com_buckets
        builder = NS(world_count=1, body_world=[0], body_label=["/Robot/base"], body_com=[(0., 0., 0.)])
        with self.assertRaisesRegex(ValueError, "exactly one body"):
            apply_body_com_buckets(builder, cfg)

    def test_wheel_radius_margin_compensation_is_exact_idempotent_and_scoped(self):
        from newton import GeoType, ShapeFlags

        cfg = configured().sim.physics.solver_cfg.wheel_radius_compensation
        # 2 worlds x (base + 4 foot links), each foot has visual mesh + cylinder collider, plus 1 base box + 1 terrain mesh.
        body_world, body_label = [], []
        shape_body, shape_type, shape_flags, shape_scale, shape_col_r = [], [], [], [], []
        for w in range(2):
            base_bid = len(body_world)
            body_world.append(w)
            body_label.append(f"/World/envs/env_{w}/Robot/Geometry/base_link")
            shape_body.append(base_bid)
            shape_type.append(GeoType.BOX)
            shape_flags.append(int(ShapeFlags.COLLIDE_SHAPES))
            shape_scale.append((0.21, 0.13, 0.08))
            shape_col_r.append(0.30)
            for leg in ("fr", "fl", "rr", "rl"):
                bid = len(body_world)
                body_world.append(w)
                body_label.append(f"/World/envs/env_{w}/Robot/Geometry/base_link/{leg}_foot_Link")
                # Visual mesh (must not be touched)
                shape_body.append(bid)
                shape_type.append(GeoType.MESH)
                shape_flags.append(int(ShapeFlags.VISIBLE))
                shape_scale.append((1.0, 1.0, 1.0))
                shape_col_r.append(0.136)
                # Wheel cylinder collider (must be reduced 0.100 -> 0.090)
                shape_body.append(bid)
                shape_type.append(GeoType.CYLINDER)
                shape_flags.append(int(ShapeFlags.COLLIDE_SHAPES))
                shape_scale.append((0.100, 0.025585, 0.0))
                shape_col_r.append(0.125585)
        # Global static terrain shape
        shape_body.append(-1)
        shape_type.append(GeoType.MESH)
        shape_flags.append(int(ShapeFlags.COLLIDE_SHAPES))
        shape_scale.append((1.0, 1.0, 1.0))
        shape_col_r.append(10.0)

        builder = NS(
            world_count=2,
            body_world=body_world,
            body_label=body_label,
            shape_body=shape_body,
            shape_type=shape_type,
            shape_flags=shape_flags,
            shape_scale=shape_scale,
            shape_collision_radius=shape_col_r,
        )
        report = apply_wheel_radius_margin_compensation(builder, cfg)
        self.assertEqual(report.num_worlds, 2)
        self.assertEqual(report.compensated_shapes, 8)
        self.assertFalse(report.already_applied)
        self.assertAlmostEqual(report.original_radius_range_m[0], 0.100, places=6)
        self.assertAlmostEqual(report.compensated_radius_range_m[0], 0.090, places=6)
        # Idempotent second call must not double-subtract.
        second = apply_wheel_radius_margin_compensation(builder, cfg)
        self.assertTrue(second.already_applied)
        for st, sf, sc, cr in zip(builder.shape_type, builder.shape_flags, builder.shape_scale, builder.shape_collision_radius):
            if st == GeoType.CYLINDER and (sf & int(ShapeFlags.COLLIDE_SHAPES)):
                self.assertAlmostEqual(sc[0], 0.090, places=6)
                self.assertAlmostEqual(sc[1], 0.025585, places=6)
                self.assertAlmostEqual(cr, 0.115585, places=6)
            elif st == GeoType.BOX:
                self.assertEqual(sc, (0.21, 0.13, 0.08))
            else:
                self.assertEqual(sc, (1.0, 1.0, 1.0))

        # Missing wheel cylinder must fail loudly.
        bad_builder = NS(
            world_count=1,
            body_world=[0],
            body_label=["/World/envs/env_0/Robot/Geometry/base_link"],
            shape_body=[0],
            shape_type=[GeoType.BOX],
            shape_flags=[int(ShapeFlags.COLLIDE_SHAPES)],
            shape_scale=[(0.2, 0.1, 0.1)],
            shape_collision_radius=[0.3],
        )
        with self.assertRaisesRegex(ValueError, "exactly 4 cylinder colliders"):
            apply_wheel_radius_margin_compensation(bad_builder, cfg)

    def test_randomize_joint_friction_writes_dry_friction_only_without_viscous_override(self):
        from isaaclab.managers import EventTermCfg, SceneEntityCfg

        torch.manual_seed(5)
        written = {}
        asset = NS(
            num_instances=4,
            num_joints=6,
            device="cpu",
            data=NS(joint_friction_coeff=NS(torch=torch.zeros(4, 6))),
            write_joint_friction_coefficient_to_sim_index=lambda **kw: written.update(kw),
        )
        env = NS(scene={"robot": asset})
        asset_cfg = SceneEntityCfg("robot")
        asset_cfg.joint_ids = [0, 1, 2, 3]
        cfg = EventTermCfg(
            func=randomize_joint_friction,
            mode="startup",
            params={"asset_cfg": asset_cfg, "friction_distribution_params": LEG_JOINT_FRICTION_RANGE_NM},
        )
        term = randomize_joint_friction(cfg, env)
        term(env, None, asset_cfg, LEG_JOINT_FRICTION_RANGE_NM)
        vals = written["joint_friction_coeff"]
        self.assertEqual(vals.shape, (4, 4))
        self.assertIsNone(written["joint_dynamic_friction_coeff"])
        self.assertIsNone(written["joint_viscous_friction_coeff"])
        self.assertTrue(bool(((vals >= 0.0) & (vals <= 1.5)).all()))
        self.assertGreater(float(vals.max()), 0.2)
        # Tensor env_ids indexing also works cleanly.
        term(env, torch.tensor([1, 3]), asset_cfg, WHEEL_JOINT_FRICTION_RANGE_NM)
        self.assertEqual(written["joint_friction_coeff"].shape, (2, 4))
        self.assertTrue(bool((written["joint_friction_coeff"] <= 0.30001).all()))

    def test_randomize_floor_material_preserves_ceramic_tile_and_raises_uphill_slope_floor(self):
        from unittest.mock import patch
        from isaaclab.managers import EventTermCfg, SceneEntityCfg

        torch.manual_seed(11)
        n_envs, n_shapes = 400, 4
        mu_buf = torch.zeros(n_envs, n_shapes)
        rest_buf = torch.zeros(n_envs, n_shapes)
        changed = []
        root_view = NS(get_attribute=lambda name, model: (mu_buf if "mu" in name else rest_buf)[:, None, :])
        asset = NS(_root_view=root_view)
        terrain = NS(
            cfg=NS(terrain_type="generator", terrain_generator=NS(sub_terrains={"flat": None, "hf_pyramid_slope_inv": None})),
            terrain_types=torch.arange(n_envs),
        )
        class Scene(dict):
            pass
        scene = Scene(robot=asset)
        scene.terrain = terrain
        env = NS(
            num_envs=n_envs,
            device="cpu",
            scene=scene,
            sim=NS(physics_manager=NS(get_model=lambda: None, add_model_change=lambda f: changed.append(f))),
        )
        asset_cfg = SceneEntityCfg("robot", body_names=".*")
        asset_cfg.body_ids = slice(None)
        cfg = EventTermCfg(func=randomize_floor_material, mode="startup", params={"asset_cfg": asset_cfg})
        term = randomize_floor_material(cfg, env)
        uphill_mask = (torch.arange(n_envs) >= 200) & (torch.arange(n_envs) < 350)
        bridge_mask = torch.arange(n_envs) >= 350
        flat_mask = torch.arange(n_envs) < 200
        with patch("thunder_lab3.tasks.thunder.mdp.randomization.get_assigned_terrain_masks",
                   return_value={"flat": flat_mask, "hf_pyramid_slope_inv": uphill_mask, "slope_bridge": bridge_mask}):
            term(env, None, asset_cfg)
        self.assertTrue(len(changed) == 1)
        other_mu = mu_buf[:200]
        uphill_mu = mu_buf[200:350]
        bridge_mu = mu_buf[350:]
        # Clean Stage-1 normal floor friction [0.35, 1.50] with +-15% per-wheel jitter
        self.assertGreaterEqual(float(other_mu.min()), NORMAL_FLOOR_FRICTION_RANGE[0] * PER_SHAPE_FRICTION_JITTER_RANGE[0] - 1.0e-5)
        self.assertLessEqual(float(other_mu.max()), min(1.80, NORMAL_FLOOR_FRICTION_RANGE[1] * PER_SHAPE_FRICTION_JITTER_RANGE[1]) + 1.0e-5)
        # 40-deg slope envs use physically climbable [1.00, 1.50] floor (with 0.85x jitter >= 0.850 > tan(40 deg))
        self.assertGreaterEqual(float(uphill_mu.min()), UPHILL_SLOPE_LOW_FRICTION_RANGE[0] * PER_SHAPE_FRICTION_JITTER_RANGE[0] - 1.0e-5)
        self.assertLessEqual(float(uphill_mu.max()), min(1.80, UPHILL_SLOPE_HIGH_FRICTION_RANGE[1] * PER_SHAPE_FRICTION_JITTER_RANGE[1]) + 1.0e-5)
        # slope_bridge envs cover real dry concrete mu=0.85 via SLOPE_BRIDGE_FRICTION_RANGE (0.72, 1.40)
        self.assertGreaterEqual(float(bridge_mu.min()), SLOPE_BRIDGE_FRICTION_RANGE[0] * PER_SHAPE_FRICTION_JITTER_RANGE[0] - 1.0e-5)
        self.assertLessEqual(float(bridge_mu.max()), min(1.80, SLOPE_BRIDGE_FRICTION_RANGE[1] * PER_SHAPE_FRICTION_JITTER_RANGE[1]) + 1.0e-5)
        self.assertLess(float(bridge_mu.min()), 0.85)


if __name__ == "__main__":
    unittest.main()
