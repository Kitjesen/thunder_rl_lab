"""Numerical equivalence & cache invalidation checks for performance optimizations."""
from __future__ import annotations

from types import SimpleNamespace as NS
import unittest

import torch

from thunder_lab3.tasks.climb.config import (
    CLIMB_NOSE_BOXES_B,
    CLIMB_NOSE_WALL_MAX_PENALTY,
    CLIMB_NOSE_WALL_SAFE_MARGIN_M,
    _CARDINAL_NORMALS,
    _BOX_EDGES,
    _UNIT_BOX_SIGNS,
    _quat_rotate_wxyz,
    apply_straight_command_snap,
    compute_nose_wall_closing_penalty,
)
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS

try:
    from isaaclab.managers import ObservationTermCfg
    from tensordict import TensorDict
    from rsl_rl.moe_cts import ActorCriticMoECTS, MoECTS, MoeCtsRolloutStorage
    from rsl_rl.moe_cts.modules.moe import Experts
    from thunder_lab3.tasks.climb.mdp import rewards as climb_rewards
    from thunder_lab3.tasks.climb.mdp.actions import _ActionDelayMixin
    from thunder_lab3.tasks.thunder.mdp.observations import NoisyPolicyFrame
    from thunder_lab3.tasks.thunder.mdp.symmetry import (
        FOOT_PERM,
        GAIN_PERM,
        JOINT_PERM,
        ThunderSymmetry,
        ThunderSymmetryMapper,
    )
    from thunder_lab3.tasks.thunder.mdp.terms import TerrainProgress
    _HAS_FULL_STACK = True
except ModuleNotFoundError:
    _HAS_FULL_STACK = False


def _ref_compute_nose_wall_closing_penalty(
    root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w, env_origins,
    wall_r, wall_z_lo, wall_z_hi, wall_face, active, nose_boxes_b=CLIMB_NOSE_BOXES_B,
    safe_margin_m=CLIMB_NOSE_WALL_SAFE_MARGIN_M, response_time_s=0.040, decel_mps2=8.0,
    scale_m=0.040, max_penalty=CLIMB_NOSE_WALL_MAX_PENALTY,
):
    device, dtype = root_pos_w.device, root_pos_w.dtype
    signs = torch.tensor(_UNIT_BOX_SIGNS, dtype=dtype, device=device)
    edge_a = torch.tensor([e[0] for e in _BOX_EDGES], dtype=torch.long, device=device)
    edge_b = torch.tensor([e[1] for e in _BOX_EDGES], dtype=torch.long, device=device)
    normals_lut = torch.tensor(_CARDINAL_NORMALS, dtype=dtype, device=device)
    rel_root = root_pos_w - env_origins
    z_lo = wall_z_lo.unsqueeze(1)
    z_hi = wall_z_hi.unsqueeze(1)
    pts_list, vel_list, val_list = [], [], []
    for center, half_ext in nose_boxes_b:
        c_t = torch.tensor(center, dtype=dtype, device=device)
        e_t = torch.tensor(half_ext, dtype=dtype, device=device)
        corners_b = c_t + signs * e_t
        r_w = _quat_rotate_wxyz(root_quat_w.unsqueeze(1), corners_b.unsqueeze(0))
        p_rel = rel_root.unsqueeze(1) + r_w
        w_exp = root_ang_vel_w.unsqueeze(1).expand_as(r_w)
        v_w = root_lin_vel_w.unsqueeze(1) + torch.linalg.cross(w_exp, r_w, dim=-1)
        c_valid = (p_rel[..., 2] >= z_lo) & (p_rel[..., 2] <= z_hi)
        pa, pb = p_rel[:, edge_a, :], p_rel[:, edge_b, :]
        va, vb = v_w[:, edge_a, :], v_w[:, edge_b, :]
        za, zb = pa[..., 2], pb[..., 2]
        dz = zb - za
        dz_safe = torch.where(dz.abs() > 1.0e-7, dz, torch.ones_like(dz))
        cross_hi = ((za - z_hi) * (zb - z_hi)) < 0.0
        t_hi = torch.where(cross_hi, (z_hi - za) / dz_safe, torch.zeros_like(dz)).clamp(0.0, 1.0)
        p_hi = pa + t_hi.unsqueeze(-1) * (pb - pa)
        v_hi = va + t_hi.unsqueeze(-1) * (vb - va)
        cross_lo = ((za - z_lo) * (zb - z_lo)) < 0.0
        t_lo = torch.where(cross_lo, (z_lo - za) / dz_safe, torch.zeros_like(dz)).clamp(0.0, 1.0)
        p_lo = pa + t_lo.unsqueeze(-1) * (pb - pa)
        v_lo = va + t_lo.unsqueeze(-1) * (vb - va)
        pts_list.extend([p_rel, p_hi, p_lo])
        vel_list.extend([v_w, v_hi, v_lo])
        val_list.extend([c_valid, cross_hi, cross_lo])
    pts = torch.cat(pts_list, dim=1)
    vels = torch.cat(vel_list, dim=1)
    valid = torch.cat(val_list, dim=1)
    n_dir = normals_lut[wall_face.long().clamp(0, 3)].unsqueeze(1)
    d_i = wall_r.unsqueeze(1) - (pts * n_dir).sum(dim=-1)
    u_i = torch.clamp((vels * n_dir).sum(dim=-1), min=0.0)
    d_req_i = float(safe_margin_m) + float(response_time_s) * u_i + (u_i * u_i) / (2.0 * float(decel_mps2))
    pen_i = torch.clamp((d_req_i - d_i) / float(scale_m), min=0.0, max=float(max_penalty))
    has_clipped = valid.any(dim=1)
    min_gap_m = torch.where(valid, d_i, torch.full_like(d_i, 1.0e4)).amin(dim=1)
    raw_pen = torch.where(valid, pen_i, torch.zeros_like(pen_i)).amax(dim=1)
    penalty = torch.where(active & has_clipped, raw_pen, torch.zeros_like(raw_pen))
    return penalty, min_gap_m, has_clipped


class PerfEquivalenceTests(unittest.TestCase):
    def test_nose_barrier_batched_matches_reference(self):
        torch.manual_seed(7)
        n = 64
        root_pos = torch.randn(n, 3) * 0.5 + torch.tensor([1.0, 0.0, 0.7])
        q = torch.randn(n, 4)
        q = q / q.norm(dim=-1, keepdim=True)
        lin_vel = torch.randn(n, 3) * 1.5
        ang_vel = torch.randn(n, 3) * 2.0
        origins = torch.randn(n, 3) * 0.1
        wall_r = torch.full((n,), 1.5)
        wall_zlo = torch.tensor([0.0, 0.4] * (n // 2))
        wall_zhi = wall_zlo + torch.linspace(0.2, 1.4, n)
        wall_face = torch.randint(0, 4, (n,))
        active = torch.rand(n) > 0.2

        ref = _ref_compute_nose_wall_closing_penalty(
            root_pos, q, lin_vel, ang_vel, origins, wall_r, wall_zlo, wall_zhi, wall_face, active
        )
        opt = compute_nose_wall_closing_penalty(
            root_pos, q, lin_vel, ang_vel, origins, wall_r, wall_zlo, wall_zhi, wall_face, active
        )
        torch.testing.assert_close(opt[0], ref[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(opt[1], ref[1], atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(opt[2], ref[2]))

    def test_straight_command_snap_equivalence(self):
        torch.manual_seed(1)
        cmd = torch.randn(32, 3)
        u = torch.rand(32)
        out = apply_straight_command_snap(cmd, straight_prob=0.5, rand_u=u)
        snap = (cmd[:, 0].abs() > 0.20) & (u < 0.5)
        ref = cmd.clone()
        ref[snap, 1] = 0.0
        ref[snap, 2] = 0.0
        self.assertTrue(torch.equal(out, ref))

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_symmetry_table_matches_exact_slicing(self):
        torch.manual_seed(3)
        x = torch.linspace(-0.8, 0.8, 17)
        y = torch.linspace(-0.5, 0.5, 11)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        starts = torch.stack((xx.flatten(), yy.flatten(), torch.full((187,), 20.0)), dim=-1)
        dirs = torch.tensor([0.0, 0.0, -1.0]).expand_as(starts).clone()
        robot = NS(joint_names=list(JOINTS), data=NS(default_joint_pos=NS(torch=torch.zeros(1, 16))))
        env = NS(scene={"robot": robot, "height_scanner": NS(ray_starts=NS(torch=starts[None]), ray_directions=NS(torch=dirs[None]))})
        mapper = ThunderSymmetryMapper(env)

        frame = torch.randn(10, 53)
        ref_frame = torch.cat((
            frame[..., :3] * frame.new_tensor([-1., 1., -1.]),
            frame[..., 3:6] * frame.new_tensor([1., -1., 1.]),
            frame[..., 6:9] * frame.new_tensor([1., -1., -1.]),
            -frame[..., 9:21][..., list(JOINT_PERM[:12])],
            -frame[..., 21:37][..., list(JOINT_PERM)],
            -frame[..., 37:53][..., list(JOINT_PERM)],
        ), dim=-1)
        self.assertTrue(torch.equal(mapper.reverse_frame(frame), ref_frame))

        critic = torch.randn(10, 309)
        ref_critic = torch.cat((
            critic[..., :3] * critic.new_tensor([1., -1., 1.]),
            critic[..., 3:6] * critic.new_tensor([-1., 1., -1.]),
            critic[..., 6:9] * critic.new_tensor([1., -1., 1.]),
            critic[..., 9:12] * critic.new_tensor([1., -1., -1.]),
            -critic[..., 12:24][..., list(JOINT_PERM[:12])],
            -critic[..., 24:40][..., list(JOINT_PERM)],
            -critic[..., 40:56][..., list(JOINT_PERM)],
            critic[..., 56:243].index_select(-1, mapper.height_perm),
            critic[..., 243:255][..., list(GAIN_PERM[:12])],
            critic[..., 255:271][..., list(GAIN_PERM)],
            critic[..., 271:273],
            -critic[..., 273:289][..., list(JOINT_PERM)],
            -critic[..., 289:305][..., list(JOINT_PERM)],
            critic[..., 305:309][..., list(FOOT_PERM)],
        ), dim=-1)
        self.assertTrue(torch.equal(mapper.reverse_critic(critic), ref_critic))

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_experts_bmm_forward_and_backward_equivalence(self):
        torch.manual_seed(11)
        exp = Experts(expert_num=8, input_dim=53, backbone_hidden_dims=(64, 32), expert_hidden_dim=32, output_dim=16)
        x = torch.randn(32, 53, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        out_bmm = exp(x)
        loss_bmm = out_bmm.square().sum()
        loss_bmm.backward()
        grads_bmm = [p.grad.detach().clone() for p in exp.parameters()]

        exp.zero_grad()
        shared = exp.backbone(x_ref).unsqueeze(-1)
        out_conv = exp.experts(shared).squeeze(-1).reshape(-1, exp.expert_num, exp.output_dim)
        out_conv.square().sum().backward()
        grads_conv = [p.grad.detach().clone() for p in exp.parameters()]

        torch.testing.assert_close(out_bmm, out_conv, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        for gb, gc in zip(grads_bmm, grads_conv):
            torch.testing.assert_close(gb, gc, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_actor_critic_evaluate_precomputed_latent(self):
        torch.manual_seed(19)
        obs = TensorDict(
            {"policy": torch.randn(8, 530), "single_obs": torch.randn(8, 53), "critic": torch.randn(8, 309)},
            batch_size=[8],
        )
        ac = ActorCriticMoECTS(obs, {"policy": ["policy"], "critic": ["critic"]}, num_actions=16)
        ac.eval()
        ac.act(obs, is_teacher=False, student_grad=True)
        v_pre = ac.evaluate(obs, is_teacher=False, precomputed_latent=ac._last_student_latent)
        v_fresh = ac.evaluate(obs, is_teacher=False)
        self.assertTrue(torch.equal(v_pre, v_fresh))

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_reward_step_cache_invalidates_on_inplace_mutation(self):
        from thunder_lab3.tasks.climb.terrain_cfg import climb_terrain_cfg
        gen_cfg = climb_terrain_cfg()
        gen_cfg.num_rows = 14
        gen_cfg.num_cols = 16
        root_pos = torch.tensor([[0.0, 0.0, 0.45]])
        x = torch.linspace(-0.8, 0.8, 17)
        y = torch.linspace(-0.5, 0.5, 11)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        starts = torch.stack((xx.flatten(), yy.flatten(), torch.full((187,), 20.0)), dim=-1)
        hits = torch.zeros(1, 187, 3)
        robot = NS(data=NS(root_pos_w=NS(torch=root_pos)))
        hs = NS(cfg=NS(pattern_cfg=NS(resolution=0.1)), ray_starts=NS(torch=starts[None]), data=NS(ray_hits_w=NS(torch=hits)))
        terrain = NS(cfg=NS(terrain_generator=gen_cfg), terrain_levels=torch.tensor([10]), terrain_types=torch.tensor([0]))
        env = NS(device="cpu", common_step_counter=5, scene=NS(robot=robot, height_scanner=hs, terrain=terrain, env_origins=torch.zeros(1, 3)))
        env.scene = {"robot": robot, "height_scanner": hs, "terrain": terrain}
        env.scene = type("_S", (dict,), {"__getattr__": lambda s, k: s[k], "terrain": terrain, "env_origins": torch.zeros(1, 3)})(
            robot=robot, height_scanner=hs, terrain=terrain
        )
        m1 = climb_rewards._active_climb_zone_mask(env).clone()
        self.assertFalse(bool(m1.item()))
        # Mutate root_pos_w in place WITHOUT incrementing common_step_counter!
        root_pos[:, 2] = 0.80
        m2 = climb_rewards._active_climb_zone_mask(env).clone()
        self.assertTrue(bool(m2.item()))

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_symmetry_reverse_obs_tensordict_and_dict(self):
        torch.manual_seed(29)
        x = torch.linspace(-0.8, 0.8, 17)
        y = torch.linspace(-0.5, 0.5, 11)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        starts = torch.stack((xx.reshape(-1), yy.reshape(-1), torch.full((187,), 0.5)), dim=-1)
        dirs = torch.tensor([0.0, 0.0, -1.0]).expand(187, 3).contiguous()
        env = NS(
            scene={
                "robot": NS(joint_names=list(JOINTS), data=NS(default_joint_pos=torch.zeros(1, len(JOINTS)))),
                "height_scanner": NS(ray_starts=starts, ray_directions=dirs),
            }
        )
        mapper = ThunderSymmetryMapper(env)
        obs_dict = {
            "policy": torch.randn(4, 530),
            "single_obs": torch.randn(4, 53),
            "critic": torch.randn(4, 309),
        }
        obs_orig = {k: v.clone() for k, v in obs_dict.items()}
        rev_dict = mapper.reverse_obs(obs_dict)
        self.assertIsInstance(rev_dict, dict)
        for k, v in obs_dict.items():
            self.assertTrue(torch.equal(v, obs_orig[k]))
        self.assertTrue(torch.equal(rev_dict["single_obs"], mapper.reverse_frame(obs_dict["single_obs"])))
        self.assertTrue(torch.equal(rev_dict["critic"], mapper.reverse_critic(obs_dict["critic"])))

        td = TensorDict(obs_dict, batch_size=[4])
        rev_td = mapper.reverse_obs(td)
        self.assertIsInstance(rev_td, TensorDict)
        self.assertEqual(rev_td.batch_size, td.batch_size)
        for k in ("policy", "single_obs", "critic"):
            self.assertTrue(torch.equal(rev_td[k], rev_dict[k]))

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_terrain_progress_branchless_accumulate_matches_indexed(self):
        torch.manual_seed(31)
        n = 12
        quats = torch.randn(n, 4)
        quats = quats / quats.norm(dim=-1, keepdim=True)
        grav = torch.tensor([[0.0, 0.0, -1.0]] * (n // 2) + [[0.8, 0.2, -0.5]] * (n - n // 2))
        pos_init = torch.randn(n, 3)
        pos_next = pos_init + torch.randn(n, 3) * 0.25
        origins = torch.randn(n, 3)
        ep_len = torch.tensor([0, 3, 5, 0, 10, 2, 1, 0, 8, 9, 4, 6])
        cmd = torch.randn(n, 3)

        def make_tp():
            root_pos_box = [pos_init.clone()]
            robot_data = NS(
                root_pos_w=NS(torch=pos_init.clone()),
                root_quat_w=NS(torch=quats.clone()),
                projected_gravity_b=NS(torch=grav.clone()),
            )
            tp = TerrainProgress()
            tp.num_envs = n
            tp.device = "cpu"
            tp.robot = NS(data=robot_data)
            tp.command = cmd.clone()
            tp._env = NS(
                common_step_counter=7,
                step_dt=0.02,
                episode_length_buf=ep_len.clone(),
                scene=NS(env_origins=origins.clone()),
            )
            tp._init_travel_statistics()
            tp.travel_step = torch.tensor([-1, 7, 6, 6, 7, 5, 4, 3, 2, 7, 1, 0], dtype=torch.long)
            tp.tilt_duration = torch.full((n,), 0.19)
            robot_data.root_pos_w = NS(torch=pos_next.clone())
            return tp

        tp_fast = make_tp()
        tp_ref = make_tp()
        tp_fast.accumulate(None)
        tp_ref.accumulate(torch.arange(n))
        for attr in (
            "travel_expected",
            "travel_progress",
            "travel_peak",
            "travel_radius",
            "tilt_duration",
            "travel_failed",
            "travel_previous",
            "travel_yaw",
            "travel_step",
        ):
            self.assertTrue(
                torch.equal(getattr(tp_fast, attr), getattr(tp_ref, attr)),
                msg=f"Mismatch in {attr}",
            )

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_reward_step_cache_hits_across_proxy_views_and_invalidates(self):
        from thunder_lab3.tasks.climb.terrain_cfg import climb_terrain_cfg

        class _ProxyView:
            def __init__(self, base: torch.Tensor):
                self._base = base

            @property
            def torch(self):
                # Emulate IsaacLab 3 ProxyArray returning a fresh Tensor wrapper on each access.
                return self._base.view_as(self._base)

        gen_cfg = climb_terrain_cfg()
        gen_cfg.num_rows = 14
        gen_cfg.num_cols = 16
        root_pos = torch.tensor([[0.0, 0.0, 0.45]])
        lin_vel_w = torch.tensor([[0.5, 0.1, 0.0]])
        lin_vel_b = torch.tensor([[0.5, 0.1, 0.0]])
        desired_yaw = torch.zeros(1)
        cmd_full = torch.tensor([[0.6, 0.0, 0.0]])
        hist = torch.zeros(1, 3, 4, 3)
        x = torch.linspace(-0.8, 0.8, 17)
        y = torch.linspace(-0.5, 0.5, 11)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        starts = torch.stack((xx.flatten(), yy.flatten(), torch.full((187,), 20.0)), dim=-1)
        hits = torch.zeros(1, 187, 3)

        robot = NS(
            data=NS(
                root_pos_w=_ProxyView(root_pos),
                root_lin_vel_w=_ProxyView(lin_vel_w),
                root_lin_vel_b=_ProxyView(lin_vel_b),
            )
        )
        hs = NS(cfg=NS(pattern_cfg=NS(resolution=0.1)), ray_starts=NS(torch=starts[None]), data=NS(ray_hits_w=_ProxyView(hits)))
        sensor = NS(data=NS(net_normal_forces_w_history=_ProxyView(hist)))
        terrain = NS(cfg=NS(terrain_generator=gen_cfg), terrain_levels=torch.tensor([10]), terrain_types=torch.tensor([0]))
        cmd_term = NS(desired_yaw=desired_yaw)
        cmd_mgr = NS(get_command=lambda name: cmd_full.view_as(cmd_full), get_term=lambda name: cmd_term)
        scene = type(
            "_S2",
            (dict,),
            {"__getattr__": lambda s, k: s[k], "terrain": terrain, "env_origins": torch.zeros(1, 3)},
        )(robot=robot, height_scanner=hs, wheel_contacts=sensor, terrain=terrain)
        env = NS(device="cpu", common_step_counter=9, scene=scene, command_manager=cmd_mgr)

        st1 = climb_rewards._compute_climb_step_state(env)
        st2 = climb_rewards._compute_climb_step_state(env)
        self.assertIs(st1, st2)

        p1 = climb_rewards._contact_peak_all(env, "wheel_contacts")
        p2 = climb_rewards._contact_peak_all(env, "wheel_contacts")
        self.assertIs(p1, p2)

        s1 = climb_rewards._cmd_frame_speeds(env, "robot", "base_velocity")
        s2 = climb_rewards._cmd_frame_speeds(env, "robot", "base_velocity")
        self.assertIs(s1, s2)

        v1 = climb_rewards._anti_dodge_vel_exp(env, "base_velocity", 0.35, NS(name="robot"))
        v2 = climb_rewards._anti_dodge_vel_exp(env, "base_velocity", 0.35, NS(name="robot"))
        self.assertIs(v1, v2)

        # In-place mutation must still invalidate caches without advancing step counter.
        root_pos[:, 2] = 0.80
        hist[:, 1, 2, 0] = 42.0
        cmd_full[:, 0] = 1.2
        st3 = climb_rewards._compute_climb_step_state(env)
        p3 = climb_rewards._contact_peak_all(env, "wheel_contacts")
        s3 = climb_rewards._cmd_frame_speeds(env, "robot", "base_velocity")
        v3 = climb_rewards._anti_dodge_vel_exp(env, "base_velocity", 0.35, NS(name="robot"))
        self.assertIsNot(st1, st3)
        self.assertIsNot(p1, p3)
        self.assertIsNot(s1, s3)
        self.assertIsNot(v1, v3)
        self.assertAlmostEqual(float(p3[0, 2]), 42.0, places=5)

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_inference_mode_caches_never_touch_version_counter(self):
        from thunder_lab3.tasks.climb.terrain_cfg import climb_terrain_cfg

        gen_cfg = climb_terrain_cfg()
        gen_cfg.num_rows = 14
        gen_cfg.num_cols = 16
        x = torch.linspace(-0.8, 0.8, 17)
        y = torch.linspace(-0.5, 0.5, 11)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        starts = torch.stack((xx.flatten(), yy.flatten(), torch.full((187,), 20.0)), dim=-1)

        cmd_term = NS(
            desired_yaw=torch.zeros(2),
            nose_wall_active=torch.zeros(2, dtype=torch.bool),
            nose_wall_stage=torch.zeros(2, dtype=torch.long),
            nose_wall_face=torch.zeros(2, dtype=torch.long),
        )
        terrain = NS(
            cfg=NS(terrain_generator=gen_cfg),
            terrain_levels=torch.tensor([10, 10]),
            terrain_types=torch.tensor([0, 1]),
            climb_wall_table=None,
        )
        robot = NS(joint_names=list(JOINTS), data=NS())
        hs = NS(cfg=NS(pattern_cfg=NS(resolution=0.1)), ray_starts=NS(torch=starts[None]), data=NS())
        sensor = NS(data=NS())
        scene = type(
            "_SInf",
            (dict,),
            {"__getattr__": lambda s, k: s[k], "terrain": terrain, "env_origins": torch.zeros(2, 3)},
        )(robot=robot, height_scanner=hs, wheel_contacts=sensor, terrain=terrain)

        cmd_holder = [torch.zeros(2, 3)]
        act_holder = [torch.zeros(2, 16)]
        env = NS(
            num_envs=2,
            device="cpu",
            common_step_counter=3,
            cfg=NS(observations=NS(policy=NS(enable_corruption=True), single_obs=NS(enable_corruption=True))),
            scene=scene,
            command_manager=NS(get_command=lambda name: cmd_holder[0], get_term=lambda name: cmd_term),
            action_manager=NS(action=act_holder[0]),
        )
        noisy_term = NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame), env)

        with torch.inference_mode():
            root_pos = torch.tensor([[0.0, 0.0, 0.45], [0.85, 0.0, 0.50]])
            self.assertTrue(root_pos.is_inference())
            terrain.climb_wall_table = torch.tensor(
                [[[1.0, 1.40, 0.80, 0.0, 0.0]] * 16] * 14, dtype=torch.float32
            )
            self.assertTrue(terrain.climb_wall_table.is_inference())
            robot.data.root_pos_w = NS(torch=root_pos)
            robot.data.root_quat_w = NS(torch=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
            robot.data.root_lin_vel_w = NS(torch=torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]))
            robot.data.root_lin_vel_b = NS(torch=torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]))
            robot.data.root_ang_vel_w = NS(torch=torch.zeros(2, 3))
            robot.data.root_ang_vel_b = NS(torch=torch.zeros(2, 3))
            robot.data.projected_gravity_b = NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2))
            robot.data.body_pos_w = NS(torch=torch.tensor([[[1.30, -0.25, 0.11], [1.30, 0.25, 0.11]]] * 2))
            robot.data.joint_pos = NS(torch=torch.zeros(2, 16))
            robot.data.default_joint_pos = NS(torch=torch.zeros(2, 16))
            robot.data.joint_vel = NS(torch=torch.zeros(2, 16))
            robot.data.default_joint_vel = NS(torch=torch.zeros(2, 16))
            hs.data.ray_hits_w = NS(torch=torch.zeros(2, 187, 3))
            sensor.data.net_normal_forces_w_history = NS(torch=torch.zeros(2, 4, 2, 3))
            cmd_holder[0] = torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0]])
            act_holder[0] = torch.zeros(2, 16)
            env.action_manager.action = act_holder[0]

            st1 = climb_rewards._compute_climb_step_state(env)
            st2 = climb_rewards._compute_climb_step_state(env)
            self.assertIs(st1, st2)
            p1 = climb_rewards._contact_peak_all(env, "wheel_contacts")
            p2 = climb_rewards._contact_peak_all(env, "wheel_contacts")
            self.assertIs(p1, p2)
            s1 = climb_rewards._cmd_frame_speeds(env, "robot", "base_velocity")
            s2 = climb_rewards._cmd_frame_speeds(env, "robot", "base_velocity")
            self.assertIs(s1, s2)
            v1 = climb_rewards._anti_dodge_vel_exp(env, "base_velocity", 0.5, NS(name="robot"), flat_std=0.25)
            v2 = climb_rewards._anti_dodge_vel_exp(env, "base_velocity", 0.5, NS(name="robot"), flat_std=0.25)
            self.assertIs(v1, v2)
            pen = climb_rewards.nose_wall_closing_penalty(
                env,
                NS(name="robot"),
                NS(name="robot", body_ids=[0, 1]),
                NS(name="wheel_contacts", body_ids=[0, 1]),
            )
            self.assertEqual(pen.shape, (2,))
            o1 = noisy_term(env)
            o2 = noisy_term(env)
            self.assertIs(o1, o2)

            env.common_step_counter = 4
            st3 = climb_rewards._compute_climb_step_state(env)
            self.assertIsNot(st1, st3)
            o3 = noisy_term(env)
            self.assertFalse(torch.equal(o1, o3))

            noisy_term.reset(torch.tensor([0]))
            o4 = noisy_term(env)
            self.assertFalse(torch.equal(o3, o4))

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_action_delay_ring_buffer_step_and_reset(self):
        class _MockBaseAction:
            def __init__(self, cfg, env):
                self.cfg = cfg
                self._env = env
                self.num_envs = env.num_envs
                self.device = env.device
                self.action_dim = cfg.dim
                self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
                self._processed_actions = torch.zeros_like(self._raw_actions)

            def process_actions(self, actions: torch.Tensor) -> None:
                self._raw_actions[:] = actions
                self._processed_actions = actions.clone() * 2.0

            def reset(self, env_ids=None) -> None:
                return None

        class _MockDelayedAction(_ActionDelayMixin, _MockBaseAction):
            def __init__(self, cfg, env):
                super().__init__(cfg, env)
                self._init_delay_buffer()

            def process_actions(self, actions: torch.Tensor) -> None:
                super().process_actions(actions)
                self._apply_delay_process()

            def reset(self, env_ids=None) -> None:
                super().reset(env_ids)
                self._apply_delay_reset(env_ids)

        # 1. Fixed delays {0, 1, 2} inside inference_mode: step 0 returns current (zero stale-zero glitch)
        for fixed_d in (0, 1, 2):
            env = NS(num_envs=4, device="cpu", common_step_counter=0)
            term = _MockDelayedAction(NS(dim=3, min_delay_steps=fixed_d, max_delay_steps=fixed_d), env)
            history = []
            with torch.inference_mode():
                for step in range(5):
                    env.common_step_counter = step
                    raw = torch.full((4, 3), float(step + 1))
                    term.process_actions(raw)
                    history.append(term._processed_actions.clone())
                    self.assertTrue(torch.equal(term._raw_actions, raw))
                    expected_t = step - min(fixed_d, step)
                    torch.testing.assert_close(history[-1], torch.full((4, 3), 2.0 * float(expected_t + 1)))

                # Partial reset on env 1 clears only env 1's _term_age
                term.reset(torch.tensor([1]))
                env.common_step_counter = 5
                raw5 = torch.full((4, 3), 99.0)
                term.process_actions(raw5)
                torch.testing.assert_close(term._processed_actions[1], torch.full((3,), 198.0))
                if fixed_d > 0:
                    exp_other = 5 - fixed_d
                    torch.testing.assert_close(term._processed_actions[0], torch.full((3,), 2.0 * float(exp_other + 1)))

        # 2. Sibling leg + wheel share synchronized delay sample across partial & repeated resets
        torch.manual_seed(55)
        env = NS(num_envs=32, device="cpu", common_step_counter=10)
        leg = _MockDelayedAction(NS(dim=12, min_delay_steps=0, max_delay_steps=2), env)
        wheel = _MockDelayedAction(NS(dim=4, min_delay_steps=0, max_delay_steps=2), env)
        with torch.inference_mode():
            steps_a = env._thunder_climb_action_delay_steps.clone()
            ids = torch.tensor([0, 3, 7])
            leg.reset(ids)
            wheel.reset(ids)
            steps_b = env._thunder_climb_action_delay_steps.clone()
            # Un-reset rows keep their delay
            self.assertTrue(torch.equal(steps_a[1], steps_b[1]))
            # Repeated reset(None) at identical common_step_counter resamples cleanly and keeps leg/wheel synced
            leg.reset(None)
            wheel.reset(None)
            steps_c = env._thunder_climb_action_delay_steps.clone()
            self.assertFalse(torch.equal(steps_b, steps_c))
            self.assertIs(leg._ensure_shared_delay_steps(), wheel._ensure_shared_delay_steps())

    @unittest.skipUnless(_HAS_FULL_STACK, "Requires isaaclab, go2_rl_lab, and tensordict")
    def test_moects_sample_false_and_cached_epoch_equivalence(self):
        torch.manual_seed(17)
        obs = TensorDict(
            {"policy": torch.randn(6, 530), "single_obs": torch.randn(6, 53), "critic": torch.randn(6, 309)},
            batch_size=[6],
        )
        ac_base = ActorCriticMoECTS(obs, {"policy": ["policy"], "critic": ["critic"]}, num_actions=16)
        ac_base.eval()

        sampled = ac_base.act(obs, is_teacher=False, student_grad=True, sample=True)
        self.assertIsNotNone(sampled)
        mean_true = ac_base.action_mean.detach().clone()
        std_true = ac_base.action_std.detach().clone()
        ent_true = ac_base.entropy.detach().clone()
        lat_true = ac_base._last_student_latent.detach().clone()
        gate_true = ac_base._last_student_gating_weights.detach().clone()

        unsampled = ac_base.act(obs, is_teacher=False, student_grad=True, sample=False)
        self.assertIsNone(unsampled)
        self.assertTrue(torch.equal(ac_base.action_mean.detach(), mean_true))
        self.assertTrue(torch.equal(ac_base.action_std.detach(), std_true))
        self.assertTrue(torch.equal(ac_base.entropy.detach(), ent_true))
        self.assertTrue(torch.equal(ac_base._last_student_latent.detach(), lat_true))
        self.assertTrue(torch.equal(ac_base._last_student_gating_weights.detach(), gate_true))

        # Cached-epoch PPO batches vs fresh generator batches with ThunderSymmetry (cpu parity check)
        x = torch.linspace(-0.8, 0.8, 17)
        y = torch.linspace(-0.5, 0.5, 11)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        starts = torch.stack((xx.flatten(), yy.flatten(), torch.full((187,), 20.0)), dim=-1)
        dirs = torch.tensor([0.0, 0.0, -1.0]).expand_as(starts).clone()
        robot = NS(joint_names=list(JOINTS), data=NS(default_joint_pos=NS(torch=torch.zeros(1, 16))))
        sym_env = NS(scene={"robot": robot, "height_scanner": NS(ray_starts=NS(torch=starts[None]), ray_directions=NS(torch=dirs[None]))})
        sym1 = ThunderSymmetry(sym_env)
        sym2 = ThunderSymmetry(sym_env)

        num_envs, num_steps = 8, 4
        init_obs = TensorDict(
            {"policy": torch.randn(num_envs, 530), "single_obs": torch.randn(num_envs, 53), "critic": torch.randn(num_envs, 309)},
            batch_size=[num_envs],
        )
        ac1 = ActorCriticMoECTS(init_obs, {"policy": ["policy"], "critic": ["critic"]}, num_actions=16)
        ac2 = ActorCriticMoECTS(init_obs, {"policy": ["policy"], "critic": ["critic"]}, num_actions=16)
        ac2.load_state_dict({k: v.clone() for k, v in ac1.state_dict().items()})

        st1 = MoeCtsRolloutStorage(num_envs, 0, num_steps, init_obs, (16,), device="cpu")
        st2 = MoeCtsRolloutStorage(num_envs, 0, num_steps, init_obs, (16,), device="cpu")
        alg1 = MoECTS(ac1, st1, num_envs, num_learning_epochs=3, num_mini_batches=2, teacher_env_ratio=0.0, symmetry=sym1, device="cpu")
        alg2 = MoECTS(ac2, st2, num_envs, num_learning_epochs=3, num_mini_batches=2, teacher_env_ratio=0.0, symmetry=sym2, device="cpu")
        alg1._force_cache_epochs = True
        alg2._force_cache_epochs = False

        roll_obs = [
            TensorDict(
                {"policy": torch.randn(num_envs, 530), "single_obs": torch.randn(num_envs, 53), "critic": torch.randn(num_envs, 309)},
                batch_size=[num_envs],
            )
            for _ in range(num_steps + 1)
        ]
        roll_rew = [torch.randn(num_envs, 1) for _ in range(num_steps)]
        roll_done = [torch.zeros(num_envs, dtype=torch.bool) for _ in range(num_steps)]

        for alg in (alg1, alg2):
            torch.manual_seed(4242)
            for t in range(num_steps):
                alg.act(roll_obs[t])
                alg.process_env_step(roll_obs[t], roll_rew[t], roll_done[t], {})
            alg.compute_returns(roll_obs[-1])

        torch.manual_seed(999)
        loss1 = alg1.update()
        torch.manual_seed(999)
        loss2 = alg2.update()

        self.assertEqual(set(loss1.keys()), set(loss2.keys()))
        for k in loss1:
            self.assertAlmostEqual(loss1[k], loss2[k], delta=1e-6, msg=f"Loss mismatch on {k}")
        for k, v1 in ac1.state_dict().items():
            torch.testing.assert_close(v1, ac2.state_dict()[k], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
