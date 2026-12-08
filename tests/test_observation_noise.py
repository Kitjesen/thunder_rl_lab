"""Fresh actor noise must be the same sensor sample in current frame and history."""
from types import SimpleNamespace as NS
import unittest

import torch
from isaaclab.managers import ObservationTermCfg

from thunder_lab3.tasks.thunder.mdp.observations import NoisyPolicyFrame, policy_frame, _SharedFrameNoise
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS


def make_env(n=8):
    proxy=lambda value:NS(torch=value)
    data=NS(root_ang_vel_b=proxy(torch.zeros(n,3)),projected_gravity_b=proxy(torch.zeros(n,3)),
        joint_pos=proxy(torch.zeros(n,16)),default_joint_pos=proxy(torch.zeros(n,16)),
        joint_vel=proxy(torch.zeros(n,16)),default_joint_vel=proxy(torch.zeros(n,16)))
    return NS(num_envs=n,device='cpu',common_step_counter=0,
        cfg=NS(observations=NS(policy=NS(enable_corruption=True),single_obs=NS(enable_corruption=True))),
        scene={'robot':NS(joint_names=list(JOINTS),data=data)},
        command_manager=NS(get_command=lambda name:torch.zeros(n,3)),
        action_manager=NS(action=torch.zeros(n,16)))


class ObservationNoiseTests(unittest.TestCase):
    def test_raw_noise_amplitudes_and_unmodified_commands_actions(self):
        torch.manual_seed(42)
        env=make_env(2048)
        term=NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame),env)
        sample=term(env)
        # gyro: (0.10, 0.10, 0.04) white + 0.015 per-episode bias, scaled by 0.25
        maximum=torch.tensor([.02875,.02875,.01375]+[.05]*3+[0.]*3+[.03]*12+[.1]*16+[0.]*16)
        self.assertTrue(bool((sample.abs()<=maximum+1e-6).all()))
        self.assertTrue(bool((sample[:,maximum>0].abs().amax(0)>.85*maximum[maximum>0]).all()))
        self.assertTrue(torch.equal(sample[:,6:9],torch.zeros(2048,3)))
        self.assertTrue(torch.equal(sample[:,37:],torch.zeros(2048,16)))
        # The clean source used by the critic is neither mutated nor made noisy.
        self.assertTrue(torch.equal(policy_frame(env),torch.zeros(2048,53)))

    def test_gyro_bias_and_physical_encoder_zero_offset_coupling(self):
        torch.manual_seed(13)
        env = make_env(8)
        # Action offset = default - e -> real firmware reads q_enc = q_true + e => rel_q shifts by +e.
        delta = torch.full((8, 12), 0.03)
        pos_term = NS(_offset=delta.clone())
        env.action_manager.get_term = lambda name: pos_term if name == "joint_pos" else None
        term = NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame), env)
        term.state.imu_tilt_bias_rad = 0.0
        out0 = term(env)
        gb0 = term.state.gyro_bias.clone()
        self.assertTrue(bool((gb0.abs() <= 0.015001).all()))
        self.assertGreater(float(gb0.abs().max()), 0.002)
        # Mean observed rel_q shifts by -0.03 (e = default(0) - offset(+0.03) = -0.03) within +-0.03 white noise.
        self.assertLess(float(out0[:, 9:21].mean()), -0.015)
        # Clean policy_frame ignores encoder zero offset.
        self.assertTrue(torch.equal(policy_frame(env)[:, 9:21], torch.zeros(8, 12)))
        # Gyro bias stays constant within episode and refreshes only on partial reset.
        env.common_step_counter += 1
        _out1 = term(env)
        self.assertTrue(torch.equal(term.state.gyro_bias, gb0))
        term.reset(torch.tensor([2, 5]))
        env.common_step_counter += 1
        _out2 = term(env)
        keep = [i for i in range(8) if i not in (2, 5)]
        self.assertTrue(torch.equal(term.state.gyro_bias[keep], gb0[keep]))
        self.assertFalse(torch.equal(term.state.gyro_bias[[2, 5]], gb0[[2, 5]]))

    def test_two_manager_terms_share_sample_across_reads_steps_and_partial_reset(self):
        torch.manual_seed(9)
        env=make_env()
        a=NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame),env)
        b=NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame),env)
        first=a(env)
        self.assertTrue(torch.equal(first,b(env)))
        self.assertTrue(torch.equal(first,a(env)))
        env.common_step_counter+=1
        second=b(env)
        self.assertFalse(torch.equal(first,second))
        self.assertTrue(torch.equal(second,a(env)))
        # Both observation groups reset; this must invalidate only these rows.
        a.reset(torch.tensor([1,4]));b.reset(torch.tensor([1,4]))
        reset=a(env)
        self.assertTrue(torch.equal(reset,b(env)))
        self.assertTrue(torch.equal(reset[[0,2,3,5,6,7]],second[[0,2,3,5,6,7]]))
        self.assertFalse(torch.equal(reset[[1,4]],second[[1,4]]))

    def test_corruption_flags_disable_without_touching_clean_frame(self):
        env=make_env()
        term=NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame),env)
        env.cfg.observations.policy.enable_corruption=False
        with self.assertRaises(ValueError):term(env)
        env.cfg.observations.single_obs.enable_corruption=False
        self.assertTrue(torch.equal(term(env),policy_frame(env)))

    def test_noise_precedes_clip_and_scale(self):
        state=_SharedFrameNoise(gyro_bias_rad_s=0.0)
        raw=torch.full((2,53),100.)
        state.apply(raw,0)
        # Install a deterministic valid sensor sample to expose processing order.
        state.sample[:]=0.
        state.sample[:,0]=.2
        state.sample[:,21]=2.
        result=state.apply(raw,0)
        self.assertTrue(torch.equal(result[:,0],torch.full((2,),25.)))
        self.assertTrue(torch.equal(result[:,21],torch.full((2,),5.)))
        state.sample[:,0]=-.2
        result=state.apply(raw,0)
        torch.testing.assert_close(result[:,0],torch.full((2,),24.95))

    def test_imu_tilt_bias_persists_within_episode_and_resets_partially(self):
        torch.manual_seed(17)
        env=make_env(16)
        env.scene['robot'].data.projected_gravity_b.torch[:,2]=-1.
        term=NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame),env)
        first=term(env)
        roll_before=term.state.imu_roll_bias.clone()
        pitch_before=term.state.imu_pitch_bias.clone()
        self.assertTrue(bool((roll_before.abs()<=.040001).all()))
        self.assertTrue(bool((pitch_before.abs()<=.040001).all()))
        self.assertGreater(float(roll_before.abs().max()),.01)
        env.common_step_counter+=1
        _second=term(env)
        # Same episode -> IMU mounting bias stays fixed while white noise updates.
        self.assertTrue(torch.equal(term.state.imu_roll_bias,roll_before))
        self.assertTrue(torch.equal(term.state.imu_pitch_bias,pitch_before))
        # Partial reset refreshes bias only for reset envs.
        term.reset(torch.tensor([1,4]))
        env.common_step_counter+=1
        _third=term(env)
        keep=[i for i in range(16) if i not in (1,4)]
        self.assertTrue(torch.equal(term.state.imu_roll_bias[keep],roll_before[keep]))
        self.assertFalse(torch.equal(term.state.imu_roll_bias[[1,4]],roll_before[[1,4]]))
        # Clean gravity remains untouched.
        self.assertTrue(torch.equal(policy_frame(env)[:,3:6],torch.tensor([[0.,0.,-1.]]).repeat(16,1)))
        self.assertFalse(torch.equal(first[:,3:6],policy_frame(env)[:,3:6]))

    def test_shared_sensor_delay_keeps_policy_and_single_obs_identical_and_host_channels_undelayed(self):
        env = make_env(2)
        cfg = ObservationTermCfg(func=NoisyPolicyFrame, params={"max_delay_steps": 1})
        policy_term = NoisyPolicyFrame(cfg, env)
        single_term = NoisyPolicyFrame(cfg, env)
        # Zero IMU bias & inspect raw sensor vs host channels cleanly by testing _SharedFrameNoise directly too.
        policy_term.state.imu_tilt_bias_rad = 0.0

        # Step 0: both envs lag clamped to 0.
        env.scene["robot"].data.root_ang_vel_b.torch[:] = torch.tensor([[4.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
        env.command_manager.get_command = lambda _n: torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        env.action_manager.action[:] = torch.tensor([[0.5] * 16, [-0.5] * 16])
        f0_p = policy_term(env, max_delay_steps=1)
        f0_s = single_term(env, max_delay_steps=1)
        self.assertTrue(torch.equal(f0_p, f0_s))

        # Pin deterministic lags: env 0 -> lag 0, env 1 -> lag 1.
        policy_term.state.set_sensor_lags(torch.tensor([0, 1]))
        # Step 1: update sensors, cmd_vel, and last_action.
        env.common_step_counter += 1
        env.scene["robot"].data.root_ang_vel_b.torch[:] = torch.tensor([[12.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        env.command_manager.get_command = lambda _n: torch.tensor([[3.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        env.action_manager.action[:] = torch.tensor([[1.5] * 16, [-1.5] * 16])

        # Clear white noise sample after step-1 refresh to verify exact delayed vs undelayed channels.
        f1_p = policy_term(env, max_delay_steps=1)
        f1_s = single_term(env, max_delay_steps=1)
        # Policy and single_obs are bit-identical even with active lag!
        self.assertTrue(torch.equal(f1_p, f1_s))
        # Host cmd_vel [6:9] and last_action [37:53] are NEVER delayed even on env 1 (lag=1).
        torch.testing.assert_close(f1_p[:, 6:9], torch.tensor([[3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]))
        torch.testing.assert_close(f1_p[:, 37:], torch.tensor([[1.5] * 16, [-1.5] * 16]))
        # Sensor ang_vel * 0.25 (+- 0.05 noise): env 0 sees step 1 (12*0.25=3.0), env 1 sees step 0 (8*0.25=2.0).
        self.assertAlmostEqual(float(f1_p[0, 0]), 3.0, delta=0.051)
        self.assertAlmostEqual(float(f1_p[1, 0]), 2.0, delta=0.051)

        # Partial reset of env 1 must zero its delay clamp without shifting env 0.
        policy_term.reset(torch.tensor([1]))
        single_term.reset(torch.tensor([1]))
        env.scene["robot"].data.root_ang_vel_b.torch[1, 0] = 28.0
        f1_reset_p = policy_term(env, max_delay_steps=1)
        f1_reset_s = single_term(env, max_delay_steps=1)
        self.assertTrue(torch.equal(f1_reset_p, f1_reset_s))
        self.assertTrue(torch.equal(f1_reset_p[0], f1_p[0]))
        self.assertAlmostEqual(float(f1_reset_p[1, 0]), 7.0, delta=0.051)

    def test_mismatched_delay_steps_between_policy_and_single_obs_is_rejected(self):
        env = make_env(2)
        NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame, params={"max_delay_steps": 1}), env)
        with self.assertRaises(ValueError):
            NoisyPolicyFrame(ObservationTermCfg(func=NoisyPolicyFrame, params={"max_delay_steps": 0}), env)


if __name__=='__main__':
    unittest.main()
