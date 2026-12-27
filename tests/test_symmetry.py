"""16-action Thunder mirror semantics and the real upstream CTS batch interface."""
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch
from tensordict import TensorDict

from thunder_lab3.assets.contract import POSE,packaged_urdf,validate_urdf
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS
from thunder_lab3.tasks.thunder.mdp.symmetry import (ThunderSymmetry,ThunderSymmetryMapper,
    JOINT_PERM,FOOT_PERM,GAIN_PERM,reflected_ray_indices)
from tools.audits.geometry_audit import leg_fk,S


URDF=packaged_urdf()
ALT_X_POSE={
    'fr_hip_joint':-0.12,'fr_thigh_joint':-0.68,'fr_calf_joint':1.65,
    'fl_hip_joint':0.12,'fl_thigh_joint':0.68,'fl_calf_joint':-1.65,
    'rr_hip_joint':0.12,'rr_thigh_joint':0.68,'rr_calf_joint':-1.65,
    'rl_hip_joint':-0.12,'rl_thigh_joint':-0.68,'rl_calf_joint':1.65,
    'fr_foot_joint':0.0,'fl_foot_joint':0.0,'rr_foot_joint':0.0,'rl_foot_joint':0.0,
}


def make_env(ordering='xy',pose=POSE):
    x=torch.linspace(-.8,.8,17);y=torch.linspace(-.5,.5,11)
    if ordering=='xy':
        yy,xx=torch.meshgrid(y,x,indexing='ij')
    else:
        xx,yy=torch.meshgrid(x,y,indexing='ij')
    starts=torch.stack((xx.flatten(),yy.flatten(),torch.full((187,),20.)),dim=-1)
    directions=torch.tensor([0.,0.,-1.]).expand_as(starts).clone()
    robot=NS(joint_names=list(JOINTS),data=NS(default_joint_pos=NS(torch=torch.tensor([[pose[n] for n in JOINTS]]))))
    return NS(scene={'robot':robot,'height_scanner':NS(ray_starts=NS(torch=starts[None]),
        ray_directions=NS(torch=directions[None]))}),starts


def observations(count=5):
    frame=torch.randn(count,10,53)
    return TensorDict({'policy':frame.flatten(-2),'single_obs':frame[:,-1].clone(),
        'critic':torch.randn(count,309)},batch_size=[count])


class SymmetryTests(unittest.TestCase):
    def test_all_observation_columns_and_actions_are_involutions(self):
        for ordering in ('xy','yx'):
            env,starts=make_env(ordering);mapper=ThunderSymmetryMapper(env)
            original=observations();twice=mapper.reverse_obs(mapper.reverse_obs(original))
            for key in original.keys():self.assertTrue(torch.equal(original[key],twice[key]),key)
            mirrored=mapper.reverse_obs(original)
            self.assertTrue(torch.equal(mirrored['policy'].reshape(5,10,53)[:,-1],mirrored['single_obs']))
            action=torch.randn(5,16)
            self.assertTrue(torch.equal(action,mapper.reverse_joints(mapper.reverse_joints(action))))
            signal=starts[:,1].square()+starts[:,0]*3
            odd=starts[:,1]
            self.assertTrue(torch.equal(signal[mapper.height_perm],signal))
            torch.testing.assert_close(odd[mapper.height_perm],-odd,atol=1e-7,rtol=0.)

    def test_critic_semantics_include_force_norm_and_gain_group_order(self):
        env,_=make_env();mapper=ThunderSymmetryMapper(env)
        original=torch.arange(309,dtype=torch.float32)[None]
        result=mapper.reverse_critic(original)
        self.assertTrue(torch.equal(result[:,243:255],original[:,243:255][:,list(GAIN_PERM[:12])]))
        self.assertTrue(torch.equal(result[:,255:271],original[:,255:271][:,list(GAIN_PERM)]))
        self.assertTrue(torch.equal(result[:,271:273],original[:,271:273]))
        for start in (24,40,273,289):
            self.assertTrue(torch.equal(result[:,start:start+16],-original[:,start:start+16][:,list(JOINT_PERM)]))
        self.assertTrue(torch.equal(result[:,305:309],original[:,305:309][:,list(FOOT_PERM)]))

    def test_target_clipping_pd_torque_and_joint_power_commute_with_mirror(self):
        for pose in (POSE,ALT_X_POSE):
            env,_=make_env(pose=pose);mapper=ThunderSymmetryMapper(env)
            asset=validate_urdf(URDF,pose=pose)
            limits=asset['joint_position_limits']
            wlim=asset['wheel_velocity_limit']
            bounds=torch.tensor([limits[name] for name in JOINTS[:12]])
            default=torch.tensor([pose[name] for name in JOINTS[:12]])
            scale=torch.tensor([.125,.25,.25]*4+[5.]*4)
            action=torch.randn(20,16)*20
            def targets(a):
                return torch.cat(((a[:,:12]*scale[:12]+default).clamp(bounds[:,0],bounds[:,1]),
                                  (a[:,12:]*scale[12:]).clamp(-wlim,wlim)),dim=-1)
            torch.testing.assert_close(targets(mapper.reverse_joints(action)),mapper.reverse_joints(targets(action)))
            q,dq=torch.randn(20,16),torch.randn(20,16)
            kp,kd=torch.rand(20,16)*100,torch.rand(20,16)*10
            target=targets(action)
            torque=kp*(target-q)-kd*dq
            mirrored_torque=mapper.permute_joints(kp)*(mapper.reverse_joints(target)-mapper.reverse_joints(q))-mapper.permute_joints(kd)*mapper.reverse_joints(dq)
            torch.testing.assert_close(mirrored_torque,mapper.reverse_joints(torque))
            torch.testing.assert_close(
                (torque*dq).sum(1),
                (mirrored_torque*mapper.reverse_joints(dq)).sum(1),
                rtol=1e-5, atol=1e-4,
            )

    def test_actual_urdf_axes_require_negative_wheel_speed_and_torque(self):
        root=ET.parse(URDF).getroot()
        rng=np.random.default_rng(42)
        for right,left in (('fr','fl'),('rr','rl')):
            for _ in range(16):
                q=rng.uniform([-.2,-1.2,-1.,-2.],[.2,1.2,1.,2.])
                _,axis=leg_fk(root,right,q)
                _,mirrored_axis=leg_fk(root,left,-q)
                speed=2.3
                # Angular velocity is axial; reflection is det(S)*S, not S.
                np.testing.assert_allclose(-speed*mirrored_axis,-S@(speed*axis),atol=1e-6)
                velocity=np.cross(speed*axis,[0.,0.,-.093])
                mirrored_velocity=np.cross(-speed*mirrored_axis,[0.,0.,-.093])
                np.testing.assert_allclose(mirrored_velocity,S@velocity,atol=1e-6)
        # Every canonical joint axis, not only the wheels, needs a sign flip.
        for right,left in zip((0,1,2,6,7,8,12,14),(3,4,5,9,10,11,13,15)):
            a=np.fromstring(root.find(f"joint[@name='{JOINTS[right]}']/axis").get('xyz'),sep=' ')
            b=np.fromstring(root.find(f"joint[@name='{JOINTS[left]}']/axis").get('xyz'),sep=' ')
            np.testing.assert_allclose(-b,-S@a,atol=1e-12)

    def test_actual_upstream_segmented_cts_interface_preserves_teacher_student_order(self):
        env,_=make_env();symmetry=ThunderSymmetry(env)
        obs=observations(3);actions=torch.randn(3,16);mu=torch.randn(3,16);sigma=torch.rand(3,16)+.1
        ids=torch.arange(3,dtype=torch.float32)[:,None]
        out=symmetry.augment_moe_cts_batch(obs,actions,ids,ids,ids,ids,mu,sigma,teacher_samples=2)
        self.assertEqual(out[0].batch_size,torch.Size([6]))
        self.assertEqual(out[2][:,0].tolist(),[0.,1.,0.,1.,2.,2.])
        torch.testing.assert_close(out[1][2:4],symmetry.mapper.reverse_joints(actions[:2]))
        torch.testing.assert_close(out[6][2:4],symmetry.mapper.reverse_joints(mu[:2]))
        torch.testing.assert_close(out[7][2:4],symmetry.mapper.permute_joints(sigma[:2]))
        self.assertTrue(bool((out[7]>0).all()))
        self.assertEqual(symmetry.get_original_mask(2,1,'cpu').tolist(),[True,True,False,False,True,False])

    def test_planar_mask_selects_flat_slopes_crossfall_and_excludes_stairs(self):
        env,starts=make_env();mapper=ThunderSymmetryMapper(env)
        x,y=starts[:,0],starts[:,1]
        critic=torch.zeros(8,309)
        critic[:,9]=1.50                                                       # high-speed flat/slope command (>1.15 m/s)
        critic[0,56:243]=-0.03                                                 # flat high-speed -> 1.0
        critic[1,56:243]=(-0.03 + x*np.tan(np.radians(20.0))).clamp(-1.,1.)    # 20 deg slope -> 1.0
        critic[2,56:243]=(-0.03 + y*np.tan(np.radians(13.0))).clamp(-1.,1.)    # +13 deg crossfall -> 1.0
        critic[3,56:243]=(-0.03 - y*np.tan(np.radians(13.0))).clamp(-1.,1.)    # -13 deg crossfall -> 1.0
        critic[4,56:243]=torch.where(x>=0.0,torch.full_like(x,-0.13),torch.full_like(x,-0.03))  # 10 cm stair step -> 0.0
        critic[5,56:243]=torch.where(x>=0.1,torch.full_like(x,0.14),torch.full_like(x,-0.03))   # 17 cm stair drop -> 0.0
        critic[6,56:243]=torch.where((x.abs()<0.3)&(y.abs()<0.2),torch.full_like(x,-0.15),torch.full_like(x,-0.03)) # 12 cm box -> 0.0
        critic[7,56:243]=-0.03; critic[7,9]=0.80                               # flat stair approach platform (cmd_vx=0.80 <= 1.15) -> 0.0!
        mask=mapper.planar_mask(critic)
        self.assertEqual(mask.tolist(),[1.,1.,1.,1.,0.,0.,0.,0.])
        # Sagittal reflection preserves planar + speed classification identically.
        self.assertEqual(mapper.planar_mask(mapper.reverse_critic(critic)).tolist(),[1.,1.,1.,1.,0.,0.,0.,0.])
        # Pure-geometry mode (min_speed_mps=0.0) still classifies row 7 as planar.
        self.assertEqual(mapper.planar_mask(critic, min_speed_mps=0.0).tolist(),[1.,1.,1.,1.,0.,0.,0.,1.])

    def test_v0014t_planar_mask_covers_high_yaw_without_stair_leakage(self):
        env,starts=make_env();mapper=ThunderSymmetryMapper(env)
        x=starts[:,0]
        critic=torch.zeros(6,309)
        critic[:,56:243]=-0.03
        # 0: flat pure yaw +2.0 (>= 1.45) -> 1.0
        critic[0,11]=+2.0
        # 1: flat pure yaw -2.0 (>= 1.45) -> 1.0
        critic[1,11]=-2.0
        # 2: flat moving stair-approach turn (vx=0.50, wz=+1.40 < 1.45) -> 0.0 (zero stair-turn leakage!)
        critic[2,9]=0.50
        critic[2,11]=+1.40
        # 3: flat low-speed straight vx=0.80, wz=0.0 -> 0.0
        critic[3,9]=0.80
        # 4: non-planar stair step even with |wz|=2.0 -> 0.0
        critic[4,56:243]=torch.where(x>=0.0,torch.full_like(x,-0.17),torch.full_like(x,-0.03))
        critic[4,11]=+2.0
        # 5: flat standstill (0,0,0) -> 0.0
        mask=mapper.planar_mask(critic)
        self.assertEqual(mask.tolist(),[1.,1.,0.,0.,0.,0.])
        # Sagittal reflection flips cmd_wz sign, leaving |cmd_wz| & mask bit-identical.
        self.assertEqual(mapper.planar_mask(mapper.reverse_critic(critic)).tolist(),[1.,1.,0.,0.,0.,0.])

    def test_rejects_incompatible_scan_pose_and_observation_width(self):
        env,starts=make_env();mapper=ThunderSymmetryMapper(env)
        invalid=starts.clone();invalid[0,1]=.333
        with self.assertRaises(ValueError):reflected_ray_indices(invalid)
        env.scene['robot'].data.default_joint_pos.torch[0,0]+=.01
        with self.assertRaises(ValueError):ThunderSymmetryMapper(env)
        with self.assertRaises(ValueError):mapper.reverse_joints(torch.zeros(1,12))
        with self.assertRaises(ValueError):mapper.reverse_critic(torch.zeros(1,274))


if __name__=='__main__':
    unittest.main()
