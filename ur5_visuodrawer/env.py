"""Gymnasium MuJoCo environment for UR5e long-horizon visuomotor drawer manipulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from .scene_builder import GENERATED_SCENE_PATH, build_scene_xml


# Desired TCP rotation matrix: local +Z points world -Z (downward), local +X points world +X (fingers open along X)
DESIRED_TCP_ROT = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

# Comfortable UR5e home joint angles putting TCP above +X front workspace pointing downward
HOME_QPOS = np.array([0.0, -1.35, 1.85, -2.07, -1.5708, 0.0], dtype=np.float64)


@dataclass
class EnvConfig:
    image_size: int = 128
    max_steps: int = 260
    control_substeps: int = 25  # 25 * 2 ms = 50 ms -> 20 Hz control
    max_delta_xyz: float = 0.025
    render_cameras: bool = True
    domain_randomization: bool = False
    dr_visual: bool = True
    dr_physics: bool = True
    # Extra OOD camera calibration jitter (meters) on front_cam for Sim2Real robustness testing
    cam_jitter_m: float = 0.0
    # Workspace safety bounds for TCP
    ws_low: tuple[float, float, float] = (0.22, -0.32, 0.018)
    ws_high: tuple[float, float, float] = (0.70, 0.32, 0.34)


class UR5DrawerEnv(gym.Env):
    """UR5e + parallel gripper + dual RGB cameras + sliding drawer + free cube.

    Task: Open the drawer -> grasp the cube -> place cube inside drawer -> close the drawer.
    No weld/attachment cheats: all interactions are pure MuJoCo contact & friction physics.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config: EnvConfig | None = None, scene_path: Path | None = None) -> None:
        super().__init__()
        self.cfg = config or EnvConfig()
        xml_path = scene_path or GENERATED_SCENE_PATH
        if not xml_path.exists():
            build_scene_xml(xml_path)

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        # Cache IDs
        self.arm_joint_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ]
        self.arm_jnt_ids = np.array([self.model.joint(n).id for n in self.arm_joint_names], dtype=np.int32)
        self.arm_qpos_adr = np.array([self.model.jnt_qposadr[i] for i in self.arm_jnt_ids], dtype=np.int32)
        self.arm_dof_adr = np.array([self.model.jnt_dofadr[i] for i in self.arm_jnt_ids], dtype=np.int32)
        self.arm_ctrl_ids = np.arange(6, dtype=np.int32)

        self.left_finger_jnt = self.model.joint("left_finger_joint").id
        self.right_finger_jnt = self.model.joint("right_finger_joint").id
        self.left_finger_qadr = int(self.model.jnt_qposadr[self.left_finger_jnt])
        self.right_finger_qadr = int(self.model.jnt_qposadr[self.right_finger_jnt])
        self.gripper_ctrl_id = int(self.model.actuator("gripper_act").id)

        self.drawer_jnt = self.model.joint("drawer_slide").id
        self.drawer_qadr = int(self.model.jnt_qposadr[self.drawer_jnt])
        self.drawer_dof = int(self.model.jnt_dofadr[self.drawer_jnt])

        self.cube_jnt = self.model.joint("cube_freejoint").id
        self.cube_qadr = int(self.model.jnt_qposadr[self.cube_jnt])
        self.cube_dadr = int(self.model.jnt_dofadr[self.cube_jnt])

        self.tcp_site_id = int(self.model.site("tcp_site").id)
        self.handle_site_id = int(self.model.site("handle_site").id)
        self.drawer_center_site_id = int(self.model.site("drawer_center_site").id)

        self.left_pad_geom_id = int(self.model.geom("left_finger_pad").id)
        self.right_pad_geom_id = int(self.model.geom("right_finger_pad").id)
        self.left_arm_geom_id = int(self.model.geom("left_finger_arm").id)
        self.right_arm_geom_id = int(self.model.geom("right_finger_arm").id)
        self.cube_geom_id = int(self.model.geom("cube_geom").id)
        self.handle_geom_id = int(self.model.geom("drawer_handle").id)
        self.drawer_floor_geom_id = int(self.model.geom("drawer_floor").id)
        self.cabinet_body_id = int(self.model.body("cabinet").id)
        self.cube_body_id = int(self.model.body("target_cube").id)

        # Save nominal parameters for clean domain randomization resets
        self._nom_cube_mass = float(self.model.body_mass[self.cube_body_id])
        self._nom_cube_inertia = self.model.body_inertia[self.cube_body_id].copy()
        self._nom_pad_friction_l = self.model.geom_friction[self.left_pad_geom_id].copy()
        self._nom_pad_friction_r = self.model.geom_friction[self.right_pad_geom_id].copy()
        self._nom_drawer_damping = float(self.model.dof_damping[self.drawer_dof])
        self._nom_drawer_floss = float(self.model.dof_frictionloss[self.drawer_dof])
        self._nom_cabinet_pos = self.model.body_pos[self.cabinet_body_id].copy()
        self._nom_light_pos = self.model.light_pos[0].copy()
        self._nom_light_diffuse = self.model.light_diffuse[0].copy()
        self._nom_front_cam_pos = self.model.cam_pos[self.model.camera("front_cam").id].copy()
        self._mat_ids = {
            name: int(self.model.material(name).id)
            for name in ("table_mat", "cabinet_mat", "drawer_mat", "drawer_front_mat", "handle_mat", "cube_mat")
        }
        self._nom_mat_rgba = {k: self.model.mat_rgba[v].copy() for k, v in self._mat_ids.items()}

        # Offscreen renderers (created lazily when needed)
        self._renderer: mujoco.Renderer | None = None
        self._video_renderer: mujoco.Renderer | None = None

        # Spaces
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        img_shape = (self.cfg.image_size, self.cfg.image_size, 3)
        self.observation_space = gym.spaces.Dict(
            {
                "front_rgb": gym.spaces.Box(low=0, high=255, shape=img_shape, dtype=np.uint8),
                "wrist_rgb": gym.spaces.Box(low=0, high=255, shape=img_shape, dtype=np.uint8),
                "proprio": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32),
            }
        )

        self.step_count = 0
        self._tcp_target = np.array([0.38, 0.0, 0.24], dtype=np.float64)
        self._gripper_target = 0.036
        self._stage_flags: dict[str, bool] = {}
        self._rng = np.random.default_rng(0)

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.cfg.image_size, width=self.cfg.image_size)
        return self._renderer

    def _ensure_video_renderer(self, width: int = 320, height: int = 240) -> mujoco.Renderer:
        if self._video_renderer is None:
            self._video_renderer = mujoco.Renderer(self.model, height=height, width=width)
        return self._video_renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._video_renderer is not None:
            self._video_renderer.close()
            self._video_renderer = None

    def _apply_domain_randomization(self) -> None:
        # Reset to nominal first
        self.model.body_mass[self.cube_body_id] = self._nom_cube_mass
        self.model.body_inertia[self.cube_body_id] = self._nom_cube_inertia
        self.model.geom_friction[self.left_pad_geom_id] = self._nom_pad_friction_l
        self.model.geom_friction[self.right_pad_geom_id] = self._nom_pad_friction_r
        self.model.dof_damping[self.drawer_dof] = self._nom_drawer_damping
        self.model.dof_frictionloss[self.drawer_dof] = self._nom_drawer_floss
        self.model.body_pos[self.cabinet_body_id] = self._nom_cabinet_pos
        self.model.light_pos[0] = self._nom_light_pos
        self.model.light_diffuse[0] = self._nom_light_diffuse
        self.model.cam_pos[self.model.camera("front_cam").id] = self._nom_front_cam_pos
        for k, mid in self._mat_ids.items():
            self.model.mat_rgba[mid] = self._nom_mat_rgba[k]

        if not self.cfg.domain_randomization:
            if self.cfg.cam_jitter_m > 0.0:
                cam_id = self.model.camera("front_cam").id
                self.model.cam_pos[cam_id] = self._nom_front_cam_pos + self._rng.uniform(
                    -self.cfg.cam_jitter_m, self.cfg.cam_jitter_m, size=3
                )
            return

        if self.cfg.dr_physics:
            mass_scale = float(self._rng.uniform(0.75, 1.45))
            self.model.body_mass[self.cube_body_id] = self._nom_cube_mass * mass_scale
            self.model.body_inertia[self.cube_body_id] = self._nom_cube_inertia * mass_scale

            fric_scale = float(self._rng.uniform(0.75, 1.15))
            self.model.geom_friction[self.left_pad_geom_id, 0] = self._nom_pad_friction_l[0] * fric_scale
            self.model.geom_friction[self.right_pad_geom_id, 0] = self._nom_pad_friction_r[0] * fric_scale

            self.model.dof_damping[self.drawer_dof] = float(self._rng.uniform(3.0, 6.5))
            self.model.dof_frictionloss[self.drawer_dof] = float(self._rng.uniform(0.3, 1.0))

        if self.cfg.dr_visual:
            self.model.light_pos[0] = self._nom_light_pos + self._rng.uniform(-0.22, 0.22, size=3)
            self.model.light_diffuse[0] = np.clip(
                self._nom_light_diffuse * self._rng.uniform(0.78, 1.18, size=3), 0.35, 1.0
            )
            cam_id = self.model.camera("front_cam").id
            self.model.cam_pos[cam_id] = self._nom_front_cam_pos + self._rng.uniform(-0.015, 0.015, size=3)
            for k, mid in self._mat_ids.items():
                jitter = self._rng.uniform(-0.08, 0.08, size=3)
                rgba = self._nom_mat_rgba[k].copy()
                rgba[:3] = np.clip(rgba[:3] + jitter, 0.05, 0.96)
                self.model.mat_rgba[mid] = rgba

    def _solve_ik_step(self, target_pos: np.ndarray, target_rot: np.ndarray, n_iters: int = 8) -> np.ndarray:
        """Damped least-squares 6-DoF IK from current arm qpos to target TCP pose."""
        q_saved = self.data.qpos.copy()
        q_arm = self.data.qpos[self.arm_qpos_adr].copy()
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        damping = 0.04

        for _ in range(n_iters):
            self.data.qpos[self.arm_qpos_adr] = q_arm
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

            cur_pos = self.data.site_xpos[self.tcp_site_id].copy()
            cur_rot = self.data.site_xmat[self.tcp_site_id].reshape(3, 3)

            pos_err = target_pos - cur_pos
            rot_err_mat = target_rot @ cur_rot.T
            rot_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(rot_quat, rot_err_mat.ravel())
            if rot_quat[0] < 0.0:
                rot_quat = -rot_quat
            rot_err = np.zeros(3, dtype=np.float64)
            mujoco.mju_quat2Vel(rot_err, rot_quat, 1.0)

            err = np.concatenate([pos_err, 0.65 * rot_err])
            if np.linalg.norm(pos_err) < 5e-4 and np.linalg.norm(rot_err) < 5e-3:
                break

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tcp_site_id)
            J = np.vstack([jacp[:, self.arm_dof_adr], jacr[:, self.arm_dof_adr]])
            JJt = J @ J.T + (damping**2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            dq = np.clip(dq, -0.25, 0.25)
            j_low = self.model.jnt_range[self.arm_jnt_ids, 0] + 0.05
            j_high = self.model.jnt_range[self.arm_jnt_ids, 1] - 0.05
            q_arm = np.clip(q_arm + dq, j_low, j_high)

        self.data.qpos[:] = q_saved
        mujoco.mj_forward(self.model, self.data)
        return q_arm

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self._apply_domain_randomization()

        # Subtle cabinet Y offset randomization (±1.5 cm) to prevent pure pixel memorization
        cab_y_jitter = float(self._rng.uniform(-0.015, 0.015))
        self.model.body_pos[self.cabinet_body_id, 1] = self._nom_cabinet_pos[1] + cab_y_jitter

        # Place cube randomly in left-front workspace on the table
        cube_x = float(self._rng.uniform(0.37, 0.49))
        cube_y = float(self._rng.uniform(0.08, 0.22))
        cube_yaw = float(self._rng.uniform(-0.35, 0.35))
        self.data.qpos[self.cube_qadr : self.cube_qadr + 3] = [cube_x, cube_y, 0.022]
        self.data.qpos[self.cube_qadr + 3 : self.cube_qadr + 7] = [np.cos(cube_yaw / 2), 0.0, 0.0, np.sin(cube_yaw / 2)]

        # Initialize drawer closed and arm at home pointing down
        self.data.qpos[self.drawer_qadr] = 0.0
        self.data.qpos[self.arm_qpos_adr] = HOME_QPOS.copy()
        self.data.qpos[self.left_finger_qadr] = 0.036
        self.data.qpos[self.right_finger_qadr] = 0.036
        mujoco.mj_forward(self.model, self.data)

        # Snap arm cleanly to neutral start TCP pose
        start_tcp = np.array([0.38, 0.0, 0.23], dtype=np.float64)
        q_init = self._solve_ik_step(start_tcp, DESIRED_TCP_ROT, n_iters=25)
        self.data.qpos[self.arm_qpos_adr] = q_init
        self.data.ctrl[self.arm_ctrl_ids] = q_init
        self.data.ctrl[self.gripper_ctrl_id] = 0.036
        mujoco.mj_forward(self.model, self.data)

        # Settle physics briefly
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)

        self._tcp_target = self.data.site_xpos[self.tcp_site_id].copy()
        self._gripper_target = 0.036
        self.step_count = 0
        self._stage_flags = {
            "opened": False,
            "grasped": False,
            "placed_in_drawer": False,
            "closed": False,
            "success": False,
        }

        obs = self._get_obs()
        info = self.get_privileged_state()
        info.update(self._stage_flags)
        return obs, info

    def _finger_contacts(self) -> tuple[bool, bool, bool, bool]:
        """Return (left_hits_cube, right_hits_cube, left_hits_handle, right_hits_handle)."""
        l_cube = r_cube = l_handle = r_handle = False
        left_geoms = {self.left_pad_geom_id, self.left_arm_geom_id}
        right_geoms = {self.right_pad_geom_id, self.right_arm_geom_id}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            pair = {g1, g2}
            if self.cube_geom_id in pair:
                if g1 in left_geoms or g2 in left_geoms:
                    l_cube = True
                if g1 in right_geoms or g2 in right_geoms:
                    r_cube = True
            if self.handle_geom_id in pair:
                if g1 in left_geoms or g2 in left_geoms:
                    l_handle = True
                if g1 in right_geoms or g2 in right_geoms:
                    r_handle = True
        return l_cube, r_cube, l_handle, r_handle

    def _is_cube_inside_drawer(self) -> bool:
        cube_pos = self.data.qpos[self.cube_qadr : self.cube_qadr + 3]
        drawer_center = self.data.site_xpos[self.drawer_center_site_id]
        dx = abs(cube_pos[0] - drawer_center[0])
        dy = abs(cube_pos[1] - drawer_center[1])
        dz = cube_pos[2] - drawer_center[2]
        return bool(dx < 0.078 and dy < 0.072 and -0.035 < dz < 0.055)

    def get_privileged_state(self) -> dict[str, Any]:
        """Ground-truth simulator state (used ONLY by scripted expert & evaluation metrics, NOT policy input)."""
        l_cube, r_cube, l_handle, r_handle = self._finger_contacts()
        return {
            "tcp_pos": self.data.site_xpos[self.tcp_site_id].copy(),
            "handle_pos": self.data.site_xpos[self.handle_site_id].copy(),
            "drawer_center_pos": self.data.site_xpos[self.drawer_center_site_id].copy(),
            "drawer_qpos": float(self.data.qpos[self.drawer_qadr]),
            "cube_pos": self.data.qpos[self.cube_qadr : self.cube_qadr + 3].copy(),
            "gripper_width": float(self.data.qpos[self.left_finger_qadr]),
            "cube_grasped": bool(l_cube and r_cube),
            "handle_grasped": bool(l_handle and r_handle),
            "cube_in_drawer": self._is_cube_inside_drawer(),
            "step": self.step_count,
        }

    def _get_proprio(self) -> np.ndarray:
        """14-D robot-only proprioception (zero privileged object/drawer coordinates)."""
        q_arm = self.data.qpos[self.arm_qpos_adr]
        tcp_pos = self.data.site_xpos[self.tcp_site_id]
        # Finite-diff / Jacobian TCP linear velocity
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, None, self.tcp_site_id)
        tcp_vel = jacp @ self.data.qvel
        grip = float(self.data.qpos[self.left_finger_qadr]) / 0.040
        l_c, r_c, l_h, r_h = self._finger_contacts()
        contact_flag = 1.0 if ((l_c and r_c) or (l_h and r_h)) else 0.0
        return np.concatenate([q_arm, tcp_pos, tcp_vel, [grip, contact_flag]]).astype(np.float32)

    def _get_obs(self) -> dict[str, np.ndarray]:
        proprio = self._get_proprio()
        if self.cfg.render_cameras:
            r = self._ensure_renderer()
            r.update_scene(self.data, camera="front_cam")
            front_rgb = r.render().copy()
            r.update_scene(self.data, camera="wrist_cam")
            wrist_rgb = r.render().copy()
        else:
            z = np.zeros((self.cfg.image_size, self.cfg.image_size, 3), dtype=np.uint8)
            front_rgb, wrist_rgb = z, z
        return {"front_rgb": front_rgb, "wrist_rgb": wrist_rgb, "proprio": proprio}

    def render_video_frame(self) -> np.ndarray:
        """Render a crisp HD side-by-side (front_cam | wrist_cam) 1028x384 RGB frame for MP4/UI visualization."""
        r = self._ensure_video_renderer(512, 384)
        r.update_scene(self.data, camera="front_cam")
        f1 = r.render().copy()
        r.update_scene(self.data, camera="wrist_cam")
        f2 = r.render().copy()
        sep = np.full((384, 4, 3), 38, dtype=np.uint8)
        return np.concatenate([f1, sep, f2], axis=1)

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        delta_xyz = act[:3] * self.cfg.max_delta_xyz
        self._tcp_target = np.clip(
            self._tcp_target + delta_xyz,
            np.asarray(self.cfg.ws_low, dtype=np.float64),
            np.asarray(self.cfg.ws_high, dtype=np.float64),
        )
        self._gripper_target = float(0.5 * (act[3] + 1.0) * 0.040)

        q_target = self._solve_ik_step(self._tcp_target, DESIRED_TCP_ROT, n_iters=6)
        self.data.ctrl[self.arm_ctrl_ids] = q_target
        self.data.ctrl[self.gripper_ctrl_id] = self._gripper_target

        for _ in range(self.cfg.control_substeps):
            mujoco.mj_step(self.model, self.data)

        # Keep TCP target gently synced if physical contact blocks motion (prevents windup)
        actual_tcp = self.data.site_xpos[self.tcp_site_id]
        diff = self._tcp_target - actual_tcp
        norm = float(np.linalg.norm(diff))
        if norm > 0.05:
            self._tcp_target = actual_tcp + diff * (0.05 / norm)

        self.step_count += 1
        st = self.get_privileged_state()

        # Update milestone flags strictly from real physics
        if st["drawer_qpos"] >= 0.12:
            self._stage_flags["opened"] = True
        if st["cube_grasped"] and st["cube_pos"][2] >= 0.08:
            self._stage_flags["grasped"] = True
        if self._stage_flags["opened"] and st["cube_in_drawer"] and not st["cube_grasped"]:
            self._stage_flags["placed_in_drawer"] = True
        if self._stage_flags["placed_in_drawer"] and st["cube_in_drawer"] and st["drawer_qpos"] <= 0.025:
            self._stage_flags["closed"] = True
            self._stage_flags["success"] = True

        reward = float(
            0.25 * self._stage_flags["opened"]
            + 0.25 * self._stage_flags["grasped"]
            + 0.25 * self._stage_flags["placed_in_drawer"]
            + 1.0 * self._stage_flags["success"]
        )
        terminated = bool(self._stage_flags["success"])
        truncated = bool(self.step_count >= self.cfg.max_steps)

        obs = self._get_obs()
        info = st
        info.update(self._stage_flags)
        return obs, reward, terminated, truncated, info
