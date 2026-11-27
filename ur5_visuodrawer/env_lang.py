"""Stage-2 multi-object language-conditioned UR5e drawer environment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from .env import DESIRED_TCP_ROT, HOME_QPOS
from .scene_builder_lang import GENERATED_LANG_SCENE_PATH, build_lang_scene_xml


OBJECT_NAMES = ("red_cube", "blue_cube", "green_cyl")

# Diverse natural language instructions per object (first 4 for training, last 2 held-out paraphrases for OOD language eval)
INSTRUCTION_TEMPLATES: dict[str, tuple[str, ...]] = {
    "red_cube": (
        "open the drawer and put the red cube inside",
        "place the red block into the drawer and close it",
        "store the red cube in the drawer",
        "put red cube into drawer",
        "grab the red block and tuck it inside the drawer",
        "move the red cube into the sliding drawer",
    ),
    "blue_cube": (
        "open the drawer and put the blue cube inside",
        "place the blue block into the drawer and close it",
        "store the blue cube in the drawer",
        "put blue cube into drawer",
        "grab the blue block and tuck it inside the drawer",
        "move the blue cube into the sliding drawer",
    ),
    "green_cyl": (
        "open the drawer and put the green cylinder inside",
        "place the green cylinder into the drawer and close it",
        "store the green cylinder in the drawer",
        "put green cylinder into drawer",
        "grab the green cylinder and tuck it inside the drawer",
        "move the green cylinder into the sliding drawer",
    ),
}

# Fixed compact vocabulary covering all words across training + held-out paraphrases
VOCAB_LIST = [
    "<pad>", "<unk>",
    "open", "the", "drawer", "and", "put", "inside", "place", "into", "close", "it",
    "store", "in", "grab", "tuck", "move", "sliding",
    "red", "blue", "green", "cube", "block", "cylinder",
]
WORD_TO_ID = {w: i for i, w in enumerate(VOCAB_LIST)}
MAX_TEXT_LEN = 12


def tokenize_instruction(text: str, max_len: int = MAX_TEXT_LEN) -> np.ndarray:
    words = text.lower().strip().split()
    ids = [WORD_TO_ID.get(w, 1) for w in words[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return np.asarray(ids, dtype=np.int64)


@dataclass
class LangEnvConfig:
    image_size: int = 128
    max_steps: int = 260
    control_substeps: int = 25
    max_delta_xyz: float = 0.025
    render_cameras: bool = True
    domain_randomization: bool = False
    dr_visual: bool = True
    dr_physics: bool = True
    cam_jitter_m: float = 0.0
    heldout_paraphrase: bool = False
    ws_low: tuple[float, float, float] = (0.22, -0.32, 0.018)
    ws_high: tuple[float, float, float] = (0.70, 0.32, 0.34)


class UR5LangDrawerEnv(gym.Env):
    """UR5e + dual RGB cameras + drawer + 3 randomly permuted objects + natural language instruction."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config: LangEnvConfig | None = None, scene_path: Path | None = None) -> None:
        super().__init__()
        self.cfg = config or LangEnvConfig()
        xml_path = scene_path or GENERATED_LANG_SCENE_PATH
        if not xml_path.exists():
            build_lang_scene_xml(xml_path)

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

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

        self.left_finger_qadr = int(self.model.jnt_qposadr[self.model.joint("left_finger_joint").id])
        self.right_finger_qadr = int(self.model.jnt_qposadr[self.model.joint("right_finger_joint").id])
        self.gripper_ctrl_id = int(self.model.actuator("gripper_act").id)

        self.drawer_jnt = self.model.joint("drawer_slide").id
        self.drawer_qadr = int(self.model.jnt_qposadr[self.drawer_jnt])
        self.drawer_dof = int(self.model.jnt_dofadr[self.drawer_jnt])

        self.obj_qadr = {name: int(self.model.jnt_qposadr[self.model.joint(f"{name}_jnt").id]) for name in OBJECT_NAMES}
        self.obj_geom_id = {name: int(self.model.geom(f"{name}_geom").id) for name in OBJECT_NAMES}
        self.obj_body_id = {name: int(self.model.body(name).id) for name in OBJECT_NAMES}

        self.tcp_site_id = int(self.model.site("tcp_site").id)
        self.handle_site_id = int(self.model.site("handle_site").id)
        self.drawer_center_site_id = int(self.model.site("drawer_center_site").id)

        self.left_pad_geom_id = int(self.model.geom("left_finger_pad").id)
        self.right_pad_geom_id = int(self.model.geom("right_finger_pad").id)
        self.left_arm_geom_id = int(self.model.geom("left_finger_arm").id)
        self.right_arm_geom_id = int(self.model.geom("right_finger_arm").id)
        self.handle_geom_id = int(self.model.geom("drawer_handle").id)
        self.cabinet_body_id = int(self.model.body("cabinet").id)

        # Save nominal parameters for clean DR resets
        self._nom_obj_mass = {n: float(self.model.body_mass[bid]) for n, bid in self.obj_body_id.items()}
        self._nom_obj_inertia = {n: self.model.body_inertia[bid].copy() for n, bid in self.obj_body_id.items()}
        self._nom_pad_fric_l = self.model.geom_friction[self.left_pad_geom_id].copy()
        self._nom_pad_fric_r = self.model.geom_friction[self.right_pad_geom_id].copy()
        self._nom_drawer_damp = float(self.model.dof_damping[self.drawer_dof])
        self._nom_drawer_floss = float(self.model.dof_frictionloss[self.drawer_dof])
        self._nom_cabinet_pos = self.model.body_pos[self.cabinet_body_id].copy()
        self._nom_light_pos = self.model.light_pos[0].copy()
        self._nom_light_diffuse = self.model.light_diffuse[0].copy()
        self._nom_front_cam_pos = self.model.cam_pos[self.model.camera("front_cam").id].copy()
        self._mat_ids = {
            n: int(self.model.material(n).id)
            for n in ("table_mat", "cabinet_mat", "drawer_mat", "drawer_front_mat", "handle_mat")
        }
        self._nom_mat_rgba = {k: self.model.mat_rgba[v].copy() for k, v in self._mat_ids.items()}

        self._renderer: mujoco.Renderer | None = None
        self._video_renderer: mujoco.Renderer | None = None

        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        img_shape = (self.cfg.image_size, self.cfg.image_size, 3)
        self.observation_space = gym.spaces.Dict(
            {
                "front_rgb": gym.spaces.Box(low=0, high=255, shape=img_shape, dtype=np.uint8),
                "wrist_rgb": gym.spaces.Box(low=0, high=255, shape=img_shape, dtype=np.uint8),
                "proprio": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32),
                "text_tokens": gym.spaces.Box(low=0, high=len(VOCAB_LIST), shape=(MAX_TEXT_LEN,), dtype=np.int64),
            }
        )

        self.target_name: str = "red_cube"
        self.instruction: str = INSTRUCTION_TEMPLATES["red_cube"][0]
        self.text_tokens: np.ndarray = tokenize_instruction(self.instruction)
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
        for n, bid in self.obj_body_id.items():
            self.model.body_mass[bid] = self._nom_obj_mass[n]
            self.model.body_inertia[bid] = self._nom_obj_inertia[n]
        self.model.geom_friction[self.left_pad_geom_id] = self._nom_pad_fric_l
        self.model.geom_friction[self.right_pad_geom_id] = self._nom_pad_fric_r
        self.model.dof_damping[self.drawer_dof] = self._nom_drawer_damp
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
            for n, bid in self.obj_body_id.items():
                ms = float(self._rng.uniform(0.80, 1.35))
                self.model.body_mass[bid] = self._nom_obj_mass[n] * ms
                self.model.body_inertia[bid] = self._nom_obj_inertia[n] * ms
            fs = float(self._rng.uniform(0.78, 1.15))
            self.model.geom_friction[self.left_pad_geom_id, 0] = self._nom_pad_fric_l[0] * fs
            self.model.geom_friction[self.right_pad_geom_id, 0] = self._nom_pad_fric_r[0] * fs
            self.model.dof_damping[self.drawer_dof] = float(self._rng.uniform(3.2, 6.2))
            self.model.dof_frictionloss[self.drawer_dof] = float(self._rng.uniform(0.35, 0.95))

        if self.cfg.dr_visual:
            self.model.light_pos[0] = self._nom_light_pos + self._rng.uniform(-0.20, 0.20, size=3)
            self.model.light_diffuse[0] = np.clip(
                self._nom_light_diffuse * self._rng.uniform(0.80, 1.15, size=3), 0.40, 1.0
            )
            cam_id = self.model.camera("front_cam").id
            self.model.cam_pos[cam_id] = self._nom_front_cam_pos + self._rng.uniform(-0.015, 0.015, size=3)
            for k, mid in self._mat_ids.items():
                jitter = self._rng.uniform(-0.07, 0.07, size=3)
                rgba = self._nom_mat_rgba[k].copy()
                rgba[:3] = np.clip(rgba[:3] + jitter, 0.05, 0.96)
                self.model.mat_rgba[mid] = rgba

    def _solve_ik_step(self, target_pos: np.ndarray, target_rot: np.ndarray, n_iters: int = 8) -> np.ndarray:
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

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self._apply_domain_randomization()

        cab_y_jitter = float(self._rng.uniform(-0.012, 0.012))
        self.model.body_pos[self.cabinet_body_id, 1] = self._nom_cabinet_pos[1] + cab_y_jitter

        # 3 well-separated workspace slots on left side of table (preventing mutual collision during grasp)
        base_slots = [
            np.array([0.36, 0.09]),
            np.array([0.48, 0.09]),
            np.array([0.42, 0.22]),
        ]
        perm = self._rng.permutation(len(OBJECT_NAMES))
        for slot_idx, obj_idx in enumerate(perm):
            name = OBJECT_NAMES[int(obj_idx)]
            qadr = self.obj_qadr[name]
            jitter = self._rng.uniform(-0.018, 0.018, size=2)
            xy = base_slots[slot_idx] + jitter
            yaw = float(self._rng.uniform(-0.30, 0.30))
            self.data.qpos[qadr : qadr + 3] = [xy[0], xy[1], 0.022]
            self.data.qpos[qadr + 3 : qadr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        # Choose target object & natural language instruction
        opts = options or {}
        if "target_name" in opts:
            self.target_name = str(opts["target_name"])
        else:
            self.target_name = str(OBJECT_NAMES[int(self._rng.integers(0, len(OBJECT_NAMES)))])

        templates = INSTRUCTION_TEMPLATES[self.target_name]
        if self.cfg.heldout_paraphrase:
            tmpl_pool = templates[4:]
        else:
            tmpl_pool = templates[:4]
        self.instruction = str(tmpl_pool[int(self._rng.integers(0, len(tmpl_pool)))])
        self.text_tokens = tokenize_instruction(self.instruction)

        self.data.qpos[self.drawer_qadr] = 0.0
        self.data.qpos[self.arm_qpos_adr] = HOME_QPOS.copy()
        self.data.qpos[self.left_finger_qadr] = 0.036
        self.data.qpos[self.right_finger_qadr] = 0.036
        mujoco.mj_forward(self.model, self.data)

        start_tcp = np.array([0.38, 0.0, 0.23], dtype=np.float64)
        q_init = self._solve_ik_step(start_tcp, DESIRED_TCP_ROT, n_iters=25)
        self.data.qpos[self.arm_qpos_adr] = q_init
        self.data.ctrl[self.arm_ctrl_ids] = q_init
        self.data.ctrl[self.gripper_ctrl_id] = 0.036
        mujoco.mj_forward(self.model, self.data)

        for _ in range(25):
            mujoco.mj_step(self.model, self.data)

        self._tcp_target = self.data.site_xpos[self.tcp_site_id].copy()
        self._gripper_target = 0.036
        self.step_count = 0
        self._stage_flags = {
            "opened": False,
            "grasped_target": False,
            "wrong_object_grasp": False,
            "placed_target": False,
            "closed": False,
            "goal_reached": False,
            "success": False,
        }

        obs = self._get_obs()
        info = self.get_privileged_state()
        info.update(self._stage_flags)
        return obs, info

    def _finger_contacts_map(self) -> tuple[dict[str, bool], bool]:
        """Return ({obj_name: both_fingers_touch}, both_fingers_touch_handle)."""
        l_obj = {n: False for n in OBJECT_NAMES}
        r_obj = {n: False for n in OBJECT_NAMES}
        l_h = r_h = False
        left_geoms = {self.left_pad_geom_id, self.left_arm_geom_id}
        right_geoms = {self.right_pad_geom_id, self.right_arm_geom_id}

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            pair = {g1, g2}
            if self.handle_geom_id in pair:
                if g1 in left_geoms or g2 in left_geoms:
                    l_h = True
                if g1 in right_geoms or g2 in right_geoms:
                    r_h = True
            for name, gid in self.obj_geom_id.items():
                if gid in pair:
                    if g1 in left_geoms or g2 in left_geoms:
                        l_obj[name] = True
                    if g1 in right_geoms or g2 in right_geoms:
                        r_obj[name] = True
        return {n: (l_obj[n] and r_obj[n]) for n in OBJECT_NAMES}, (l_h and r_h)

    def _is_obj_inside_drawer(self, name: str) -> bool:
        pos = self.data.qpos[self.obj_qadr[name] : self.obj_qadr[name] + 3]
        dc = self.data.site_xpos[self.drawer_center_site_id]
        return bool(abs(pos[0] - dc[0]) < 0.078 and abs(pos[1] - dc[1]) < 0.072 and -0.035 < (pos[2] - dc[2]) < 0.055)

    def get_privileged_state(self) -> dict[str, Any]:
        grasped_map, handle_grasped = self._finger_contacts_map()
        t_qadr = self.obj_qadr[self.target_name]
        return {
            "target_name": self.target_name,
            "instruction": self.instruction,
            "tcp_pos": self.data.site_xpos[self.tcp_site_id].copy(),
            "handle_pos": self.data.site_xpos[self.handle_site_id].copy(),
            "drawer_center_pos": self.data.site_xpos[self.drawer_center_site_id].copy(),
            "drawer_qpos": float(self.data.qpos[self.drawer_qadr]),
            "target_pos": self.data.qpos[t_qadr : t_qadr + 3].copy(),
            "target_grasped": bool(grasped_map[self.target_name]),
            "any_wrong_grasped": any(v for k, v in grasped_map.items() if k != self.target_name),
            "handle_grasped": bool(handle_grasped),
            "target_in_drawer": self._is_obj_inside_drawer(self.target_name),
            "any_wrong_in_drawer": any(
                self._is_obj_inside_drawer(k) for k in OBJECT_NAMES if k != self.target_name
            ),
            "step": self.step_count,
        }

    def _get_proprio(self) -> np.ndarray:
        q_arm = self.data.qpos[self.arm_qpos_adr]
        tcp_pos = self.data.site_xpos[self.tcp_site_id]
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, None, self.tcp_site_id)
        tcp_vel = jacp @ self.data.qvel
        grip = float(self.data.qpos[self.left_finger_qadr]) / 0.040
        grasped_map, handle_grasped = self._finger_contacts_map()
        contact_flag = 1.0 if (handle_grasped or any(grasped_map.values())) else 0.0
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
        return {
            "front_rgb": front_rgb,
            "wrist_rgb": wrist_rgb,
            "proprio": proprio,
            "text_tokens": self.text_tokens.copy(),
        }

    def render_video_frame(self) -> np.ndarray:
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

        actual_tcp = self.data.site_xpos[self.tcp_site_id]
        diff = self._tcp_target - actual_tcp
        norm = float(np.linalg.norm(diff))
        if norm > 0.05:
            self._tcp_target = actual_tcp + diff * (0.05 / norm)

        self.step_count += 1
        st = self.get_privileged_state()

        if st["drawer_qpos"] >= 0.12:
            self._stage_flags["opened"] = True
        if st["target_grasped"] and st["target_pos"][2] >= 0.08:
            self._stage_flags["grasped_target"] = True
        if st["any_wrong_grasped"]:
            self._stage_flags["wrong_object_grasp"] = True
        if self._stage_flags["opened"] and st["target_in_drawer"] and not st["target_grasped"]:
            self._stage_flags["placed_target"] = True
        if self._stage_flags["placed_target"] and st["target_in_drawer"] and st["drawer_qpos"] <= 0.025:
            self._stage_flags["closed"] = True
            self._stage_flags["goal_reached"] = True
            if not self._stage_flags["wrong_object_grasp"] and not st["any_wrong_in_drawer"]:
                self._stage_flags["success"] = True

        reward = float(
            0.25 * self._stage_flags["opened"]
            + 0.25 * self._stage_flags["grasped_target"]
            + 0.25 * self._stage_flags["placed_target"]
            + 1.0 * self._stage_flags["success"]
        )
        terminated = bool(self._stage_flags["success"])
        truncated = bool(self.step_count >= self.cfg.max_steps)

        obs = self._get_obs()
        info = st
        info.update(self._stage_flags)
        return obs, reward, terminated, truncated, info
