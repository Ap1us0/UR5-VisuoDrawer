"""Scripted physical expert for UR5e long-horizon drawer task (used solely for demonstration collection)."""

from __future__ import annotations

from typing import Any
import numpy as np


class DrawerScriptedExpert:
    """Deterministic contact-aware finite-state-machine expert:
    1. Open drawer (grasp handle -> pull to >= 0.145 m -> release & lift)
    2. Pick cube (approach -> descend -> contact-triggered grasp -> lift)
    3. Place cube inside drawer (move over drawer -> lower -> release & lift)
    4. Close drawer (approach front panel -> push closed <= 0.015 m)
    """

    def __init__(self, max_delta_xyz: float = 0.025) -> None:
        self.max_delta_xyz = max_delta_xyz
        self.phase = 0
        self.hold_counter = 0

    def reset(self) -> None:
        self.phase = 0
        self.hold_counter = 0

    def _move_action(self, cur: np.ndarray, target: np.ndarray, grip: float, gain: float = 1.0) -> np.ndarray:
        diff = target - cur
        step = np.clip(diff / self.max_delta_xyz, -1.0, 1.0) * gain
        return np.array([step[0], step[1], step[2], grip], dtype=np.float32)

    def act(self, state: dict[str, Any]) -> np.ndarray:
        tcp = state["tcp_pos"]
        handle = state["handle_pos"]
        drawer_c = state["drawer_center_pos"]
        cube = state["cube_pos"]
        drawer_q = state["drawer_qpos"]

        OPEN = 0.85        # ~3.7 cm half-width for cube
        HANDLE_OPEN = 0.20 # ~2.4 cm half-width for handle (clear of front panel)
        CLOSE = -1.0       # 0.0 cm half-width

        # Phase 0: Move above drawer handle
        if self.phase == 0:
            tgt = handle + np.array([0.0, 0.0, 0.09])
            if np.linalg.norm(tcp - tgt) < 0.014:
                self.phase = 1
            return self._move_action(tcp, tgt, HANDLE_OPEN, gain=0.95)

        # Phase 1: Descend onto handle bar
        if self.phase == 1:
            tgt = handle + np.array([0.0, 0.0, 0.002])
            if np.linalg.norm(tcp - tgt) < 0.010:
                self.phase = 2
                self.hold_counter = 0
            return self._move_action(tcp, tgt, HANDLE_OPEN, gain=0.75)

        # Phase 2: Close gripper onto handle (contact-triggered)
        if self.phase == 2:
            tgt = handle + np.array([0.0, 0.0, 0.002])
            self.hold_counter += 1
            if (state["handle_grasped"] and self.hold_counter >= 2) or self.hold_counter >= 8:
                self.phase = 3
            return self._move_action(tcp, tgt, CLOSE, gain=0.4)

        # Phase 3: Pull drawer straight along -X until opened >= 0.145 m
        if self.phase == 3:
            if drawer_q >= 0.145:
                self.phase = 4
                self.hold_counter = 0
            tgt = handle + np.array([-0.045, 0.0, 0.002])
            return self._move_action(tcp, tgt, CLOSE, gain=0.80)

        # Phase 4: Release handle & lift safely above cabinet
        if self.phase == 4:
            self.hold_counter += 1
            if self.hold_counter <= 3:
                return self._move_action(tcp, tcp, OPEN, gain=0.3)
            tgt = np.array([tcp[0], tcp[1], 0.22])
            if tcp[2] >= 0.205:
                self.phase = 5
            return self._move_action(tcp, tgt, OPEN, gain=0.95)

        # Phase 5: Move above target cube
        if self.phase == 5:
            tgt = np.array([cube[0], cube[1], 0.16])
            if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.010 and abs(tcp[2] - tgt[2]) < 0.018:
                self.phase = 6
            return self._move_action(tcp, tgt, OPEN, gain=0.95)

        # Phase 6: Descend onto cube center
        if self.phase == 6:
            tgt = np.array([cube[0], cube[1], cube[2] - 0.003])
            if np.linalg.norm(tcp - tgt) < 0.008:
                self.phase = 7
                self.hold_counter = 0
            return self._move_action(tcp, tgt, OPEN, gain=0.65)

        # Phase 7: Close gripper on cube (contact-triggered, avoids ambiguity)
        if self.phase == 7:
            tgt = np.array([cube[0], cube[1], cube[2] - 0.003])
            self.hold_counter += 1
            if (state["cube_grasped"] and self.hold_counter >= 2) or self.hold_counter >= 8:
                self.phase = 8
            return self._move_action(tcp, tgt, CLOSE, gain=0.35)

        # Phase 8: Lift cube to safe transit height
        if self.phase == 8:
            tgt = np.array([tcp[0], tcp[1], 0.23])
            if tcp[2] >= 0.215:
                self.phase = 9
            return self._move_action(tcp, tgt, CLOSE, gain=0.85)

        # Phase 9: Transit above open drawer interior
        if self.phase == 9:
            tgt = np.array([drawer_c[0], drawer_c[1], 0.23])
            if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.012:
                self.phase = 10
            return self._move_action(tcp, tgt, CLOSE, gain=0.90)

        # Phase 10: Lower cube into drawer interior
        if self.phase == 10:
            tgt = np.array([drawer_c[0], drawer_c[1], drawer_c[2] + 0.025])
            if np.linalg.norm(tcp - tgt) < 0.012:
                self.phase = 11
                self.hold_counter = 0
            return self._move_action(tcp, tgt, CLOSE, gain=0.65)

        # Phase 11: Release cube and lift clear of drawer
        if self.phase == 11:
            self.hold_counter += 1
            if self.hold_counter <= 3:
                return self._move_action(tcp, tcp, OPEN, gain=0.3)
            tgt = np.array([drawer_c[0], drawer_c[1], 0.22])
            if tcp[2] >= 0.205:
                self.phase = 12
            return self._move_action(tcp, tgt, OPEN, gain=0.95)

        # Phase 12: Move to pushing stance in front (-X) of drawer handle, fingers closed
        if self.phase == 12:
            tgt = np.array([handle[0] - 0.055, handle[1], handle[2] + 0.004])
            if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015 and abs(tcp[2] - tgt[2]) < 0.015:
                self.phase = 13
            return self._move_action(tcp, tgt, CLOSE, gain=0.95)

        # Phase 13: Push drawer along +X until fully closed
        if self.phase == 13:
            if drawer_q <= 0.012:
                self.phase = 14
            tgt = np.array([handle[0] + 0.045, handle[1], handle[2] + 0.004])
            return self._move_action(tcp, tgt, CLOSE, gain=0.75)

        # Phase 14: Hold steady
        return np.array([0.0, 0.0, 0.0, CLOSE], dtype=np.float32)
