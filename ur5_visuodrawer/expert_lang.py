"""Scripted physical expert for Stage-2 multi-object language-conditioned drawer task."""

from __future__ import annotations

from typing import Any
import numpy as np


class LangDrawerScriptedExpert:
    """Executes open drawer -> grasp instructed target object -> place in drawer -> close drawer."""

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
        obj = state["target_pos"]
        drawer_q = state["drawer_qpos"]

        OPEN = 0.85
        HANDLE_OPEN = 0.20
        CLOSE = -1.0

        if self.phase == 0:
            tgt = handle + np.array([0.0, 0.0, 0.09])
            if np.linalg.norm(tcp - tgt) < 0.014:
                self.phase = 1
            return self._move_action(tcp, tgt, HANDLE_OPEN, gain=0.95)

        if self.phase == 1:
            tgt = handle + np.array([0.0, 0.0, 0.002])
            if np.linalg.norm(tcp - tgt) < 0.010:
                self.phase = 2
                self.hold_counter = 0
            return self._move_action(tcp, tgt, HANDLE_OPEN, gain=0.75)

        if self.phase == 2:
            tgt = handle + np.array([0.0, 0.0, 0.002])
            self.hold_counter += 1
            if (state["handle_grasped"] and self.hold_counter >= 2) or self.hold_counter >= 8:
                self.phase = 3
            return self._move_action(tcp, tgt, CLOSE, gain=0.4)

        if self.phase == 3:
            if drawer_q >= 0.145:
                self.phase = 4
                self.hold_counter = 0
            tgt = handle + np.array([-0.045, 0.0, 0.002])
            return self._move_action(tcp, tgt, CLOSE, gain=0.80)

        if self.phase == 4:
            self.hold_counter += 1
            if self.hold_counter <= 3:
                return self._move_action(tcp, tcp, OPEN, gain=0.3)
            tgt = np.array([tcp[0], tcp[1], 0.22])
            if tcp[2] >= 0.205:
                self.phase = 5
            return self._move_action(tcp, tgt, OPEN, gain=0.95)

        if self.phase == 5:
            tgt = np.array([obj[0], obj[1], 0.17])
            if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.010 and abs(tcp[2] - tgt[2]) < 0.018:
                self.phase = 6
            return self._move_action(tcp, tgt, OPEN, gain=0.95)

        if self.phase == 6:
            tgt = np.array([obj[0], obj[1], obj[2] - 0.003])
            if np.linalg.norm(tcp - tgt) < 0.008:
                self.phase = 7
                self.hold_counter = 0
            return self._move_action(tcp, tgt, OPEN, gain=0.65)

        if self.phase == 7:
            tgt = np.array([obj[0], obj[1], obj[2] - 0.003])
            self.hold_counter += 1
            if (state["target_grasped"] and self.hold_counter >= 2) or self.hold_counter >= 8:
                self.phase = 8
            return self._move_action(tcp, tgt, CLOSE, gain=0.35)

        if self.phase == 8:
            tgt = np.array([tcp[0], tcp[1], 0.23])
            if tcp[2] >= 0.215:
                self.phase = 9
            return self._move_action(tcp, tgt, CLOSE, gain=0.85)

        if self.phase == 9:
            tgt = np.array([drawer_c[0], drawer_c[1], 0.23])
            if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.012:
                self.phase = 10
            return self._move_action(tcp, tgt, CLOSE, gain=0.90)

        if self.phase == 10:
            tgt = np.array([drawer_c[0], drawer_c[1], drawer_c[2] + 0.025])
            if np.linalg.norm(tcp - tgt) < 0.012:
                self.phase = 11
                self.hold_counter = 0
            return self._move_action(tcp, tgt, CLOSE, gain=0.65)

        if self.phase == 11:
            self.hold_counter += 1
            if self.hold_counter <= 3:
                return self._move_action(tcp, tcp, OPEN, gain=0.3)
            tgt = np.array([drawer_c[0], drawer_c[1], 0.22])
            if tcp[2] >= 0.205:
                self.phase = 12
            return self._move_action(tcp, tgt, OPEN, gain=0.95)

        if self.phase == 12:
            tgt = np.array([handle[0] - 0.055, handle[1], handle[2] + 0.004])
            if np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015 and abs(tcp[2] - tgt[2]) < 0.015:
                self.phase = 13
            return self._move_action(tcp, tgt, CLOSE, gain=0.95)

        if self.phase == 13:
            if drawer_q <= 0.012:
                self.phase = 14
            tgt = np.array([handle[0] + 0.045, handle[1], handle[2] + 0.004])
            return self._move_action(tcp, tgt, CLOSE, gain=0.75)

        return np.array([0.0, 0.0, 0.0, CLOSE], dtype=np.float32)
