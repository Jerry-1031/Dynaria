"""Dynamix 正面 DP 自动拆手求解器 + 推理期实时双手物理状态机。

- 坐标体系：21 个精细无轨槽位（中心坐标 0.5, 0.7, ..., 4.5，步长 0.2）
- assign_hands_front: 对真实谱面正面音符序列反推每颗音符最合理的左手(0)/右手(1)归属
- HandStateMachine: 推理期逐颗采样时的物理护栏，杜绝同帧重叠、Hold冲突、反手打结与超速瞬移
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

NUM_POS_BINS = 21
POS_MIN = 0.5
POS_MAX = 4.5
POS_STEP = (POS_MAX - POS_MIN) / (NUM_POS_BINS - 1)  # 0.2


def pos_to_bin(center_pos: float) -> int:
    clamped = float(np.clip(center_pos, POS_MIN, POS_MAX))
    return int(round((clamped - POS_MIN) / POS_STEP))


def bin_to_pos(bin_idx: int) -> float:
    b = int(np.clip(bin_idx, 0, NUM_POS_BINS - 1))
    return round(POS_MIN + b * POS_STEP, 2)


def mirror_pos_bin(bin_idx: int) -> int:
    if bin_idx >= NUM_POS_BINS:
        return bin_idx
    return (NUM_POS_BINS - 1) - bin_idx


@dataclass
class FrontNoteBrief:
    start_sec: float
    end_sec: float
    start_bar: float
    center_pos: float
    note_type: str  # NORMAL | CHAIN | HOLD


def assign_hands_front(notes: List[FrontNoteBrief]) -> List[int]:
    """用启发式+维特比思想快速为整张正面谱面的音符分配左右手 (0=左手L, 1=右手R)。"""
    n = len(notes)
    if n == 0:
        return []

    hands = [0] * n
    # 按同拍（时间差 <= 15ms）分组
    groups: List[List[int]] = []
    cur = [0]
    for i in range(1, n):
        if abs(notes[i].start_sec - notes[cur[0]].start_sec) <= 0.015:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)

    # 跟踪双手最后状态: [pos, last_time, hold_until]
    pos_h = [1.5, 3.5]
    time_h = [-10.0, -10.0]
    hold_h = [-10.0, -10.0]

    for g in groups:
        # 组内按横坐标从左到右排
        g_sorted = sorted(g, key=lambda idx: notes[idx].center_pos)
        t_now = notes[g_sorted[0]].start_sec

        if len(g_sorted) >= 2:
            # 双押/多押：左侧归左手，右侧归右手
            for k, idx in enumerate(g_sorted):
                h = 0 if k < len(g_sorted) // 2 else 1
                hands[idx] = h
                pos_h[h] = notes[idx].center_pos
                time_h[h] = t_now
                if notes[idx].note_type == "HOLD":
                    hold_h[h] = max(hold_h[h], notes[idx].end_sec - 0.02)
            continue

        idx = g_sorted[0]
        p = notes[idx].center_pos
        costs = [0.0, 0.0]

        for h in (0, 1):
            other = 1 - h
            dt = max(t_now - time_h[h], 0.01)
            dist = abs(p - pos_h[h])

            # 1. 若该手正被 Hold 锁定，施加极高代价
            if t_now < hold_h[h]:
                costs[h] += 100.0

            # 2. 单手移动速度代价（超速移位重罚）
            speed = dist / dt
            costs[h] += 0.35 * dist + (2.5 * (speed - 12.0) if speed > 12.0 else 0.0)

            # 3. 高速同手纵连惩罚（16分/12分间隔内强烈鼓励换手交互）
            if dt < 0.16:
                costs[h] += 3.5 * (0.16 - dt) / 0.16

            # 4. 防双手反手交叉（左手跑到右手右边或反之）
            if h == 0 and p > pos_h[1] + 0.25 and (t_now - time_h[1]) < 0.45:
                costs[h] += 6.0 * (p - pos_h[1])
            elif h == 1 and p < pos_h[0] - 0.25 and (t_now - time_h[0]) < 0.45:
                costs[h] += 6.0 * (pos_h[0] - p)

            # 5. 自然左右半球先验（左手偏左，右手偏右）
            if h == 0:
                costs[h] += max(0.0, p - 2.6) * 0.45
            else:
                costs[h] += max(0.0, 2.4 - p) * 0.45

        best_h = 0 if costs[0] <= costs[1] else 1
        hands[idx] = best_h
        pos_h[best_h] = p
        time_h[best_h] = t_now
        if notes[idx].note_type == "HOLD":
            hold_h[best_h] = max(hold_h[best_h], notes[idx].end_sec - 0.02)

    return hands


class HandStateMachine:
    """推理期实时双手物理护栏：采样前屏蔽反人类交叉、Hold冲突、同帧重叠与超速瞬移。"""

    def __init__(self, two_finger_mode: bool = True) -> None:
        self.two_finger_mode = two_finger_mode
        self.pos_bin = [5, 15]         # 初始左手 1.5 (bin 5), 右手 3.5 (bin 15)
        self.last_time = [-10.0, -10.0]
        self.hold_until = [-10.0, -10.0]
        self.chord_used_bins: List[int] = []
        self.chord_time = -10.0

    def valid_hand_mask(self, t_now: float) -> np.ndarray:
        """返回 [2] bool，指示左右手当前是否空闲可用。"""
        avail = np.array([t_now >= self.hold_until[0], t_now >= self.hold_until[1]], dtype=bool)
        if not avail.any():
            # 极端多指情形兜底放开
            avail[:] = True
        return avail

    def valid_pos_mask(self, hand: int, t_now: float, is_chord_sibling: bool = False) -> np.ndarray:
        """返回 [21] bool 物理合法落点掩码。"""
        mask = np.ones(NUM_POS_BINS, dtype=bool)
        other = 1 - hand

        # 1. 同帧多押：禁止与已放置音符重叠（至少隔开 4 个 0.2 槽位 = 0.8 宽度）
        if abs(t_now - self.chord_time) <= 0.015:
            for ub in self.chord_used_bins:
                lo = max(0, ub - 4)
                hi = min(NUM_POS_BINS, ub + 5)
                mask[lo:hi] = False

        # 2. 防反手打结交叉（另一只手刚按过或正按着 Hold）
        other_active = (t_now < self.hold_until[other]) or ((t_now - self.last_time[other]) < 0.35)
        if other_active:
            ob = self.pos_bin[other]
            if hand == 0:
                # 左手不得越过右手中心右侧（保留安全间隔）
                cut = max(1, ob - (2 if is_chord_sibling else 0))
                mask[cut:] = False
            else:
                cut = min(NUM_POS_BINS - 1, ob + (3 if is_chord_sibling else 1))
                mask[:cut] = False

        # 3. 单手极限移速限制（避免 16 分高速段出现横跨全屏的单手瞬移）
        dt = max(t_now - self.last_time[hand], 0.02)
        if dt < 0.30:
            max_bins = max(3, int(round((dt * 18.0) / POS_STEP)))
            pb = self.pos_bin[hand]
            lo = max(0, pb - max_bins)
            hi = min(NUM_POS_BINS, pb + max_bins + 1)
            speed_mask = np.zeros(NUM_POS_BINS, dtype=bool)
            speed_mask[lo:hi] = True
            if (mask & speed_mask).any():
                mask &= speed_mask

        # 兜底：若约束过严导致全 False，放宽回仅保留不与同帧重叠
        if not mask.any():
            mask[:] = True
            if abs(t_now - self.chord_time) <= 0.015:
                for ub in self.chord_used_bins:
                    mask[max(0, ub - 3) : min(NUM_POS_BINS, ub + 4)] = False
            if not mask.any():
                mask[:] = True
        return mask

    def step(self, hand: int, pos_bin: int, t_now: float, end_sec: float, is_hold: bool) -> None:
        if abs(t_now - self.chord_time) > 0.015:
            self.chord_time = t_now
            self.chord_used_bins = [pos_bin]
        else:
            self.chord_used_bins.append(pos_bin)
        self.pos_bin[hand] = pos_bin
        self.last_time[hand] = t_now
        if is_hold:
            self.hold_until[hand] = max(self.hold_until[hand], end_sec - 0.02)
