#!/usr/bin/env python3
"""PathGuard-Net V3: complete implementation (simulator + PathGuard-Net + 7 baselines +
validation tuning + experiment runner for Tables 1-7 and Figs. 3-9) in one file.

Usage
    python pathguard_net.py --mode SMOKE --out results_smoke     # pipeline check, numbers meaningless
    python pathguard_net.py --mode CPU   --out results_cpu       # short run that fits on a CPU
    python pathguard_net.py --mode QUICK --out results_quick     # Colab GPU, a few hours
    python pathguard_net.py --mode FULL  --out results_full      # paper protocol: 10 seeds x 500 test episodes
    python pathguard_net.py --summarize results_dir [more_dirs]  # tables + figures from finished runs

Every number in every table is measured by this script. Nothing is typed in.
The simulator is custom (SimNav-3D), not AirSim and not UAV-PathBench; a paper that
reports these numbers must say so.

Built on the Dec 26 Colab notebook (pathguard_net_colab.py). Changes in V3:
  * CAR is reported as in Eq. (18) of the paper (fraction of UAV time steps without a
    collision); the mission-level rate is kept as CAR_mission.
  * CLMR_uav (fraction of flying-UAV steps with a link path to the ground station) is
    reported beside CLMR (fraction of steps in which EVERY flying UAV has such a path).
  * Every metric gets mean +- SD over seeds; Welch t-test with df and Cohen's d.
  * Validation-only tuning of PathGuard-Net training settings (tune_pathguard).
  * CPU mode, per-worker output folders, --seeds / --methods / --experiments options,
    torch thread control and a summarize step that merges several folders.
"""
# =============================================================================
# PART 1 - SimNav-3D: a lightweight, vectorised 3-D multi-UAV simulator (NumPy)
# =============================================================================
# World       : 80 m x 80 m x 20 m box, ground at z = 0, ceiling at z = 20 m.
# Obstacles   : static vertical cylinders (buildings / poles) with finite height,
#               dynamic spheres (other aircraft / birds) moving and bouncing.
# Disturbance : Ornstein-Uhlenbeck wind gusts added to the ground velocity.
# Sensing     : 40 range rays (24 horizontal + 8 at +30 deg + 8 at -30 deg),
#               3 nearest UAVs (relative position / velocity), link status.
# Actuation   : 4-DoF command (vx, vy, vz, yaw-rate) with first-order lag.
# Energy      : rotary-wing propulsion power model of Zeng, Xu & Zhang,
#               IEEE Trans. Wireless Commun. 18(4), 2019, + climb + yaw terms.
# Links       : log-distance SNR, -10 dB per building blocking line of sight,
#               link usable if SNR >= threshold; ground station at the centre.
# Reward      : Eq. (2) of the paper with Eqs. (11)-(12).
# =============================================================================
import copy
import glob
import heapq
import json
import math
import os
import time
from dataclasses import dataclass, field, replace, asdict

import numpy as np


@dataclass
class EnvConfig:
    n_uav: int = 4
    world: float = 80.0            # side of the square arena (m)
    ceiling: float = 20.0          # flight ceiling (m)
    dt: float = 0.5                # control period (s)
    t_max: int = 300               # episode limit (steps) -> 150 s
    vmax_h: float = 3.0            # max horizontal speed (m/s)
    vmax_z: float = 1.5            # max vertical speed (m/s)
    wmax: float = 1.0              # max yaw rate (rad/s)
    tau_v: float = 0.5             # velocity tracking factor per step
    uav_radius: float = 0.4        # collision radius of one UAV (m)
    n_static: int = 20             # static cylinders at full difficulty
    static_r: tuple = (1.5, 4.0)
    static_h: tuple = (8.0, 25.0)  # some are lower than the ceiling (fly-over)
    n_dynamic: int = 6             # moving spheres at full difficulty
    dyn_r: tuple = (0.8, 1.6)
    dyn_speed: tuple = (0.5, 1.5)
    wind_sigma: float = 0.4        # OU gust intensity (m/s per sqrt(s))
    wind_theta: float = 0.3        # OU mean reversion (1/s)
    n_rays_h: int = 24
    n_rays_tilt: int = 8
    ray_range: float = 12.0
    sensor_noise: float = 0.0      # std of additive noise on normalised rays
    neigh_k: int = 3
    neigh_range: float = 15.0      # on-board sensing range for other UAVs
    r_comm: float = 30.0           # UAV-UAV line-of-sight link range (m)
    r_ground: float = 70.0         # UAV-ground line-of-sight link range (m)
    ground_station: tuple = (0.0, 0.0, 2.0)
    block_db: float = 10.0         # attenuation per blocking building (dB)
    pathloss_exp: float = 2.2
    packet_loss: float = 0.0       # probability that a usable link drops
    min_start_goal: float = 40.0   # minimum start-goal distance (m)
    goal_tol: float = 2.0          # goal reached radius (m)
    delta_sg: float = 3.0          # sub-goal tolerance (Eq. 10)
    battery_wh: float = 50.0
    # ---- reward, Eq. (2), (11), (12) ----
    w: tuple = (0.35, 0.25, 0.20, 0.10, 0.10)
    c_e: float = 0.01
    k_rot: float = 0.5
    C_col: float = 100.0
    d_safe: float = 1.5
    d_warn: float = 3.0            # r_safe starts below this clearance (m)
    r_goal: float = 10.0           # terminal bonus on reaching the goal
    r_crash: float = -10.0         # terminal penalty on a collision
    difficulty: float = 1.0        # curriculum knob in [0, 1]


def env_variant(name, base=None):
    """Named evaluation environments (all built from the same simulator)."""
    base = base or EnvConfig()
    if name == "SimNav-Base":
        return replace(base)
    if name == "SimNav-Ext":      # +50 % obstacles and sensor noise
        return replace(base, n_static=int(round(base.n_static * 1.5)),
                       n_dynamic=int(round(base.n_dynamic * 1.5)), sensor_noise=0.05)
    if name == "SimNav-Comm":     # shorter links + packet loss (bandwidth-limited)
        return replace(base, r_comm=20.0, r_ground=55.0, packet_loss=0.10)
    raise ValueError(name)


def propulsion_power(vh, vz, omega):
    """Rotary-wing power (W), Zeng et al. 2019, plus climb and yaw terms."""
    P0, Pi, Utip, v0, d0, rho, s, A = 79.86, 88.63, 120.0, 4.03, 0.6, 1.225, 0.05, 0.503
    blade = P0 * (1.0 + 3.0 * vh ** 2 / Utip ** 2)
    induced = Pi * np.sqrt(np.sqrt(1.0 + vh ** 4 / (4.0 * v0 ** 4)) - vh ** 2 / (2.0 * v0 ** 2))
    parasite = 0.5 * d0 * rho * s * A * vh ** 3
    climb = 2.0 * 9.81 * np.maximum(vz, 0.0)          # m = 2 kg
    yaw = 5.0 * omega ** 2
    return blade + induced + parasite + climb + yaw


# High-level (D3QN) waypoint action set: 0 = "towards goal", then 16 azimuths
# level, 8 azimuths climbing 4 m, 8 azimuths descending 4 m.
def build_waypoint_actions(dist=12.0):
    acts = [np.zeros(3)]
    for k in range(16):
        a = 2 * math.pi * k / 16
        acts.append(np.array([math.cos(a) * dist, math.sin(a) * dist, 0.0]))
    for dz in (4.0, -4.0):
        for k in range(8):
            a = 2 * math.pi * k / 8
            acts.append(np.array([math.cos(a) * dist, math.sin(a) * dist, dz]))
    return np.stack(acts).astype(np.float32)


class VecUAVEnv:
    """E independent episodes, each with N UAVs, stepped in lock-step."""

    GRID = 15          # local occupancy grid for the global planner (15 x 15)
    CELL = 2.0         # 2 m cells -> 30 m x 30 m window
    ZOFF = (-3.0, 0.0, 3.0)

    def __init__(self, cfg: EnvConfig, n_envs: int, seed: int, episodes_per_env=None):
        self.cfg = cfg
        self.E, self.N = n_envs, cfg.n_uav
        self.rng = np.random.default_rng(seed)
        self.M = max(1, int(round(cfg.n_static)))
        self.D = max(1, int(round(cfg.n_dynamic)))
        self.half = cfg.world / 2.0
        self.difficulty = cfg.difficulty
        self.quota = episodes_per_env
        E, N, M, D = self.E, self.N, self.M, self.D
        self._build_rays()
        f = np.float32
        self.pos = np.zeros((E, N, 3), f); self.vel = np.zeros((E, N, 3), f)
        self.goal = np.zeros((E, N, 3), f); self.wp = np.zeros((E, N, 3), f)
        self.wp_hit = np.zeros((E, N), bool)
        self.active = np.zeros((E, N), bool)
        self.t = np.zeros(E, np.int64)
        self.energy = np.zeros((E, N), f)
        self.c = np.zeros((E, M, 2), f); self.r = np.zeros((E, M), f); self.h = np.zeros((E, M), f)
        self.dp = np.zeros((E, D, 3), f); self.dv = np.zeros((E, D, 3), f); self.dr = np.zeros((E, D), f)
        self.wind = np.zeros((E, 3), f); self.wind_scale = np.zeros(E, f)
        self.finished = np.zeros(E, bool)
        self.episodes_done = np.zeros(E, np.int64)
        self._ep = {}
        for e in range(E):
            self._reset_env(e)
        self._update_comm()
        self.obs = self.observe()
        self.obs_dim = self.obs.shape[-1]
        self.hl_vec_dim = 11
        self.wp_actions = build_waypoint_actions()

    # ------------------------------------------------------------------ setup
    def _build_rays(self):
        cfg = self.cfg
        dirs = []
        for k in range(cfg.n_rays_h):
            a = 2 * math.pi * k / cfg.n_rays_h
            dirs.append([math.cos(a), math.sin(a), 0.0])
        for el in (math.radians(30), -math.radians(30)):
            for k in range(cfg.n_rays_tilt):
                a = 2 * math.pi * (k + 0.5) / cfg.n_rays_tilt
                dirs.append([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
        self.ray_dirs = np.array(dirs, np.float32)
        self.R = len(dirs)

    def _free(self, e, p, margin):
        dxy = np.linalg.norm(self.c[e] - p[:2], axis=-1) - self.r[e]
        ok_static = np.all((dxy > margin) | (p[2] > self.h[e] + margin))
        ok_dyn = np.all(np.linalg.norm(self.dp[e] - p, axis=-1) - self.dr[e] > margin + 1.0)
        return ok_static and ok_dyn

    def _reset_env(self, e):
        cfg, rng, M, D, N = self.cfg, self.rng, self.M, self.D, self.N
        d = float(np.clip(self.difficulty, 0.0, 1.0))
        n_s = int(round(cfg.n_static * (0.3 + 0.7 * d)))
        n_d = int(round(cfg.n_dynamic * d))
        hw = self.half
        self.c[e] = rng.uniform(-hw + 5, hw - 5, (M, 2))
        self.r[e] = rng.uniform(*cfg.static_r, M)
        self.h[e] = rng.uniform(*cfg.static_h, M)
        self.c[e, n_s:] = 1e4; self.r[e, n_s:] = 0.01; self.h[e, n_s:] = 0.0
        self.dp[e, :, :2] = rng.uniform(-hw + 3, hw - 3, (D, 2))
        self.dp[e, :, 2] = rng.uniform(2.0, cfg.ceiling - 2.0, D)
        self.dr[e] = rng.uniform(*cfg.dyn_r, D)
        sp = rng.uniform(*cfg.dyn_speed, D) * (0.5 + 0.5 * d)
        u = rng.normal(size=(D, 3)); u[:, 2] *= 0.3
        u /= np.linalg.norm(u, axis=-1, keepdims=True) + 1e-8
        self.dv[e] = u * sp[:, None]
        self.dp[e, n_d:] = 1e4; self.dv[e, n_d:] = 0.0; self.dr[e, n_d:] = 0.01
        self.wind[e] = 0.0
        self.wind_scale[e] = cfg.wind_sigma * d
        starts, goals = [], []
        for i in range(N):
            for tries in range(4000):
                m = 2.5 if tries < 3000 else 1.0
                p = np.array([rng.uniform(-hw + 4, hw - 4), rng.uniform(-hw + 4, hw - 4),
                              rng.uniform(3.0, 12.0)], np.float32)
                if not self._free(e, p, m):
                    continue
                if any(np.linalg.norm(p - q) < 5.0 for q in starts):
                    continue
                starts.append(p); break
            else:
                starts.append(p)
            for tries in range(4000):
                m = 2.5 if tries < 3000 else 1.0
                need = cfg.min_start_goal if tries < 3000 else cfg.min_start_goal * 0.6
                g = np.array([rng.uniform(-hw + 4, hw - 4), rng.uniform(-hw + 4, hw - 4),
                              rng.uniform(3.0, 15.0)], np.float32)
                if np.linalg.norm(g - starts[-1]) < need or not self._free(e, g, m):
                    continue
                if any(np.linalg.norm(g - q) < 5.0 for q in goals):
                    continue
                goals.append(g); break
            else:
                goals.append(g)
        self.pos[e] = np.stack(starts); self.goal[e] = np.stack(goals)
        self.vel[e] = 0.0
        self.wp[e] = self.goal[e]; self.wp_hit[e] = False
        self.active[e] = True
        self.t[e] = 0
        self.energy[e] = 0.0
        self._ep[e] = dict(success=np.zeros(N, bool), crash=np.zeros(N, bool),
                           t_finish=np.full(N, -1), energy=np.zeros(N), path=np.zeros(N),
                           straight=np.linalg.norm(self.goal[e] - self.pos[e], axis=-1),
                           conn_steps=0, conn_uav_steps=0, steps=0, uav_steps=0, collisions=0, msgs=0)

    # -------------------------------------------------------------- geometry
    def _clearance(self, pos):
        """Surface distances: static (E,N,M), dynamic (E,N,D), bounds (E,N)."""
        dxy = np.linalg.norm(pos[:, :, None, :2] - self.c[:, None], axis=-1) - self.r[:, None]
        dz = pos[:, :, None, 2] - self.h[:, None]
        s_static = np.where(dz > 0, np.sqrt(np.maximum(dxy, 0) ** 2 + dz ** 2), dxy)
        s_dyn = np.linalg.norm(pos[:, :, None] - self.dp[:, None], axis=-1) - self.dr[:, None]
        hw = self.half
        b = np.minimum.reduce([pos[..., 2], self.cfg.ceiling - pos[..., 2],
                               hw - np.abs(pos[..., 0]), hw - np.abs(pos[..., 1])])
        return s_static, s_dyn, b

    def _rays(self, pos):
        cfg = self.cfg
        Dr = self.ray_dirs; dxy = Dr[:, :2]; dz = Dr[:, 2]
        # --- finite vertical cylinders
        o = pos[:, :, None, :2] - self.c[:, None]                       # E,N,M,2
        a = (dxy ** 2).sum(-1)                                            # R
        b = 2.0 * np.einsum('enmk,rk->enrm', o, dxy)                      # E,N,R,M
        cc = ((o ** 2).sum(-1) - self.r[:, None] ** 2)[:, :, None, :]    # E,N,1,M
        disc = b ** 2 - 4.0 * a[None, None, :, None] * cc
        t1 = (-b - np.sqrt(np.maximum(disc, 0))) / (2.0 * a[None, None, :, None])
        inside = cc < 0
        t = np.where(inside, 0.0, t1)
        zhit = pos[:, :, None, None, 2] + t * dz[None, None, :, None]
        hit = (disc >= 0) & (t >= 0) & (zhit <= self.h[:, None, None, :]) & (zhit >= 0)
        tc = np.where(hit, t, np.inf).min(-1)
        # --- spheres
        o3 = pos[:, :, None] - self.dp[:, None]                           # E,N,D,3
        b3 = np.einsum('endk,rk->enrd', o3, Dr)
        c3 = ((o3 ** 2).sum(-1) - self.dr[:, None] ** 2)[:, :, None, :]
        disc3 = b3 ** 2 - c3
        t3 = np.where(c3 < 0, 0.0, -b3 - np.sqrt(np.maximum(disc3, 0)))
        ts = np.where((disc3 >= 0) & (t3 >= 0), t3, np.inf).min(-1)
        # --- ground, ceiling and walls
        z = pos[..., 2:3]; hw = self.half
        with np.errstate(divide='ignore', invalid='ignore'):
            tz = np.where(dz < 0, -z / dz, np.where(dz > 0, (cfg.ceiling - z) / dz, np.inf))
            tx = np.where(Dr[:, 0] > 0, (hw - pos[..., 0:1]) / Dr[:, 0],
                          np.where(Dr[:, 0] < 0, (-hw - pos[..., 0:1]) / Dr[:, 0], np.inf))
            ty = np.where(Dr[:, 1] > 0, (hw - pos[..., 1:2]) / Dr[:, 1],
                          np.where(Dr[:, 1] < 0, (-hw - pos[..., 1:2]) / Dr[:, 1], np.inf))
        tmin = np.minimum.reduce([tc, ts, tz, tx, ty])
        out = np.clip(tmin, 0, cfg.ray_range) / cfg.ray_range
        if cfg.sensor_noise > 0:
            out = np.clip(out + self.rng.normal(0, cfg.sensor_noise, out.shape), 0, 1)
        return out.astype(np.float32)

    def _blocked(self, A, B):
        """Number of buildings blocking each segment A->B. A,B: (E,P,3)."""
        AB = B[..., :2] - A[..., :2]
        C = self.c[:, None]                                               # E,1,M,2
        ab2 = (AB ** 2).sum(-1, keepdims=True) + 1e-6
        t = np.clip(((C - A[:, :, None, :2]) * AB[:, :, None]).sum(-1) / ab2, 0, 1)
        cl = A[:, :, None, :2] + t[..., None] * AB[:, :, None]
        d = np.linalg.norm(C - cl, axis=-1)
        zc = A[:, :, None, 2] + t * (B[:, :, None, 2] - A[:, :, None, 2])
        return ((d < self.r[:, None]) & (zc < self.h[:, None])).sum(-1)

    def _comm(self, pos, mask):
        cfg = self.cfg; E, N = self.E, self.N
        dij = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
        A = np.repeat(pos[:, :, None], N, 2).reshape(E, N * N, 3)
        B = np.repeat(pos[:, None], N, 1).reshape(E, N * N, 3)
        nb = self._blocked(A, B).reshape(E, N, N)
        rng_eff = cfg.r_comm * 10 ** (-cfg.block_db * nb / (10 * cfg.pathloss_exp))
        adj = (dij <= rng_eff) & mask[:, :, None] & mask[:, None, :] & ~np.eye(N, dtype=bool)[None]
        if cfg.packet_loss > 0:
            drop = self.rng.random((E, N, N)) < cfg.packet_loss
            drop = drop | drop.transpose(0, 2, 1)
            adj &= ~drop
        g = np.broadcast_to(np.array(cfg.ground_station, np.float32), pos.shape)
        dg = np.linalg.norm(pos - g, axis=-1)
        nbg = self._blocked(pos, np.ascontiguousarray(g))
        up = (dg <= cfg.r_ground * 10 ** (-cfg.block_db * nbg / (10 * cfg.pathloss_exp))) & mask
        if cfg.packet_loss > 0:
            up &= self.rng.random((E, N)) >= cfg.packet_loss
        reach = up.copy()
        for _ in range(N):
            reach = reach | (adj & reach[:, None, :]).any(-1)
        conn = reach & mask
        swarm = (conn | ~mask).all(1) & mask.any(1)
        msgs = adj.sum((1, 2)) + up.sum(1)
        return adj, dij.astype(np.float32), conn, swarm, msgs, dg

    def _update_comm(self):
        self.adj, self.dist, self.conn, _, _, self.dg = self._comm(self.pos, self.active)

    # ---------------------------------------------------------- observation
    def observe(self):
        cfg = self.cfg; E, N = self.E, self.N
        pos = self.pos
        gr = self.goal - pos; gd = np.linalg.norm(gr, axis=-1, keepdims=True)
        goal_f = np.concatenate([gr / np.maximum(gd, 1e-3), gd / cfg.world], -1)
        wp_f = self._wp_feat()
        velf = (self.vel + self.wind[:, None]) / cfg.vmax_h
        alt = pos[..., 2:3] / cfg.ceiling
        batt = 1.0 - self.energy[..., None] / cfg.battery_wh
        rays = self._rays(pos)
        # nearest neighbours (on-board sensing, not communication)
        d = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
        valid = self.active[:, None, :] & ~np.eye(N, dtype=bool)[None] & (d < cfg.neigh_range)
        d = np.where(valid, d, np.inf)
        k = cfg.neigh_k
        idx = np.argsort(d, axis=-1)[:, :, :k] if N > 1 else np.zeros((E, N, 0), int)
        neigh = np.zeros((E, N, k, 7), np.float32)
        if N > 1:
            kk = idx.shape[-1]
            ei = np.arange(E)[:, None, None]
            m = np.isfinite(np.take_along_axis(d, idx, -1))
            rp = (pos[ei, idx] - pos[:, :, None]) / cfg.neigh_range
            rv = (self.vel[ei, idx] - self.vel[:, :, None]) / cfg.vmax_h
            neigh[:, :, :kk] = np.concatenate([rp, rv, m[..., None]], -1) * m[..., None]
        deg = self.adj.sum(-1, keepdims=True) / max(1, N - 1)
        link = np.concatenate([self.conn[..., None].astype(np.float32),
                               self.dg[..., None] / cfg.r_ground, deg], -1)
        tf = np.broadcast_to((self.t / cfg.t_max)[:, None, None], (E, N, 1))
        obs = np.concatenate([goal_f, wp_f, velf, alt, batt, rays,
                              neigh.reshape(E, N, -1), link, tf], -1)
        return obs.astype(np.float32)

    def _wp_feat(self):
        wr = self.wp - self.pos
        wd = np.linalg.norm(wr, axis=-1, keepdims=True)
        v = wr / 12.0
        v = v / np.maximum(1.0, np.linalg.norm(v, axis=-1, keepdims=True))
        return np.concatenate([v, wd / self.cfg.world], -1)

    def patch_waypoint_obs(self, obs):
        obs[..., 4:8] = self._wp_feat()
        return obs

    def set_waypoints(self, ei, ni, wp):
        cfg = self.cfg
        wp = np.asarray(wp, np.float32).copy()
        wp[:, :2] = np.clip(wp[:, :2], -self.half + 1.5, self.half - 1.5)
        wp[:, 2] = np.clip(wp[:, 2], 1.5, cfg.ceiling - 1.5)
        self.wp[ei, ni] = wp
        self.wp_hit[ei, ni] = False

    def waypoint_from_action(self, ei, ni, a, dist=12.0):
        p = self.pos[ei, ni]; g = self.goal[ei, ni]
        tg = g - p; tn = np.linalg.norm(tg, axis=-1, keepdims=True)
        towards = p + tg * np.minimum(1.0, dist / np.maximum(tn, 1e-3))
        off = self.wp_actions[a] * (dist / 12.0)
        wp = np.where((a == 0)[:, None], towards, p + off)
        return wp

    def local_grid(self, ei, ni):
        """Ego-centred occupancy grid for the D3QN planner: (B,5,G,G) + vec (B,11)."""
        cfg = self.cfg; G, cell = self.GRID, self.CELL
        B = len(ei)
        p = self.pos[ei, ni]
        offs = (np.arange(G) - G // 2) * cell
        gx, gy = np.meshgrid(offs, offs, indexing='ij')
        L = len(self.ZOFF)
        pts = np.empty((B, L, G, G, 3), np.float32)
        pts[..., 0] = p[:, None, None, None, 0] + gx
        pts[..., 1] = p[:, None, None, None, 1] + gy
        pts[..., 2] = p[:, None, None, None, 2] + np.array(self.ZOFF, np.float32)[None, :, None, None]
        c = self.c[ei]; r = self.r[ei]; h = self.h[ei]
        dxy = np.linalg.norm(pts[..., None, :2] - c[:, None, None, None], axis=-1) \
            - r[:, None, None, None]
        occ = ((dxy < 1.0) & (pts[..., None, 2] < h[:, None, None, None] + 1.0)).any(-1)
        dd = np.linalg.norm(pts[..., None, :] - self.dp[ei][:, None, None, None], axis=-1) \
            - self.dr[ei][:, None, None, None]
        occ |= (dd < 1.0).any(-1)
        hw = self.half
        occ |= (np.abs(pts[..., 0]) > hw - 0.5) | (np.abs(pts[..., 1]) > hw - 0.5) | \
               (pts[..., 2] < 0.5) | (pts[..., 2] > cfg.ceiling - 0.5)
        grid = np.zeros((B, 5, G, G), np.float32)
        grid[:, :L] = occ
        # goal channel (goal projected onto the window border if outside)
        gr = self.goal[ei, ni] - p
        span = (G // 2) * cell
        sc = np.maximum(1.0, np.abs(gr[:, :2]).max(-1, keepdims=True) / span)
        gi = np.clip(np.round(gr[:, :2] / sc / cell).astype(int) + G // 2, 0, G - 1)
        grid[np.arange(B), 3, gi[:, 0], gi[:, 1]] = 1.0
        # other UAVs channel
        for j in range(self.N):
            rel = self.pos[ei, j] - p
            ok = self.active[ei, j] & (j != ni) & (np.abs(rel[:, :2]).max(-1) < span + cell / 2)
            if ok.any():
                ui = np.clip(np.round(rel[:, :2] / cell).astype(int) + G // 2, 0, G - 1)
                b = np.nonzero(ok)[0]
                grid[b, 4, ui[b, 0], ui[b, 1]] = 1.0
        gd = np.linalg.norm(gr, axis=-1, keepdims=True)
        vec = np.concatenate([gr / cfg.world, gd / cfg.world,
                              (self.vel[ei, ni] + self.wind[ei]) / cfg.vmax_h,
                              p[:, 2:3] / cfg.ceiling,
                              1.0 - self.energy[ei, ni][:, None] / cfg.battery_wh,
                              self.conn[ei, ni][:, None].astype(np.float32),
                              self.adj[ei, ni].sum(-1, keepdims=True) / max(1, self.N - 1)], -1)
        return grid, vec.astype(np.float32)

    # ----------------------------------------------------------------- step
    def step(self, act):
        cfg = self.cfg; E, N = self.E, self.N
        act = np.clip(np.asarray(act, np.float32), -1, 1)
        alive = self.active.copy()
        vh = act[..., :2] * cfg.vmax_h
        n = np.linalg.norm(vh, axis=-1, keepdims=True)
        vh = vh * np.minimum(1.0, cfg.vmax_h / np.maximum(n, 1e-6))
        vcmd = np.concatenate([vh, act[..., 2:3] * cfg.vmax_z], -1)
        omega = act[..., 3] * cfg.wmax
        self.vel = np.where(alive[..., None], self.vel + cfg.tau_v * (vcmd - self.vel), 0.0).astype(np.float32)
        th, dt = cfg.wind_theta, cfg.dt
        self.wind += (-th * self.wind * dt + self.wind_scale[:, None] * math.sqrt(dt)
                      * self.rng.normal(size=(E, 3))).astype(np.float32)
        self.wind[:, 2] *= 0.3
        gv = self.vel + self.wind[:, None]
        old = self.pos.copy()
        collided = np.zeros((E, N), bool)
        hw = self.half
        for frac in (0.5, 1.0):
            p = old + gv * dt * frac
            self.dp += self.dv * dt * 0.5
            for ax, lim in ((0, hw - 1), (1, hw - 1)):
                out = np.abs(self.dp[..., ax]) > lim
                self.dv[..., ax] = np.where(out, -self.dv[..., ax], self.dv[..., ax])
            out = (self.dp[..., 2] < 1.0) | (self.dp[..., 2] > cfg.ceiling - 1.0)
            self.dv[..., 2] = np.where(out, -self.dv[..., 2], self.dv[..., 2])
            ss, sd, sb = self._clearance(p)
            cmin = np.minimum(np.minimum(ss.min(-1), sd.min(-1)), sb)
            collided |= (cmin < cfg.uav_radius) & alive
        self.pos = np.where(alive[..., None], p, self.pos).astype(np.float32)
        dij = np.linalg.norm(self.pos[:, :, None] - self.pos[:, None], axis=-1)
        pair_ok = alive[:, :, None] & alive[:, None, :] & ~np.eye(N, dtype=bool)[None]
        dij = np.where(pair_ok, dij, np.inf)
        collided |= (dij < 2 * cfg.uav_radius).any(-1) & alive
        dg_prev = np.linalg.norm(old - self.goal, axis=-1)
        dg_now = np.linalg.norm(self.pos - self.goal, axis=-1)
        reached = (dg_now < cfg.goal_tol) & alive & ~collided
        # energy
        speed_h = np.linalg.norm(gv[..., :2], axis=-1)
        P = propulsion_power(speed_h, gv[..., 2], omega)
        self.energy += np.where(alive, P * dt / 3600.0, 0.0).astype(np.float32)
        # sub-goal progress (hierarchical shaping) relative to the current waypoint
        dwp_prev = np.linalg.norm(old - self.wp, axis=-1)
        dwp_now = np.linalg.norm(self.pos - self.wp, axis=-1)
        wp_in = (dwp_now <= cfg.delta_sg) & alive
        # A waypoint that sits on the goal earns no sub-goal reward (reaching the goal is
        # rewarded by r_goal); without this, hovering near the goal re-triggered it.
        wp_is_goal = np.linalg.norm(self.wp - self.goal, axis=-1) < cfg.delta_sg
        wp_new_hit = wp_in & ~self.wp_hit & ~wp_is_goal
        self.wp_hit |= wp_in
        # communication on the post-move configuration
        _, _, conn, swarm, msgs, _ = self._comm(self.pos, alive)
        # ---- reward, Eq. (2)
        w1, w2, w3, w4, w5 = cfg.w
        r_prog = (dg_prev - dg_now) / (cfg.vmax_h * dt)
        cmin = np.minimum(np.minimum(ss.min(-1), sd.min(-1)), sb)
        r_safe = -np.clip(1.0 - cmin / cfg.d_warn, 0.0, 1.0)
        spd2 = (gv ** 2).sum(-1)
        r_energy = -cfg.c_e * (spd2 + cfg.k_rot * omega ** 2)                      # Eq. (11)
        r_comm = conn.astype(np.float32) - 1.0
        pen = np.clip((cfg.d_safe - ss) / cfg.d_safe, 0, 1).sum(-1) + \
            np.clip((cfg.d_safe - sd) / cfg.d_safe, 0, 1).sum(-1) + \
            np.clip((cfg.d_safe - (dij - 2 * cfg.uav_radius)) / cfg.d_safe, 0, 1).sum(-1)
        r_col = -cfg.C_col * pen                                                   # Eq. (12)
        rew = w1 * r_prog + w2 * r_safe + w3 * r_energy + w4 * r_comm + w5 * r_col
        rew = rew + cfg.r_goal * reached + cfg.r_crash * collided
        rew = np.where(alive, rew, 0.0).astype(np.float32)
        done = alive & (collided | reached)
        self.active = alive & ~done
        live_env = ~self.finished
        self.t += live_env
        timeout = (self.t >= cfg.t_max) & live_env
        done |= self.active & timeout[:, None]
        self.active &= ~timeout[:, None]
        env_done = (~self.active.any(1)) & live_env
        # ---- episode statistics
        any_alive = alive.any(1)
        info = dict(wp_progress=((dwp_prev - dwp_now) / (cfg.vmax_h * dt)).astype(np.float32),
                    wp_reached=wp_new_hit, wp_in=wp_in, collided=collided, reached=reached,
                    episodes=[], reset_mask=np.zeros(E, bool))
        for e in np.nonzero(any_alive)[0]:
            ep = self._ep[e]
            ep['steps'] += 1
            ep['conn_steps'] += int(swarm[e])
            ep['conn_uav_steps'] += int((conn[e] & alive[e]).sum())
            ep['uav_steps'] += int(alive[e].sum())
            ep['collisions'] += int(collided[e].sum())
            ep['msgs'] += int(msgs[e])
            ep['path'] += np.linalg.norm(self.pos[e] - old[e], axis=-1) * alive[e]
            ep['crash'] |= collided[e]
            ep['success'] |= reached[e]
            newly = (reached[e] | collided[e])
            ep['t_finish'] = np.where(newly & (ep['t_finish'] < 0), self.t[e], ep['t_finish'])
        for e in np.nonzero(env_done)[0]:
            ep = self._ep[e]
            ep['energy'] = self.energy[e].astype(float).copy()
            ep['n_uav'] = N
            info['episodes'].append(ep)
            self.episodes_done[e] += 1
            if self.quota is not None and self.episodes_done[e] >= self.quota:
                self.finished[e] = True
                self.active[e] = False
            else:
                self._reset_env(e)
                info['reset_mask'][e] = True
        self._update_comm()
        self.obs = self.observe()
        return self.obs, rew, done, alive, env_done, info

    @property
    def all_finished(self):
        return bool(self.finished.all())


def summarize_episodes(eps, dt=0.5):
    """Metrics over a list of finished episodes (each holds N UAV missions).

    MSR        : % of UAV missions that reach the goal in time without collision (Eq. 17).
    CAR        : Eq. (18): % of UAV time steps with no collision.
    CAR_mission: % of UAV missions with no collision at all.
    CLMR       : % of time steps in which EVERY flying UAV has a (multi-hop) link path to
                 the ground station above the SNR threshold (N = 1: the uplink).
    CLMR_uav   : % of flying-UAV time steps in which that UAV has such a link path.
    Energy     : Wh per successful mission.  Time: s per successful mission.
    """
    succ = np.concatenate([e['success'] for e in eps]).astype(float)
    crash = np.concatenate([e['crash'] for e in eps]).astype(float)
    energy = np.concatenate([e['energy'] for e in eps])
    tfin = np.concatenate([e['t_finish'] for e in eps]).astype(float)
    path = np.concatenate([e['path'] for e in eps]); straight = np.concatenate([e['straight'] for e in eps])
    steps = sum(e['steps'] for e in eps); conn = sum(e['conn_steps'] for e in eps)
    conn_u = sum(e['conn_uav_steps'] for e in eps)
    uav_steps = sum(e['uav_steps'] for e in eps); coll = sum(e['collisions'] for e in eps)
    msgs = sum(e['msgs'] for e in eps)
    swarm = np.array([e['success'].all() for e in eps], float)
    s = succ > 0
    return dict(MSR=100 * succ.mean(), CAR=100 * (1 - coll / max(1, uav_steps)),
                CAR_mission=100 * (1 - crash.mean()), CLMR=100 * conn / max(1, steps),
                CLMR_uav=100 * conn_u / max(1, uav_steps),
                Energy_Wh=float(energy[s].mean()) if s.any() else float('nan'),
                Time_s=float((tfin[s] * dt).mean()) if s.any() else float('nan'),
                PathRatio=float((path[s] / np.maximum(straight[s], 1e-3)).mean()) if s.any() else float('nan'),
                SwarmSR=100 * swarm.mean(), CommLoad=msgs / max(1, steps),
                n_episodes=len(eps), n_missions=len(succ))


def safety_filter(env, obs, act, d_shield=4.0, d_stop=1.0, d_shield_uav=3.0):
    """On-board velocity safety filter (shield) applied to a 4-DoF command before execution.

    For every range ray that sees a surface closer than d_shield, the commanded velocity
    component towards that surface is capped so that it falls linearly to zero at d_stop
    (clearance in metres). The same is done for the nearest sensed UAVs closer than
    d_shield_uav. It uses only the UAV's own observation (rays and sensed neighbours).
    THE PAPER MUST DESCRIBE THIS FILTER: it is part of the PathGuard-Net pipeline here."""
    cfg = env.cfg
    a = np.clip(np.asarray(act, np.float32), -1, 1).copy()
    scale = np.array([cfg.vmax_h, cfg.vmax_h, cfg.vmax_z], np.float32)
    v = a[..., :3] * scale
    r0 = 13
    rays = obs[..., r0:r0 + env.R] * cfg.ray_range                     # metres to the nearest surface
    cap = cfg.vmax_h * np.clip((rays - d_stop) / (d_shield - d_stop), 0.0, 1.0)
    order = np.argsort(rays, axis=-1)
    for j in range(env.R):
        idx = order[..., j]
        d = env.ray_dirs[idx]                                           # (E,N,3)
        lim = np.take_along_axis(cap, idx[..., None], -1)[..., 0]
        p = (v * d).sum(-1)
        excess = np.maximum(p - lim, 0.0)
        v = v - d * excess[..., None]
    k = cfg.neigh_k
    nb = obs[..., r0 + env.R:r0 + env.R + 7 * k].reshape(*obs.shape[:-1], k, 7)
    for j in range(k):
        rel = nb[..., j, :3] * cfg.neigh_range
        m = nb[..., j, 6] > 0.5
        dist = np.linalg.norm(rel, axis=-1)
        d = rel / np.maximum(dist, 1e-6)[..., None]
        gap = dist - 2 * cfg.uav_radius
        lim = cfg.vmax_h * np.clip((gap - d_stop) / (d_shield_uav - d_stop), 0.0, 1.0)
        p = (v * d).sum(-1)
        excess = np.where(m, np.maximum(p - lim, 0.0), 0.0)
        v = v - d * excess[..., None]
    a[..., :3] = np.clip(v / scale, -1, 1)
    return a


# =============================================================================
# PART 2 - Learning agents: PathGuard-Net and the seven baselines
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class HP:
    total_steps: int = 400_000     # environment steps (one step = one env, all its UAVs)
    n_envs: int = 16
    gamma: float = 0.99
    # ---- PPO (local controller, PPO-Flat, A*-DRL)
    rollout: int = 128
    ppo_epochs: int = 4
    ppo_minibatches: int = 4
    clip: float = 0.2
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    lr: float = 3e-4
    lr_final_frac: float = 0.1
    max_grad_norm: float = 0.5
    lstm_hidden: int = 256
    enc_dim: int = 128
    # ---- GACM
    gat_heads: int = 4
    gat_dim: int = 64
    # ---- hierarchy
    T_g: int = 10
    waypoint_dist: float = 12.0
    w_wp: float = 0.35             # weight of sub-goal progress in the local reward
    V_global: float = 1.0          # sub-goal achievement reward, Eq. (10)
    # ---- D3QN global planner
    d3qn_lr: float = 1e-4
    d3qn_buffer: int = 100_000
    d3qn_batch: int = 128
    d3qn_target_sync: int = 500    # hard copy theta^- <- theta every 500 updates
    d3qn_learn_start: int = 2_000
    d3qn_updates: int = 1
    d3qn_train_freq: int = 4       # update the planner every 4 vectorised env steps
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_frac: float = 0.3
    d3qn_sg_bonus: bool = False    # add r_sg (Eq. 10) to the planner's own target
    d3qn_reward_scale: float = 0.1
    d3qn_mask: bool = True         # only waypoints with a clear straight path can be chosen
    # ---- off-policy baselines (DQN, DDPG, TD3, SAC)
    off_lr: float = 3e-4
    dqn_lr: float = 1e-4
    off_buffer: int = 300_000
    off_batch: int = 256
    tau: float = 0.005
    off_utd: int = 4
    learning_starts: int = 10_000
    expl_noise: float = 0.1
    dqn_target_sync: int = 500
    # ---- option-critic baseline
    n_options: int = 4
    oc_eps: float = 0.1
    oc_xi: float = 0.01
    # ---- curriculum (identical for every method)
    curriculum: bool = True
    curr_start: float = 0.25
    curr_frac: float = 0.5
    # ---- validation (model selection on a separate seed stream)
    eval_every: int = 50_000
    eval_episodes: int = 30


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def curriculum(hp, steps):
    if not hp.curriculum:
        return 1.0
    return float(min(1.0, hp.curr_start + (1 - hp.curr_start) * steps / max(1, hp.curr_frac * hp.total_steps)))


def linear(start, end, frac_done, horizon):
    return end + (start - end) * max(0.0, 1.0 - frac_done / max(horizon, 1e-8))


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, np.float64)
        if x.shape[0] == 0:
            return
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        m2 = self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def norm(self, x, clip=10.0):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip).astype(np.float32)

    def copy(self):
        return copy.deepcopy(self)


def T(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=DEVICE)


def mlp(i, hidden, o=None, act=nn.Tanh):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    if o is not None:
        layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------
# GACM - Graph Attention Communication Module, Eqs. (7)-(9)
# ----------------------------------------------------------------------------
class GACM(nn.Module):
    def __init__(self, d_in, heads=4, d_head=64, use_dist=True, R=30.0):
        super().__init__()
        self.K, self.dh, self.use_dist, self.R = heads, d_head, use_dist, R
        self.Wq = nn.Linear(d_in, heads * d_head, bias=False)
        self.Wk = nn.Linear(d_in, heads * d_head, bias=False)
        self.Wv = nn.Linear(d_in, heads * d_head, bias=False)
        self.a = nn.Parameter(torch.randn(heads, 2 * d_head + (3 if use_dist else 0)) * 0.1)
        self.out_dim = heads * d_head

    def forward(self, h, adj, dist):
        """h (B,N,d); adj (B,N,N) bool, adj[b,i,j] = link i<->j; dist (B,N,N) m."""
        B, N, _ = h.shape
        K, dh = self.K, self.dh
        q = self.Wq(h).view(B, N, K, dh)
        k = self.Wk(h).view(B, N, K, dh)
        v = self.Wv(h).view(B, N, K, dh)
        e = (q * self.a[:, :dh]).sum(-1)[:, :, None, :] + (k * self.a[:, dh:2 * dh]).sum(-1)[:, None, :, :]
        if self.use_dist:
            dn = dist / self.R
            phi = torch.stack([torch.sin(dn), torch.cos(dn), dn], -1)                  # phi(d_ij)
            e = e + phi @ self.a[:, 2 * dh:].t()
        e = F.leaky_relu(e, 0.2)
        mask = adj | torch.eye(N, dtype=torch.bool, device=h.device)[None]           # self-loop
        e = e.masked_fill(~mask[..., None], -1e9)
        alpha = torch.softmax(e, dim=2)                                               # Eq. (7)
        out = torch.einsum('bijk,bjkd->bikd', alpha, v)
        return F.elu(out).reshape(B, N, K * dh)                                       # Eq. (8)


class LocalPolicy(nn.Module):
    """PPO actor-critic. Optional GACM + FiLM (Eq. 9) and LSTM core."""

    def __init__(self, obs_dim, spec, hp, R=30.0):
        super().__init__()
        self.use_gacm = spec.get('gacm', False)
        self.use_film = spec.get('film', True)
        self.use_lstm = spec.get('lstm', False)
        self.H = spec.get('lstm_hidden', hp.lstm_hidden)
        self.enc = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, hp.enc_dim), nn.Tanh())
        feat = hp.enc_dim
        if self.use_gacm:
            self.gacm = GACM(hp.enc_dim, spec.get('heads', hp.gat_heads), hp.gat_dim,
                             spec.get('dist_enc', True), R)
            g = self.gacm.out_dim
            if self.use_film:
                self.f_gamma = nn.Linear(g, hp.enc_dim)
                self.f_beta = nn.Linear(g, hp.enc_dim)
                for m in (self.f_gamma, self.f_beta):
                    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
            else:
                feat += g
        core_in = feat + 4
        if self.use_lstm:
            self.core = nn.LSTMCell(core_in, self.H)
            out = self.H
        else:
            self.core = mlp(core_in, [256, 256])
            out = 256
        self.pi = nn.Linear(out, 4)
        nn.init.orthogonal_(self.pi.weight, 0.01); nn.init.zeros_(self.pi.bias)
        self.v = nn.Linear(out, 1)
        self.log_std = nn.Parameter(torch.full((4,), -0.5))

    def features(self, obs, adj, dist):
        f = self.enc(obs)
        if self.use_gacm:
            h = self.gacm(f, adj, dist)
            if self.use_film:
                f = f * (1.0 + self.f_gamma(h)) + self.f_beta(h)                     # FiLM, Eq. (9)
            else:
                f = torch.cat([f, h], -1)
        return torch.cat([f, obs[..., 4:8]], -1)                                      # + waypoint g_i

    def step(self, obs, adj, dist, hc):
        B, N, _ = obs.shape
        x = self.features(obs, adj, dist)
        if self.use_lstm:
            h, c = self.core(x.reshape(B * N, -1), (hc[0].reshape(B * N, -1), hc[1].reshape(B * N, -1)))
            out = h.view(B, N, -1)
            hc = (out, c.view(B, N, -1))
        else:
            out = self.core(x)
        return self.pi(out), self.v(out).squeeze(-1), hc


# ----------------------------------------------------------------------------
# Global planners (waypoint sources)
# ----------------------------------------------------------------------------
class PlannerBase:
    def __init__(self, env, hp):
        self.hp = hp
        self.timer = np.zeros((env.E, env.N), np.int64)

    def need_mask(self, env, reset_mask, info):
        m = self.timer <= 0
        if reset_mask is not None:
            m = m | reset_mask[:, None]
        if info is not None:
            m = m | info['wp_reached']
        return m & env.active

    def before_step(self, env, obs, reset_mask, info, explore=False, progress=1.0):
        return obs

    def after_step(self, env, r, done, alive, info):
        pass


class GoalPlanner(PlannerBase):
    """Flat methods: the 'waypoint' is the goal itself (set by the env)."""
    pass


def astar_path(env, e, start, goal, cell=2.0, inflate=1.2):
    G = int(round(env.cfg.world / cell))
    hw = env.half
    cen = -hw + cell * (np.arange(G) + 0.5)
    X, Y = np.meshgrid(cen, cen, indexing='ij')
    zmin = min(start[2], goal[2])
    blocked = np.zeros((G, G), bool)
    for m in range(env.M):
        if env.r[e, m] > 0.05 and env.h[e, m] > zmin - 1.0:
            blocked |= (X - env.c[e, m, 0]) ** 2 + (Y - env.c[e, m, 1]) ** 2 < (env.r[e, m] + inflate) ** 2
    idx = lambda p: (int(np.clip((p[0] + hw) // cell, 0, G - 1)), int(np.clip((p[1] + hw) // cell, 0, G - 1)))
    s, g = idx(start), idx(goal)
    blocked[s] = blocked[g] = False
    nb = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    hfun = lambda a: max(abs(a[0] - g[0]), abs(a[1] - g[1])) + 0.414 * min(abs(a[0] - g[0]), abs(a[1] - g[1]))
    openh = [(hfun(s), 0.0, s)]
    came, cost = {s: None}, {s: 0.0}
    found = False
    while openh:
        _, cs, cur = heapq.heappop(openh)
        if cur == g:
            found = True; break
        if cs > cost[cur]:
            continue
        for dx, dy, w in nb:
            n = (cur[0] + dx, cur[1] + dy)
            if not (0 <= n[0] < G and 0 <= n[1] < G) or blocked[n]:
                continue
            if dx and dy and (blocked[cur[0] + dx, cur[1]] or blocked[cur[0], cur[1] + dy]):
                continue
            nc = cs + w
            if nc < cost.get(n, 1e18):
                cost[n] = nc; came[n] = cur
                heapq.heappush(openh, (nc + hfun(n), nc, n))
    if not found:
        pts = np.stack([start, goal])
    else:
        cells = []
        c = g
        while c is not None:
            cells.append(c); c = came[c]
        cells = cells[::-1]
        xy = np.array([[cen[a], cen[b]] for a, b in cells], np.float32)
        xy[0] = start[:2]; xy[-1] = goal[:2]
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        z = start[2] + (goal[2] - start[2]) * seg / max(seg[-1], 1e-6)
        pts = np.concatenate([xy, z[:, None]], 1)
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return pts.astype(np.float32), cum


class AStarPlanner(PlannerBase):
    """A*-DRL: A* on the known static map, DRL controller follows the path."""

    def __init__(self, env, hp, **kw):
        super().__init__(env, hp)
        self.paths = [[None] * env.N for _ in range(env.E)]
        for e in range(env.E):
            self._plan_env(env, e)

    def _plan_env(self, env, e):
        for n in range(env.N):
            self.paths[e][n] = astar_path(env, e, env.pos[e, n].copy(), env.goal[e, n].copy())

    def before_step(self, env, obs, reset_mask, info, explore=False, progress=1.0):
        if reset_mask is not None and info is not None:
            for e in np.nonzero(reset_mask)[0]:
                self._plan_env(env, e)
        need = self.need_mask(env, reset_mask, info)
        if need.any():
            ei, ni = np.nonzero(need)
            wps = []
            for e, n in zip(ei, ni):
                pts, cum = self.paths[e][n]
                k = int(np.argmin(np.linalg.norm(pts - env.pos[e, n], axis=1)))
                tgt = cum[k] + self.hp.waypoint_dist
                j = int(np.searchsorted(cum, tgt))
                wps.append(pts[min(j, len(pts) - 1)])
            env.set_waypoints(ei, ni, np.stack(wps))
            self.timer[ei, ni] = self.hp.T_g
            obs = env.patch_waypoint_obs(obs)
        self.timer -= 1
        return obs


class D3QNNet(nn.Module):
    """Dueling double-DQN: 3 conv layers (32/64/128) + V and A streams (512)."""

    def __init__(self, n_act, vec_dim=11, hidden=512):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(5, 32, 3, 1, 1), nn.ReLU(),
                                  nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.Flatten())
        self.vec = nn.Sequential(nn.Linear(vec_dim, 64), nn.ReLU())
        z = 128 * 4 * 4 + 64
        self.V = nn.Sequential(nn.Linear(z, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.A = nn.Sequential(nn.Linear(z, hidden), nn.ReLU(), nn.Linear(hidden, n_act))

    def forward(self, g, v):
        z = torch.cat([self.conv(g), self.vec(v)], -1)
        a = self.A(z)
        return self.V(z) + a - a.mean(-1, keepdim=True)                                # Eq. (3)


class D3QNPlanner(PlannerBase):
    """D3QN global planner with semi-MDP high-level transitions
    (s_t, g, R_g = sum_k gamma^k r_{t+k}, s_{t+k}, gamma^k). The planner optimises the
    mission reward; the sub-goal reward r_sg (Eq. 10) goes to the local controller.
    Only waypoints with a clear straight path can be chosen (d3qn_mask)."""

    def __init__(self, env, hp, q=None, learn=False, seed=0):
        super().__init__(env, hp)
        self.nA = len(env.wp_actions)
        self.q = q if q is not None else D3QNNet(self.nA).to(DEVICE)
        self.learn = learn
        self.rng = np.random.default_rng(seed + 977)
        E, N = env.E, env.N
        G = env.GRID
        self.n_dec = 0; self.n_goal = 0; self.n_calls = 0
        if learn:
            self.qt = copy.deepcopy(self.q)
            for p in self.qt.parameters():
                p.requires_grad_(False)
            self.opt = torch.optim.Adam(self.q.parameters(), lr=hp.d3qn_lr)
            cap = hp.d3qn_buffer
            self.b_g = np.zeros((cap, 5, G, G), np.uint8); self.b_v = np.zeros((cap, 11), np.float32)
            self.b_g2 = np.zeros((cap, 5, G, G), np.uint8); self.b_v2 = np.zeros((cap, 11), np.float32)
            self.b_a = np.zeros(cap, np.int64); self.b_r = np.zeros(cap, np.float32)
            self.b_d = np.zeros(cap, np.float32); self.b_k = np.zeros(cap, np.float32)
            self.b_m2 = np.ones((cap, self.nA), bool)
            self.ptr = 0; self.size = 0; self.n_grad = 0
            self.pend = np.zeros((E, N), bool)
            self.pg = np.zeros((E, N, 5, G, G), np.uint8); self.pv = np.zeros((E, N, 11), np.float32)
            self.pa = np.zeros((E, N), np.int64); self.pR = np.zeros((E, N), np.float32)
            self.pk = np.zeros((E, N), np.int64)
            self.last_loss = float('nan')

    def feasible(self, env, ei, ni):
        p = env.pos[ei, ni]                                              # B,3
        B, nA = len(ei), self.nA
        a = np.tile(np.arange(nA), (B, 1))
        wp = env.waypoint_from_action(np.repeat(ei, nA), np.repeat(ni, nA), a.reshape(-1),
                                      self.hp.waypoint_dist).reshape(B, nA, 3)
        hw = env.half
        ok = (np.abs(wp[..., 0]) < hw - 1.5) & (np.abs(wp[..., 1]) < hw - 1.5) & \
             (wp[..., 2] > 1.5) & (wp[..., 2] < env.cfg.ceiling - 1.5)
        c, r, h = env.c[ei], env.r[ei], env.h[ei]
        A_, AB = p[:, None, :2], wp[..., :2] - p[:, None, :2]
        t = np.clip(((c[:, None] - A_[:, :, None]) * AB[:, :, None]).sum(-1) /
                    ((AB ** 2).sum(-1, keepdims=True) + 1e-6), 0, 1)
        cl = A_[:, :, None] + t[..., None] * AB[:, :, None]
        dd = np.linalg.norm(c[:, None] - cl, axis=-1)
        zc = p[:, None, None, 2] + t * (wp[..., None, 2] - p[:, None, None, 2])
        blocked = ((dd < r[:, None] + 1.0) & (zc < h[:, None] + 1.0)).any(-1)
        ok &= ~blocked
        ok[~ok.any(1)] = True
        return ok

    def _push(self, g, v, a, R, g2, v2, d, k, m2=None):
        n = len(a)
        idx = (self.ptr + np.arange(n)) % len(self.b_a)
        self.b_g[idx] = g; self.b_v[idx] = v; self.b_a[idx] = a; self.b_r[idx] = R
        self.b_g2[idx] = g2; self.b_v2[idx] = v2; self.b_d[idx] = d; self.b_k[idx] = k
        self.b_m2[idx] = True if m2 is None else m2
        self.ptr = (self.ptr + n) % len(self.b_a)
        self.size = min(self.size + n, len(self.b_a))

    def before_step(self, env, obs, reset_mask, info, explore=False, progress=1.0):
        hp = self.hp
        need = self.need_mask(env, reset_mask, info)
        if need.any():
            ei, ni = np.nonzero(need)
            g, v = env.local_grid(ei, ni)
            fm = self.feasible(env, ei, ni) if hp.d3qn_mask else np.ones((len(ei), self.nA), bool)
            if self.learn:
                pm = self.pend[ei, ni]
                if pm.any():
                    e2, n2 = ei[pm], ni[pm]
                    k = self.pk[e2, n2]
                    bonus = hp.V_global * env.wp_hit[e2, n2] * hp.gamma ** k * hp.d3qn_sg_bonus
                    self._push(self.pg[e2, n2], self.pv[e2, n2], self.pa[e2, n2],
                               (self.pR[e2, n2] + bonus) * hp.d3qn_reward_scale, g[pm], v[pm], 0.0, hp.gamma ** k,
                               fm[pm])
            with torch.no_grad():
                a = self.q(T(g), T(v)).masked_fill(~T(fm, torch.bool), -1e9).argmax(-1).cpu().numpy()
            if explore:
                eps = linear(hp.eps_start, hp.eps_end, progress, hp.eps_frac)
                rnd = np.nonzero(self.rng.random(len(a)) < eps)[0]
                for b in rnd:
                    a[b] = self.rng.choice(np.nonzero(fm[b])[0])
            wp = env.waypoint_from_action(ei, ni, a, hp.waypoint_dist)
            env.set_waypoints(ei, ni, wp)
            self.timer[ei, ni] = hp.T_g
            self.n_dec += len(a)
            self.n_goal += int((a == 0).sum())
            if self.learn:
                self.pend[ei, ni] = True
                self.pg[ei, ni] = g; self.pv[ei, ni] = v; self.pa[ei, ni] = a
                self.pR[ei, ni] = 0.0; self.pk[ei, ni] = 0
            obs = env.patch_waypoint_obs(obs)
        self.timer -= 1
        return obs

    def after_step(self, env, r, done, alive, info):
        if not self.learn:
            return
        hp = self.hp
        m = alive & self.pend
        self.pR[m] += (hp.gamma ** self.pk[m]) * r[m]
        self.pk[m] += 1
        term = done & self.pend
        if term.any():
            e2, n2 = np.nonzero(term)
            k = self.pk[e2, n2]
            bonus = hp.V_global * info['wp_in'][e2, n2] * hp.gamma ** k * hp.d3qn_sg_bonus
            self._push(self.pg[e2, n2], self.pv[e2, n2], self.pa[e2, n2],
                       (self.pR[e2, n2] + bonus) * hp.d3qn_reward_scale,
                       np.zeros_like(self.pg[e2, n2]), np.zeros_like(self.pv[e2, n2]), 1.0, hp.gamma ** k)
            self.pend[e2, n2] = False
        self.n_calls += 1
        if self.size >= hp.d3qn_learn_start and self.n_calls % hp.d3qn_train_freq == 0:
            for _ in range(hp.d3qn_updates):
                self._update()

    def _update(self):
        hp = self.hp
        idx = np.random.randint(0, self.size, hp.d3qn_batch)
        g, v, a = T(self.b_g[idx]), T(self.b_v[idx]), T(self.b_a[idx], torch.long)
        r, g2, v2 = T(self.b_r[idx]), T(self.b_g2[idx]), T(self.b_v2[idx])
        d, k = T(self.b_d[idx]), T(self.b_k[idx])
        m2 = T(self.b_m2[idx], torch.bool)
        with torch.no_grad():
            a2 = self.q(g2, v2).masked_fill(~m2, -1e9).argmax(-1, keepdim=True)          # online selects
            y = r + k * (1 - d) * self.qt(g2, v2).gather(1, a2).squeeze(1)              # target evaluates, Eq. (4)
        qsa = self.q(g, v).gather(1, a[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(qsa, y)
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.n_grad += 1
        self.last_loss = float(loss.detach())
        if self.n_grad % hp.d3qn_target_sync == 0:
            self.qt.load_state_dict(self.q.state_dict())                                  # hard sync


def make_planner(kind, env, hp, learn=False, seed=0, q=None):
    if kind == 'goal':
        return GoalPlanner(env, hp)
    if kind == 'astar':
        return AStarPlanner(env, hp)
    if kind == 'd3qn':
        return D3QNPlanner(env, hp, q=q, learn=learn, seed=seed)
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Generic evaluation
# ----------------------------------------------------------------------------
def evaluate(ctrl, env_cfg, n_episodes, seed, max_envs=25):
    n_envs = min(max_envs, n_episodes)
    while n_episodes % n_envs:
        n_envs -= 1
    env = VecUAVEnv(env_cfg, n_envs, seed, episodes_per_env=n_episodes // n_envs)
    ctrl.reset(env)
    obs = env.obs
    reset_mask = np.ones(env.E, bool)
    info = None
    eps = []
    while not env.all_finished:
        a = ctrl.act(env, obs, reset_mask, info)
        obs, r, d, al, ed, info = env.step(a)
        eps += info['episodes']
        reset_mask = info['reset_mask']
    return summarize_episodes(eps, env_cfg.dt)


class HPPOController:
    def __init__(self, spec, hp, obs_dim, net_state, q_state, obs_rms, R=30.0):
        self.spec, self.hp, self.obs_rms = spec, hp, obs_rms
        self.net = LocalPolicy(obs_dim, spec, hp, R).to(DEVICE)
        self.net.load_state_dict(net_state); self.net.eval()
        self.q = None
        if spec['waypoints'] == 'd3qn':
            self.q = D3QNNet(33).to(DEVICE); self.q.load_state_dict(q_state); self.q.eval()

    def reset(self, env):
        H = self.net.H
        self.hc = (torch.zeros(env.E, env.N, H, device=DEVICE), torch.zeros(env.E, env.N, H, device=DEVICE))
        self.planner = make_planner(self.spec['waypoints'], env, self.hp, learn=False, q=self.q)

    @torch.no_grad()
    def act(self, env, obs, reset_mask, info):
        if reset_mask is not None and reset_mask.any():
            rm = T(reset_mask, torch.bool)
            self.hc[0][rm] = 0; self.hc[1][rm] = 0
        obs = self.planner.before_step(env, obs, reset_mask, info, explore=False)
        mean, _, self.hc = self.net.step(T(self.obs_rms.norm(obs)), T(env.adj, torch.bool), T(env.dist), self.hc)
        a = np.clip(mean.cpu().numpy(), -1, 1)
        return safety_filter(env, obs, a) if self.spec.get('shield') else a


VAL_SEED_OFFSET = 500_000      # validation start-goal pairs (model selection)


def _maybe_eval(steps, next_eval, hp, make_ctrl, env_cfg, seed, hist, best, logger, name, extra=''):
    if steps < next_eval:
        return next_eval, best
    ctrl, snap = make_ctrl()
    res = evaluate(ctrl, env_cfg, hp.eval_episodes, seed + VAL_SEED_OFFSET)
    hist.append(dict(steps=steps, val_MSR=res['MSR'], val_CAR=res['CAR'], val_CLMR=res['CLMR']))
    score = res['MSR'] + 0.01 * res['CLMR']
    if score > best[0]:
        best = (score, snap)
    logger(f"  [{name} seed {seed}] {steps:>9,d} steps | val MSR {res['MSR']:5.1f}  CAR {res['CAR']:5.1f}  "
           f"CLMR {res['CLMR']:5.1f} {extra}")
    while next_eval <= steps:
        next_eval += hp.eval_every
    return next_eval, best


# ----------------------------------------------------------------------------
# Hierarchical / flat PPO trainer (PathGuard-Net, its ablations, PPO-Flat, A*-DRL)
# ----------------------------------------------------------------------------
def train_hppo(name, spec, env_cfg, hp, seed, logger=print):
    seed_all(seed)
    E = hp.n_envs
    env = VecUAVEnv(replace(env_cfg, difficulty=curriculum(hp, 0)), E, seed)
    N, Dm = env.N, env.obs_dim
    hp = replace(hp, T_g=spec.get('T_g', hp.T_g), clip=spec.get('clip', hp.clip))
    net = LocalPolicy(Dm, spec, hp, env_cfg.r_comm).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=hp.lr, eps=1e-5)
    planner = make_planner(spec['waypoints'], env, hp, learn=True, seed=seed)
    obs_rms, ret_rms = RunningMeanStd((Dm,)), RunningMeanStd(())
    ret_acc = np.zeros((E, N))
    H = net.H
    hx = torch.zeros(E, N, H, device=DEVICE); cx = torch.zeros(E, N, H, device=DEVICE)
    L = hp.rollout
    n_iters = max(1, hp.total_steps // (L * E))
    obs, reset_mask, info = env.obs, np.ones(E, bool), None
    steps, hist, best, next_eval = 0, [], (-1e9, None), hp.eval_every
    hier = spec.get('hier_reward', False)

    def snapshot():
        snap = dict(net=copy.deepcopy(net.state_dict()), rms=obs_rms.copy(),
                    q=copy.deepcopy(planner.q.state_dict()) if spec['waypoints'] == 'd3qn' else None)
        return HPPOController(spec, hp, Dm, snap['net'], snap['q'], snap['rms'], env_cfg.r_comm), snap

    t0 = time.time()
    for it in range(n_iters):
        frac = it / n_iters
        for gparam in opt.param_groups:
            gparam['lr'] = hp.lr * (1 - (1 - hp.lr_final_frac) * frac)
        B_obs = np.zeros((L, E, N, Dm), np.float32); B_adj = np.zeros((L, E, N, N), bool)
        B_dist = np.zeros((L, E, N, N), np.float32); B_act = np.zeros((L, E, N, 4), np.float32)
        B_logp = np.zeros((L, E, N), np.float32); B_val = np.zeros((L, E, N), np.float32)
        B_rew = np.zeros((L, E, N), np.float32); B_done = np.zeros((L, E, N), np.float32)
        B_valid = np.zeros((L, E, N), np.float32); B_start = np.zeros((L, E), np.float32)
        h0, c0 = hx.clone(), cx.clone()
        net.eval()
        for t in range(L):
            env.difficulty = curriculum(hp, steps)
            if reset_mask.any():
                rm = T(reset_mask, torch.bool); hx[rm] = 0; cx[rm] = 0
            obs = planner.before_step(env, obs, reset_mask, info, explore=True, progress=steps / hp.total_steps)
            obs_rms.update(obs[env.active])
            on = obs_rms.norm(obs)
            with torch.no_grad():
                mean, val, (hx, cx) = net.step(T(on), T(env.adj, torch.bool), T(env.dist), (hx, cx))
                std = net.log_std.exp()
                a = mean + std * torch.randn_like(mean)
                logp = torch.distributions.Normal(mean, std).log_prob(a).sum(-1)
            B_obs[t] = on; B_adj[t] = env.adj; B_dist[t] = env.dist; B_start[t] = reset_mask
            B_act[t] = a.cpu().numpy(); B_logp[t] = logp.cpu().numpy(); B_val[t] = val.cpu().numpy()
            exec_a = safety_filter(env, obs, B_act[t]) if spec.get('shield') else B_act[t]
            obs, r, done, alive, env_done, info = env.step(exec_a)
            lr_ = r.copy()
            if hier:   # hierarchical reward: waypoint progress + sub-goal achievement r_sg, Eq. (10)
                lr_ += (hp.w_wp * info['wp_progress'] + hp.V_global * info['wp_reached']) * alive
            planner.after_step(env, r, done, alive, info)
            ret_acc = ret_acc * hp.gamma + lr_
            ret_rms.update(ret_acc[alive])
            ret_acc[done | ~alive] = 0.0
            B_rew[t] = np.clip(lr_ / math.sqrt(ret_rms.var + 1e-8), -10, 10)
            B_done[t] = (done | ~alive); B_valid[t] = alive
            reset_mask = info['reset_mask']
            steps += E
        with torch.no_grad():
            hb, cb = hx.clone(), cx.clone()
            if reset_mask.any():
                rm = T(reset_mask, torch.bool); hb[rm] = 0; cb[rm] = 0
            _, last_v, _ = net.step(T(obs_rms.norm(obs)), T(env.adj, torch.bool), T(env.dist), (hb, cb))
            last_v = last_v.cpu().numpy()
        adv = np.zeros_like(B_rew); last = 0.0
        for t in reversed(range(L)):
            nv = last_v if t == L - 1 else B_val[t + 1]
            nt = 1.0 - B_done[t]
            delta = B_rew[t] + hp.gamma * nv * nt - B_val[t]
            last = delta + hp.gamma * hp.gae_lambda * nt * last
            adv[t] = last
        ret = adv + B_val
        net.train()
        ppo_update(net, opt, hp, B_obs, B_adj, B_dist, B_act, B_logp, adv, ret, B_valid, B_start, h0, c0)
        extra = ''
        if spec['waypoints'] == 'd3qn':
            extra = (f"| eps {linear(hp.eps_start, hp.eps_end, steps / hp.total_steps, hp.eps_frac):.2f} "
                     f"| towards-goal {planner.n_goal / max(1, planner.n_dec):.2f} ")
            planner.n_goal = planner.n_dec = 0
        extra += f"| {steps / max(1e-6, time.time() - t0):,.0f} steps/s"
        next_eval, best = _maybe_eval(steps, next_eval, hp, snapshot, env_cfg, seed, hist, best, logger, name, extra)
    if best[1] is None or not hist or hist[-1]['steps'] != steps:
        next_eval, best = _maybe_eval(steps, steps, hp, snapshot, env_cfg, seed, hist, best, logger, name)
    snap = best[1]
    ctrl = HPPOController(spec, hp, Dm, snap['net'], snap['q'], snap['rms'], env_cfg.r_comm)
    return ctrl, hist, snap


def ppo_update(net, opt, hp, B_obs, B_adj, B_dist, B_act, B_logp, adv, ret, B_valid, B_start, h0, c0):
    L, E, N, Dm = B_obs.shape
    obs, adj, dist = T(B_obs), T(B_adj, torch.bool), T(B_dist)
    act, logp_old, advt, rett = T(B_act), T(B_logp), T(adv), T(ret)
    valid, start = T(B_valid), T(B_start)
    nmb = max(1, min(hp.ppo_minibatches, E))
    ids_all = np.arange(E)
    for _ in range(hp.ppo_epochs):
        np.random.shuffle(ids_all)
        for ids in np.array_split(ids_all, nmb):
            ids_t = torch.as_tensor(ids, device=DEVICE)
            b = len(ids)
            o = obs[:, ids_t]
            x = net.features(o.reshape(L * b, N, Dm), adj[:, ids_t].reshape(L * b, N, N),
                             dist[:, ids_t].reshape(L * b, N, N)).reshape(L, b, N, -1)
            if net.use_lstm:
                h, c = h0[ids_t].reshape(b * N, -1), c0[ids_t].reshape(b * N, -1)
                outs = []
                for t in range(L):
                    m = (1.0 - start[t, ids_t]).repeat_interleave(N)[:, None]
                    h, c = net.core(x[t].reshape(b * N, -1), (h * m, c * m))
                    outs.append(h.view(b, N, -1))
                out = torch.stack(outs)
            else:
                out = net.core(x)
            mean = net.pi(out); v = net.v(out).squeeze(-1)
            dist_ = torch.distributions.Normal(mean, net.log_std.exp())
            lp = dist_.log_prob(act[:, ids_t]).sum(-1)
            ent = dist_.entropy().sum(-1)
            vm = valid[:, ids_t]; cnt = vm.sum().clamp(min=1)
            a_ = advt[:, ids_t]
            mu = (a_ * vm).sum() / cnt
            sd = torch.sqrt(((a_ - mu) ** 2 * vm).sum() / cnt + 1e-8)
            a_ = (a_ - mu) / sd
            ratio = torch.exp(lp - logp_old[:, ids_t])
            pg = -torch.min(ratio * a_, torch.clamp(ratio, 1 - hp.clip, 1 + hp.clip) * a_)      # Eq. (5)
            vl = 0.5 * (v - rett[:, ids_t]) ** 2
            loss = ((pg + hp.vf_coef * vl - hp.ent_coef * ent) * vm).sum() / cnt               # Eq. (6)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), hp.max_grad_norm)
            opt.step()


# ----------------------------------------------------------------------------
# Off-policy baselines: DQN-Nav, DDPG-Nav, TD3-UAV, SAC-UAV
# ----------------------------------------------------------------------------
DQN_ACTIONS = np.array([[dx, dy, dz, 0.0] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
                       np.float32)


class Replay:
    def __init__(self, cap, obs_dim, act_dim, act_dtype=np.float32):
        self.o = np.zeros((cap, obs_dim), np.float32); self.o2 = np.zeros((cap, obs_dim), np.float32)
        self.a = np.zeros((cap, act_dim), act_dtype); self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32); self.ptr = 0; self.size = 0; self.cap = cap

    def add(self, o, a, r, o2, d):
        n = len(r)
        idx = (self.ptr + np.arange(n)) % self.cap
        self.o[idx] = o; self.a[idx] = a.reshape(n, -1); self.r[idx] = r; self.o2[idx] = o2; self.d[idx] = d
        self.ptr = (self.ptr + n) % self.cap; self.size = min(self.size + n, self.cap)

    def sample(self, n, rms):
        i = np.random.randint(0, self.size, n)
        return T(rms.norm(self.o[i])), T(self.a[i]), T(self.r[i]), T(rms.norm(self.o2[i])), T(self.d[i])


class SACActor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = mlp(d, [256, 256], act=nn.ReLU)
        self.mu = nn.Linear(256, 4); self.ls = nn.Linear(256, 4)

    def forward(self, o, deterministic=False):
        z = self.body(o); mu = self.mu(z)
        ls = self.ls(z).clamp(-5, 2); std = ls.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = torch.distributions.Normal(mu, std).log_prob(u).sum(-1) - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class OffPolicyController:
    def __init__(self, algo, actor, rms, shield=False):
        self.algo, self.actor, self.rms, self.shield = algo, actor, rms, shield
        self.actor.eval()

    def reset(self, env):
        pass

    @torch.no_grad()
    def act(self, env, obs, reset_mask, info):
        o = T(self.rms.norm(obs.reshape(-1, obs.shape[-1])))
        if self.algo == 'dqn':
            a = DQN_ACTIONS[self.actor(o).argmax(-1).cpu().numpy()]
        elif self.algo == 'sac':
            a = self.actor(o, deterministic=True)[0].cpu().numpy()
        else:
            a = self.actor(o).cpu().numpy()
        a = a.reshape(env.E, env.N, 4)
        return safety_filter(env, obs, a) if self.shield else a


def train_offpolicy(name, algo, env_cfg, hp, seed, logger=print, shield=False):
    seed_all(seed)
    E = hp.n_envs
    env = VecUAVEnv(replace(env_cfg, difficulty=curriculum(hp, 0)), E, seed)
    N, Dm = env.N, env.obs_dim
    rng = np.random.default_rng(seed + 31)
    rms = RunningMeanStd((Dm,))
    if algo == 'dqn':
        q = mlp(Dm, [256, 256], len(DQN_ACTIONS), act=nn.ReLU).to(DEVICE)
        qt = copy.deepcopy(q); opt = torch.optim.Adam(q.parameters(), lr=hp.dqn_lr)
        buf = Replay(hp.off_buffer, Dm, 1, np.int64)
        actor = q
    else:
        if algo == 'sac':
            actor = SACActor(Dm).to(DEVICE)
            log_alpha = torch.zeros(1, device=DEVICE, requires_grad=True)
            a_opt = torch.optim.Adam([log_alpha], lr=hp.off_lr)
        else:
            actor = nn.Sequential(mlp(Dm, [256, 256], 4, act=nn.ReLU), nn.Tanh()).to(DEVICE)
        actor_t = copy.deepcopy(actor)
        n_q = 1 if algo == 'ddpg' else 2
        qs = nn.ModuleList([mlp(Dm + 4, [256, 256], 1, act=nn.ReLU) for _ in range(n_q)]).to(DEVICE)
        qs_t = copy.deepcopy(qs)
        pi_opt = torch.optim.Adam(actor.parameters(), lr=hp.off_lr)
        q_opt = torch.optim.Adam(qs.parameters(), lr=hp.off_lr)
        buf = Replay(hp.off_buffer, Dm, 4)
    n_upd = 0

    def soft(src, dst):
        with torch.no_grad():
            for p, pt in zip(src.parameters(), dst.parameters()):
                pt.mul_(1 - hp.tau).add_(hp.tau * p)

    def update():
        nonlocal n_upd
        o, a, r, o2, d = buf.sample(hp.off_batch, rms)
        g = hp.gamma
        if algo == 'dqn':
            with torch.no_grad():
                y = r + g * (1 - d) * qt(o2).max(-1)[0]                                  # vanilla DQN target
            qsa = q(o).gather(1, a.long()).squeeze(1)
            loss = F.smooth_l1_loss(qsa, y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10.0); opt.step()
            n_upd += 1
            if n_upd % hp.dqn_target_sync == 0:
                qt.load_state_dict(q.state_dict())
            return
        with torch.no_grad():
            if algo == 'sac':
                a2, lp2 = actor(o2)
                alpha = log_alpha.exp()
                qn = torch.min(*[qq(torch.cat([o2, a2], -1)) for qq in qs_t]).squeeze(-1) - alpha * lp2
            else:
                a2 = actor_t(o2)
                if algo == 'td3':
                    a2 = (a2 + (torch.randn_like(a2) * 0.2).clamp(-0.5, 0.5)).clamp(-1, 1)
                qn = torch.min(torch.stack([qq(torch.cat([o2, a2], -1)) for qq in qs_t]), 0)[0].squeeze(-1)
            y = r + g * (1 - d) * qn
        ql = sum(F.mse_loss(qq(torch.cat([o, a], -1)).squeeze(-1), y) for qq in qs)
        q_opt.zero_grad(); ql.backward(); q_opt.step()
        n_upd += 1
        if algo == 'td3' and n_upd % 2:
            return
        if algo == 'sac':
            an, lp = actor(o)
            qv = torch.min(*[qq(torch.cat([o, an], -1)) for qq in qs]).squeeze(-1)
            pl = (log_alpha.exp().detach() * lp - qv).mean()
            pi_opt.zero_grad(); pl.backward(); pi_opt.step()
            al = -(log_alpha * (lp.detach() - 4.0)).mean()
            a_opt.zero_grad(); al.backward(); a_opt.step()
        else:
            pl = -qs[0](torch.cat([o, actor(o)], -1)).mean()
            pi_opt.zero_grad(); pl.backward(); pi_opt.step()
            soft(actor, actor_t)
        soft(qs, qs_t)

    def snapshot():
        snap = dict(actor=copy.deepcopy(actor.state_dict()), rms=rms.copy())
        a2 = copy.deepcopy(actor); a2.load_state_dict(snap['actor'])
        return OffPolicyController(algo, a2, snap['rms'], shield), snap

    obs = env.obs
    steps, hist, best, next_eval = 0, [], (-1e9, None), hp.eval_every
    agent_steps = 0
    t0 = time.time()
    while steps < hp.total_steps:
        env.difficulty = curriculum(hp, steps)
        valid = env.active.copy()
        rms.update(obs[valid])
        frac = steps / hp.total_steps
        if agent_steps < hp.learning_starts:
            if algo == 'dqn':
                ai = rng.integers(0, len(DQN_ACTIONS), (E, N)); a = DQN_ACTIONS[ai]
            else:
                a = rng.uniform(-1, 1, (E, N, 4)).astype(np.float32)
        else:
            with torch.no_grad():
                o = T(rms.norm(obs.reshape(-1, Dm)))
                if algo == 'dqn':
                    ai = q(o).argmax(-1).cpu().numpy().reshape(E, N)
                    eps = linear(hp.eps_start, hp.eps_end, frac, hp.eps_frac)
                    rnd = rng.random((E, N)) < eps
                    ai[rnd] = rng.integers(0, len(DQN_ACTIONS), rnd.sum())
                    a = DQN_ACTIONS[ai]
                elif algo == 'sac':
                    a = actor(o)[0].cpu().numpy().reshape(E, N, 4)
                else:
                    a = actor(o).cpu().numpy().reshape(E, N, 4)
                    a = np.clip(a + rng.normal(0, hp.expl_noise, a.shape), -1, 1).astype(np.float32)
        nobs, r, done, alive, env_done, info = env.step(safety_filter(env, obs, a) if shield else a)
        act_store = ai[valid] if algo == 'dqn' else a[valid]
        buf.add(obs[valid], act_store, r[valid], nobs[valid], done[valid].astype(np.float32))
        agent_steps += int(valid.sum())
        obs = nobs
        steps += E
        if agent_steps >= hp.learning_starts and buf.size >= hp.off_batch:
            for _ in range(hp.off_utd):
                update()
        next_eval, best = _maybe_eval(steps, next_eval, hp, snapshot, env_cfg, seed, hist, best, logger, name,
                                      f"| {steps / max(1e-6, time.time() - t0):,.0f} steps/s")
    if best[1] is None or hist[-1]['steps'] != steps:
        next_eval, best = _maybe_eval(steps, steps, hp, snapshot, env_cfg, seed, hist, best, logger, name)
    snap = best[1]
    a2 = copy.deepcopy(actor); a2.load_state_dict(snap['actor'])
    return OffPolicyController(algo, a2, snap['rms'], shield), hist, snap


# ----------------------------------------------------------------------------
# HDRL-Baseline: Option-Critic (Bacon et al., AAAI 2017) with PPO-style clipped
# intra-option policy updates (PPOC, Klissarov et al. 2017)
# ----------------------------------------------------------------------------
class OCNet(nn.Module):
    def __init__(self, d, n_opt):
        super().__init__()
        self.n = n_opt
        self.body = mlp(d, [256, 256])
        self.q = nn.Linear(256, n_opt)
        self.beta = nn.Linear(256, n_opt)
        self.mu = nn.Linear(256, n_opt * 4)
        nn.init.orthogonal_(self.mu.weight, 0.01); nn.init.zeros_(self.mu.bias)
        self.log_std = nn.Parameter(torch.full((n_opt, 4), -0.5))

    def forward(self, o):
        z = self.body(o)
        return self.q(z), torch.sigmoid(self.beta(z)), self.mu(z).view(*o.shape[:-1], self.n, 4)


class OCController:
    def __init__(self, net, rms, shield=False):
        self.net, self.rms, self.shield = net, rms, shield
        self.net.eval()

    def reset(self, env):
        self.opt = np.zeros((env.E, env.N), np.int64)
        self.need = np.ones((env.E, env.N), bool)

    @torch.no_grad()
    def act(self, env, obs, reset_mask, info):
        if reset_mask is not None:
            self.need |= reset_mask[:, None]
        q, beta, mu = self.net(T(self.rms.norm(obs)))
        q, beta = q.cpu().numpy(), beta.cpu().numpy()
        term = np.take_along_axis(beta, self.opt[..., None], -1)[..., 0] > 0.5
        sel = self.need | term
        self.opt[sel] = q.argmax(-1)[sel]
        self.need[:] = False
        m = mu.cpu().numpy()
        a = np.clip(np.take_along_axis(m, self.opt[..., None, None].repeat(4, -1), 2)[:, :, 0], -1, 1)
        return safety_filter(env, obs, a) if self.shield else a


def train_oc(name, env_cfg, hp, seed, logger=print, shield=False):
    seed_all(seed)
    E = hp.n_envs
    env = VecUAVEnv(replace(env_cfg, difficulty=curriculum(hp, 0)), E, seed)
    N, Dm, nO = env.N, env.obs_dim, hp.n_options
    rng = np.random.default_rng(seed + 13)
    net = OCNet(Dm, nO).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=hp.lr, eps=1e-5)
    obs_rms, ret_rms = RunningMeanStd((Dm,)), RunningMeanStd(())
    ret_acc = np.zeros((E, N))
    L = hp.rollout
    n_iters = max(1, hp.total_steps // (L * E))
    obs, reset_mask = env.obs, np.ones(E, bool)
    w = np.zeros((E, N), np.int64)
    need = np.ones((E, N), bool)
    steps, hist, best, next_eval = 0, [], (-1e9, None), hp.eval_every

    def snapshot():
        snap = dict(net=copy.deepcopy(net.state_dict()), rms=obs_rms.copy())
        n2 = OCNet(Dm, nO).to(DEVICE); n2.load_state_dict(snap['net'])
        return OCController(n2, snap['rms'], shield), snap

    def choose(qv):
        g = qv.argmax(-1)
        rnd = rng.random(g.shape) < hp.oc_eps
        g[rnd] = rng.integers(0, nO, rnd.sum())
        return g

    t0 = time.time()
    for it in range(n_iters):
        frac = it / n_iters
        for gp in opt.param_groups:
            gp['lr'] = hp.lr * (1 - (1 - hp.lr_final_frac) * frac)
        B_obs = np.zeros((L + 1, E, N, Dm), np.float32); B_w = np.zeros((L, E, N), np.int64)
        B_act = np.zeros((L, E, N, 4), np.float32); B_logp = np.zeros((L, E, N), np.float32)
        B_rew = np.zeros((L, E, N), np.float32); B_done = np.zeros((L, E, N), np.float32)
        B_valid = np.zeros((L, E, N), np.float32); B_cont = np.zeros((L, E, N), np.float32)
        net.eval()
        for t in range(L):
            env.difficulty = curriculum(hp, steps)
            need |= reset_mask[:, None]
            obs_rms.update(obs[env.active])
            on = obs_rms.norm(obs)
            with torch.no_grad():
                qv, beta, mu = net(T(on))
                qv_np = qv.cpu().numpy()
                if need.any():
                    w[need] = choose(qv_np)[need]
                need[:] = False
                wt = T(w, torch.long)
                m = mu.gather(2, wt[..., None, None].expand(-1, -1, 1, 4)).squeeze(2)
                std = net.log_std[wt].exp()
                a = m + std * torch.randn_like(m)
                logp = torch.distributions.Normal(m, std).log_prob(a).sum(-1)
            B_obs[t] = on; B_w[t] = w; B_act[t] = a.cpu().numpy(); B_logp[t] = logp.cpu().numpy()
            obs, r, done, alive, env_done, info = env.step(safety_filter(env, obs, B_act[t]) if shield else B_act[t])
            with torch.no_grad():
                _, b2, _ = net(T(obs_rms.norm(obs)))
                bt = np.take_along_axis(b2.cpu().numpy(), w[..., None], -1)[..., 0]
            term = rng.random((E, N)) < bt
            need = term.copy()
            B_cont[t] = (~term).astype(np.float32)
            ret_acc = ret_acc * hp.gamma + r
            ret_rms.update(ret_acc[alive]); ret_acc[done | ~alive] = 0
            B_rew[t] = np.clip(r / math.sqrt(ret_rms.var + 1e-8), -10, 10)
            B_done[t] = done | ~alive; B_valid[t] = alive
            reset_mask = info['reset_mask']
            steps += E
        B_obs[L] = obs_rms.norm(obs)
        net.train()
        oc_update(net, opt, hp, B_obs, B_w, B_act, B_logp, B_rew, B_done, B_valid, B_cont)
        next_eval, best = _maybe_eval(steps, next_eval, hp, snapshot, env_cfg, seed, hist, best, logger, name,
                                      f"| {steps / max(1e-6, time.time() - t0):,.0f} steps/s")
    if best[1] is None or hist[-1]['steps'] != steps:
        next_eval, best = _maybe_eval(steps, steps, hp, snapshot, env_cfg, seed, hist, best, logger, name)
    snap = best[1]
    n2 = OCNet(Dm, nO).to(DEVICE); n2.load_state_dict(snap['net'])
    return OCController(n2, snap['rms'], shield), hist, snap


def oc_update(net, opt, hp, B_obs, B_w, B_act, B_logp, B_rew, B_done, B_valid, B_cont):
    L, E, N = B_w.shape
    obs, wt, act, lpo = T(B_obs), T(B_w, torch.long), T(B_act), T(B_logp)
    rew, done, valid, cont = T(B_rew), T(B_done), T(B_valid), T(B_cont)
    with torch.no_grad():
        q_all, beta_all, _ = net(obs)
        q_next = q_all[1:]
        b_next = beta_all[1:].gather(-1, wt[..., None]).squeeze(-1)
        qw_next = q_next.gather(-1, wt[..., None]).squeeze(-1)
        U = (1 - b_next) * qw_next + b_next * q_next.max(-1)[0]
        G = torch.zeros_like(rew)
        nxt = U[-1]
        for t in reversed(range(L)):
            boot = U[t] if t == L - 1 else torch.where(cont[t] > 0, nxt, U[t])
            G[t] = rew[t] + hp.gamma * (1 - done[t]) * boot
            nxt = G[t]
        q_w = q_all[:-1].gather(-1, wt[..., None]).squeeze(-1)
        adv = G - q_w
    ids_all = np.arange(E)
    nmb = max(1, min(hp.ppo_minibatches, E))
    for _ in range(hp.ppo_epochs):
        np.random.shuffle(ids_all)
        for ids in np.array_split(ids_all, nmb):
            it = torch.as_tensor(ids, device=DEVICE)
            q, beta, mu = net(obs[:, it])
            w_ = wt[:, it]
            m = mu[:-1].gather(3, w_[..., None, None].expand(-1, -1, -1, 1, 4)).squeeze(3)
            std = net.log_std[w_].exp()
            d_ = torch.distributions.Normal(m, std)
            lp = d_.log_prob(act[:, it]).sum(-1); ent = d_.entropy().sum(-1)
            vm = valid[:, it]; cnt = vm.sum().clamp(min=1)
            a_ = adv[:, it]
            mu_a = (a_ * vm).sum() / cnt
            sd = torch.sqrt(((a_ - mu_a) ** 2 * vm).sum() / cnt + 1e-8)
            a_ = (a_ - mu_a) / sd
            ratio = torch.exp(lp - lpo[:, it])
            pg = -torch.min(ratio * a_, ratio.clamp(1 - hp.clip, 1 + hp.clip) * a_)
            qw = q[:-1].gather(-1, w_[..., None]).squeeze(-1)
            ql = 0.5 * (qw - G[:, it]) ** 2
            bn = beta[1:].gather(-1, w_[..., None]).squeeze(-1)
            with torch.no_grad():
                qn = q[1:]
                vnext = (1 - hp.oc_eps) * qn.max(-1)[0] + hp.oc_eps * qn.mean(-1)
                term_adv = qn.gather(-1, w_[..., None]).squeeze(-1) - vnext + hp.oc_xi
            tl = bn * term_adv * (1 - done[:, it])
            loss = ((pg + hp.vf_coef * ql + tl - hp.ent_coef * ent) * vm).sum() / cnt
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), hp.max_grad_norm)
            opt.step()


# ----------------------------------------------------------------------------
# Method registry
# ----------------------------------------------------------------------------
# shield=True: on-board velocity safety filter between the PPO controller and the motors.
PATHGUARD = dict(kind='hppo', waypoints='d3qn', gacm=True, film=True, dist_enc=True, lstm=True, hier_reward=True,
                 shield=True)

METHODS = {
    'A*-DRL':        dict(kind='hppo', waypoints='astar', gacm=False, lstm=False, hier_reward=True),
    'DQN-Nav':       dict(kind='off', algo='dqn'),
    'PPO-Flat':      dict(kind='hppo', waypoints='goal', gacm=False, lstm=False, hier_reward=False),
    'DDPG-Nav':      dict(kind='off', algo='ddpg'),
    'SAC-UAV':       dict(kind='off', algo='sac'),
    'TD3-UAV':       dict(kind='off', algo='td3'),
    'HDRL-Baseline': dict(kind='oc'),
    'PathGuard-Net': PATHGUARD,
}

ABLATIONS = {
    'w/o D3QN (PPO-only flat)': dict(PATHGUARD, waypoints='goal'),
    'w/o GACM':                 dict(PATHGUARD, gacm=False),
    'w/o Hierarchical reward':  dict(PATHGUARD, hier_reward=False),
    'w/o FiLM conditioning':    dict(PATHGUARD, film=False),
    'w/o distance encoding':    dict(PATHGUARD, dist_enc=False),
    'w/o safety filter':        dict(PATHGUARD, shield=False),
}


def train_method(name, spec, env_cfg, hp, seed, logger=print):
    if spec['kind'] == 'hppo':
        return train_hppo(name, spec, env_cfg, hp, seed, logger)
    if spec['kind'] == 'off':
        return train_offpolicy(name, spec['algo'], env_cfg, hp, seed, logger, spec.get('shield', False))
    if spec['kind'] == 'oc':
        return train_oc(name, env_cfg, hp, seed, logger, spec.get('shield', False))
    raise ValueError(spec)


def controller_from_snapshot(spec, snap, hp, obs_dim, env_cfg):
    """Rebuild an evaluation controller from a saved best-validation snapshot."""
    if spec['kind'] == 'hppo':
        hp2 = replace(hp, T_g=spec.get('T_g', hp.T_g))
        return HPPOController(spec, hp2, obs_dim, snap['net'], snap['q'], snap['rms'], env_cfg.r_comm)
    if spec['kind'] == 'off':
        if spec['algo'] == 'dqn':
            actor = mlp(obs_dim, [256, 256], len(DQN_ACTIONS), act=nn.ReLU).to(DEVICE)
        elif spec['algo'] == 'sac':
            actor = SACActor(obs_dim).to(DEVICE)
        else:
            actor = nn.Sequential(mlp(obs_dim, [256, 256], 4, act=nn.ReLU), nn.Tanh()).to(DEVICE)
        actor.load_state_dict(snap['actor'])
        return OffPolicyController(spec['algo'], actor, snap['rms'], spec.get('shield', False))
    if spec['kind'] == 'oc':
        net = OCNet(obs_dim, hp.n_options).to(DEVICE); net.load_state_dict(snap['net'])
        return OCController(net, snap['rms'], spec.get('shield', False))
    raise ValueError(spec)


# =============================================================================
# PART 3 - Experiment runner: tuning, training over seeds, evaluation, ablation,
# sensitivity, generalisation, scalability, statistics, tables and figures.
# =============================================================================
import pandas as pd
from scipy import stats

MODES = {
    # SMOKE: checks that every part of the pipeline runs (numbers are meaningless).
    'SMOKE': dict(total_steps=8_192, rollout=64, seeds=[0], n_test=20, eval_every=4_096, eval_episodes=10,
                  learning_starts=1_000, d3qn_learn_start=300, ablation_seeds=[0],
                  sens_seeds=[0], sens_steps=4_096, sens_grid='mini', tune_steps=4_096, tune_seeds=[0],
                  tune_val=10, tune_grid='mini'),
    # CPU: what fits on a 4-core machine without a GPU (used for the numbers in the report).
    'CPU': dict(total_steps=300_000, seeds=[0, 1], n_test=100, eval_every=50_000, eval_episodes=40,
                ablation_seeds=[0], sens_seeds=[0], sens_steps=200_000, sens_grid='core',
                tune_steps=300_000, tune_seeds=[100], tune_val=100, tune_grid='core'),
    # QUICK: Colab GPU, 3 seeds. Good for checking trends.
    'QUICK': dict(total_steps=600_000, seeds=[0, 1, 2], n_test=200, eval_every=50_000, eval_episodes=60,
                  ablation_seeds=[0, 1, 2], sens_seeds=[0], sens_steps=300_000, sens_grid='full',
                  tune_steps=600_000, tune_seeds=[100, 101], tune_val=200, tune_grid='core'),
    # FULL: paper protocol: 10 seeds, 500 unseen test episodes per run.
    'FULL': dict(total_steps=2_000_000, seeds=list(range(10)), n_test=500, eval_every=100_000,
                 eval_episodes=100, ablation_seeds=list(range(5)), sens_seeds=[0, 1, 2],
                 sens_steps=1_000_000, sens_grid='full', tune_steps=1_000_000, tune_seeds=[100, 101, 102],
                 tune_val=300, tune_grid='full'),
}

SENS_GRIDS = {
    'mini': {'T_g': [5, 10]},
    'core': {'T_g': [5, 10, 20, 50], 'heads': [1, 4, 8]},
    'full': {'heads': [1, 2, 4, 8], 'T_g': [5, 10, 20, 50], 'clip': [0.1, 0.2, 0.3],
             'lstm_hidden': [128, 256, 512], 'w1': [0.2, 0.35, 0.5], 'd_safe': [1.0, 1.5, 2.0]},
}
SENS_DEFAULT = {'heads': 4, 'T_g': 10, 'clip': 0.2, 'lstm_hidden': 256, 'w1': 0.35, 'd_safe': 1.5}
SENS_LABEL = {'heads': 'GAT heads K', 'T_g': 'Sub-goal interval $T_g$', 'clip': 'PPO clip ε',
              'lstm_hidden': 'LSTM hidden H', 'w1': 'Reward w₁ (progress)', 'd_safe': 'd_safe (m)'}

# Candidate training settings for PathGuard-Net, scored ONLY on validation start-goal
# pairs (seed stream TUNE_VAL_SEED). The test pairs are never used for tuning.
# Each entry: (name, HP overrides, EnvConfig overrides). Env overrides only touch the
# reward weights of Eq. (2), never the task (obstacles, goal radius, ranges, ...).
TUNE_GRIDS = {
    'mini': [('paper-default', {}, {}), ('lr=5e-4', dict(lr=5e-4), {})],
    'core': [('paper-default', {}, {}),
             ('ent=0.005', dict(ent_coef=0.005), {}),
             ('w4=0.20 (comm weight)', {}, dict(w=(0.30, 0.20, 0.15, 0.20, 0.15))),
             ('curr_frac=0.3', dict(curr_frac=0.3), {})],
    'full': [('paper-default', {}, {}),
             ('ent=0.005', dict(ent_coef=0.005), {}),
             ('lr=5e-4', dict(lr=5e-4), {}),
             ('rollout=256', dict(rollout=256), {}),
             ('w4=0.20 (comm weight)', {}, dict(w=(0.30, 0.20, 0.15, 0.20, 0.15))),
             ('curr_frac=0.3', dict(curr_frac=0.3), {}),
             ('w_wp=0.5', dict(w_wp=0.5), {})],
}

METRICS = ['MSR', 'CAR', 'CAR_mission', 'CLMR', 'CLMR_uav', 'Energy_Wh', 'Time_s', 'PathRatio', 'SwarmSR', 'CommLoad']
TEST_SEED_BASE = 1_000_000      # test start-goal pairs: never used in training, validation or tuning
TUNE_SEED_BASE = 100
TUNE_VAL_SEED = 2_000_000
TUNE_MARGIN = 1.0              # pp of validation MSR needed to move away from the paper settings


class Logger:
    def __init__(self, path):
        self.path = path

    def __call__(self, msg):
        print(msg, flush=True)
        with open(self.path, 'a') as f:
            f.write(msg + '\n')


def _append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode='a', header=not os.path.exists(path), index=False)


def _done_keys(path, cols=('experiment', 'method', 'seed')):
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path)
    return set(tuple(r) for r in df[list(cols)].astype(str).values)


def run_one(out, log, experiment, method, spec, env_cfg, hp, seed, n_test, evals):
    """Train one (method, seed), keep the best-validation model, evaluate it on
    `evals` = list of (env_name, EnvConfig) and append rows to results.csv."""
    key = (experiment, method, str(seed))
    if key in _done_keys(os.path.join(out, 'results.csv')):
        log(f"skip (already done): {experiment} | {method} | seed {seed}")
        return
    log(f"=== {experiment} | {method} | seed {seed} | {hp.total_steps:,d} steps | device {DEVICE}")
    t0 = time.time()
    ctrl, hist, snap = train_method(method, spec, env_cfg, hp, seed, logger=log)
    train_s = time.time() - t0
    os.makedirs(os.path.join(out, 'ckpt'), exist_ok=True)
    safe = method.replace('/', '').replace(' ', '_').replace('*', 'star').replace('=', '-')
    torch.save(dict(spec=spec, snap=snap, hp=asdict(hp), env=asdict(env_cfg)),
               os.path.join(out, 'ckpt', f"{experiment}_{safe}_s{seed}.pt"))
    _append_csv(os.path.join(out, 'curves.csv'),
                [dict(experiment=experiment, method=method, seed=seed, **h) for h in hist])
    rows = []
    for env_name, ecfg in evals:
        t1 = time.time()
        res = evaluate(ctrl, ecfg, n_test, TEST_SEED_BASE + 1000 * seed)
        rows.append(dict(experiment=experiment, method=method, seed=seed, env=env_name, n_uav=ecfg.n_uav,
                         steps=hp.total_steps, train_time_s=round(train_s, 1), **res))
        log(f"    test {env_name:12s} N={ecfg.n_uav}: MSR {res['MSR']:5.1f}  CAR {res['CAR']:5.2f}  "
            f"CLMR {res['CLMR']:5.1f}  CLMR_uav {res['CLMR_uav']:5.1f}  E {res['Energy_Wh']:.2f} Wh  "
            f"T {res['Time_s']:.1f} s  ({time.time() - t1:.0f}s)")
    _append_csv(os.path.join(out, 'results.csv'), rows)


def tune_pathguard(out, base_env, hp, grid, steps, seeds, val_episodes, log, only=None):
    """Validation-only comparison of candidate training settings for PathGuard-Net.
    Returns (hp overrides, env overrides) of the best candidate (mean validation MSR,
    CLMR as tie-break). Every trial is written to tuning.csv."""
    path = os.path.join(out, 'tuning.csv')
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    hp_t = replace(hp, total_steps=steps, eval_every=max(steps // 6, 1))
    for name, hpo, envo in TUNE_GRIDS[grid]:
        if only and name not in only:
            continue
        for s in seeds:
            if len(done) and ((done.candidate == name) & (done.seed == s)).any():
                continue
            t0 = time.time()
            ecfg = replace(base_env, **envo)
            ctrl, hist, snap = train_method('PathGuard-Net', PATHGUARD, ecfg, replace(hp_t, **hpo), s,
                                            logger=lambda m: None)
            # validation score on the UNCHANGED task (base_env), never on test pairs
            res = evaluate(ctrl, base_env, val_episodes, TUNE_VAL_SEED + s)
            row = dict(candidate=name, seed=s, steps=steps, minutes=round((time.time() - t0) / 60, 1),
                       hp=json.dumps(hpo), env=json.dumps({k: list(v) if isinstance(v, tuple) else v
                                                           for k, v in envo.items()}),
                       **{f'val_{k}': res[k] for k in ['MSR', 'CAR', 'CLMR', 'CLMR_uav', 'Energy_Wh', 'Time_s']})
            _append_csv(path, [row])
            log(f"  tune {name:24s} seed {s}: val MSR {res['MSR']:5.1f}  CAR {res['CAR']:5.2f}  "
                f"CLMR {res['CLMR']:5.1f}  CLMR_uav {res['CLMR_uav']:5.1f}  ({row['minutes']} min)")
    df = pd.read_csv(path)
    g = df.groupby('candidate')[['val_MSR', 'val_CLMR']].mean()
    g['score'] = g.val_MSR + 0.01 * g.val_CLMR
    best = g.score.idxmax()
    # Keep the paper's settings unless a candidate beats them by more than TUNE_MARGIN
    # (validation noise with one seed is about +-1 pp), so the paper only changes when
    # a change really helps.
    if 'paper-default' in g.index and g.score[best] - g.score['paper-default'] <= TUNE_MARGIN:
        best = 'paper-default'
    log('tuning summary (validation only):\n' + g.sort_values('score', ascending=False).round(2).to_string())
    for name, hpo, envo in TUNE_GRIDS[grid]:
        if name == best:
            json.dump(dict(candidate=name, hp=hpo, env={k: list(v) if isinstance(v, tuple) else v
                                                        for k, v in envo.items()}),
                      open(os.path.join(out, 'tuned.json'), 'w'), indent=2)
            log(f"tuning: selected '{name}'")
            return hpo, envo
    return {}, {}


def load_tuned(out):
    p = os.path.join(out, 'tuned.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return d['hp'], {k: tuple(v) if isinstance(v, list) else v for k, v in d['env'].items()}


def run_experiments(mode='SMOKE', out='results', methods=None, seeds=None, experiments=None,
                    hp_overrides=None, base_env=None, tuned_from=None, tune_only=None, names=None):
    """experiments: subset of ['tune', 'main', 'ablation', 'sensitivity'].
    tuned_from: folder whose tuned.json gives PathGuard-Net's training settings
    (if absent and 'tune' is not run, the paper defaults are used)."""
    cfg = MODES[mode]
    experiments = experiments or ['tune', 'main', 'ablation', 'sensitivity']
    os.makedirs(out, exist_ok=True)
    log = Logger(os.path.join(out, 'log.txt'))
    hp_keys = set(HP.__dataclass_fields__)
    hp = HP(**{k: v for k, v in cfg.items() if k in hp_keys})
    if hp_overrides:
        hp = replace(hp, **hp_overrides)
    base = base_env or EnvConfig()
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(dict(mode=mode, mode_cfg=cfg, hp=asdict(hp), env=asdict(base), experiments=experiments,
                       device=str(DEVICE), torch=torch.__version__, threads=torch.get_num_threads()),
                  f, indent=2, default=str)
    log(f"MODE {mode} | device {DEVICE} | threads {torch.get_num_threads()} | output -> {os.path.abspath(out)}")
    T0 = time.time()

    # ---------------- 0) validation-only tuning of PathGuard-Net's training settings
    pg_hp, pg_env = {}, {}
    if 'tune' in experiments:
        pg_hp, pg_env = tune_pathguard(out, base, hp, cfg['tune_grid'], cfg['tune_steps'], cfg['tune_seeds'],
                                       cfg['tune_val'], log, only=tune_only)
    else:
        t = load_tuned(tuned_from or out)
        if t:
            pg_hp, pg_env = t
            log(f"using tuned PathGuard-Net settings: hp {pg_hp} env {pg_env}")
    keep = dict(total_steps=hp.total_steps, eval_every=hp.eval_every, eval_episodes=hp.eval_episodes)
    pg_hp = {k: v for k, v in pg_hp.items() if k not in keep}
    hp_pg = replace(hp, **pg_hp)
    env_pg = replace(base, **pg_env)       # training env (reward weights only); test env is always `base`
    methods = methods or list(METHODS)

    # ---------------- 1) main comparison (+ generalisation and scalability)
    if 'main' in experiments:
        for seed in (seeds if seeds is not None else cfg['seeds']):
            for m in methods:
                evals = [('SimNav-Base', base),
                         ('SimNav-Ext', env_variant('SimNav-Ext', base)),
                         ('SimNav-Comm', env_variant('SimNav-Comm', base))]
                if m == 'PathGuard-Net':
                    evals += [('SimNav-Base', replace(base, n_uav=1)), ('SimNav-Base', replace(base, n_uav=8))]
                is_pg = m == 'PathGuard-Net'
                run_one(out, log, 'main', m, METHODS[m], env_pg if is_pg else base, hp_pg if is_pg else hp,
                        seed, cfg['n_test'], evals)

    # ---------------- 2) ablation (the full model row is taken from 'main')
    if 'ablation' in experiments:
        for seed in (seeds if seeds is not None else cfg['ablation_seeds']):
            for a, spec in ABLATIONS.items():
                if names and a not in names:
                    continue
                run_one(out, log, 'ablation', a, spec, env_pg, hp_pg, seed, cfg['n_test'], [('SimNav-Base', base)])

    # ---------------- 3) sensitivity (one hyper-parameter at a time)
    if 'sensitivity' in experiments:
        hp_s = replace(hp_pg, total_steps=cfg['sens_steps'], eval_every=max(cfg['sens_steps'] // 4, 1))
        grid = SENS_GRIDS[cfg['sens_grid']]
        for seed in (seeds if seeds is not None else cfg['sens_seeds']):
            for param, values in grid.items():
                for v in values:
                    spec, ecfg = dict(PATHGUARD), env_pg
                    if param in ('T_g', 'heads', 'clip', 'lstm_hidden'):
                        spec[param] = v
                    elif param == 'w1':
                        ecfg = replace(env_pg, w=(v,) + tuple(env_pg.w[1:]))
                    elif param == 'd_safe':
                        ecfg = replace(env_pg, d_safe=v)
                    name = 'default' if v == SENS_DEFAULT[param] else f"{param}={v}"
                    if names and name not in names:
                        continue
                    run_one(out, log, 'sensitivity', name, spec, ecfg, hp_s, seed, max(20, cfg['n_test'] // 2),
                            [('SimNav-Base', base)])
    log(f"ALL DONE in {(time.time() - T0) / 3600:.2f} h")


# =============================================================================
# Summaries, statistics and figures (read every results.csv under the given folders)
# =============================================================================
def _read_all(dirs, name):
    frames = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, '**', name), recursive=True)):
            frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mean_sd(x, nd=1):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return 'n/a'
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}" if len(x) > 1 else f"{x.mean():.{nd}f}"


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return dict(t=np.nan, p=np.nan, d=np.nan, df=np.nan)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)) if va + vb > 0 else np.nan
    return dict(t=t, p=p, d=d, df=df)


def summarize(dirs, out=None):
    dirs = [dirs] if isinstance(dirs, str) else list(dirs)
    out = out or dirs[0]
    df = _read_all(dirs, 'results.csv')
    if not len(df):
        print('no results yet'); return {}
    df = df.drop_duplicates(['experiment', 'method', 'seed', 'env', 'n_uav'], keep='last')
    tabs = {}
    main = df[(df.experiment == 'main') & (df.env == 'SimNav-Base') & (df.n_uav == 4)]
    order = [m for m in METHODS if m in set(main.method)]
    cols1 = ['MSR', 'CAR', 'CAR_mission', 'CLMR', 'CLMR_uav', 'Energy_Wh', 'Time_s', 'SwarmSR']
    if len(main):
        tabs['table1_main'] = pd.DataFrame([{'Method': m, 'Runs': int((main.method == m).sum()),
                                             **{k: mean_sd(main[main.method == m][k], 2 if k in ('CAR', 'Energy_Wh') else 1)
                                                for k in cols1}} for m in order])
        if 'PathGuard-Net' in order:
            pg = main[main.method == 'PathGuard-Net'].sort_values('seed')
            rows = []
            for m in order:
                if m == 'PathGuard-Net':
                    continue
                b = main[main.method == m].sort_values('seed')
                w = welch(pg.MSR.values, b.MSR.values)
                rows.append({'Comparison': f'vs. {m}', 'mean diff (pp)': round(pg.MSR.mean() - b.MSR.mean(), 2),
                             'Welch t': round(w['t'], 2), 'df': round(w['df'], 1) if not np.isnan(w['df']) else np.nan,
                             'p-value': (f"{w['p']:.2e}" if not np.isnan(w['p']) else 'n/a'),
                             "Cohen's d": round(w['d'], 2), 'runs (PG, baseline)': f"{len(pg)}, {len(b)}"})
            tabs['table2_stats'] = pd.DataFrame(rows)
    cross = df[(df.experiment == 'main') & (df.env != 'SimNav-Base')]
    if len(cross):
        rows = []
        for m in order:
            r = {'Method': m}
            for e in ['SimNav-Ext', 'SimNav-Comm']:
                s = cross[(cross.method == m) & (cross.env == e)]
                for k in ['MSR', 'CAR', 'CLMR']:
                    r[f'{e} {k}'] = mean_sd(s[k], 2 if k == 'CAR' else 1)
            rows.append(r)
        tabs['table3_cross'] = pd.DataFrame(rows)
    scal = df[(df.experiment == 'main') & (df.method == 'PathGuard-Net') & (df.env == 'SimNav-Base')]
    if len(scal) and scal.n_uav.nunique() > 1:
        tabs['table4_scal'] = pd.DataFrame([{'UAVs (N)': n, **{k: mean_sd(scal[scal.n_uav == n][k], 2 if k in ('CAR', 'Energy_Wh') else 1)
                                                               for k in ['MSR', 'CAR', 'CLMR', 'CLMR_uav', 'Energy_Wh', 'Time_s', 'CommLoad']}}
                                            for n in sorted(scal.n_uav.unique())])
    abl = df[df.experiment == 'ablation']
    if len(abl):
        rows = []
        abl_seeds = set(abl.seed)
        if 'PathGuard-Net' in set(main.method):
            s = main[(main.method == 'PathGuard-Net') & main.seed.isin(abl_seeds)]
            rows.append({'Configuration': 'Full PathGuard-Net', 'Runs': len(s),
                         **{k: mean_sd(s[k], 2 if k == 'CAR' else 1) for k in ['MSR', 'CAR', 'CLMR']}})
        for a in ABLATIONS:
            s = abl[abl.method == a]
            if len(s):
                rows.append({'Configuration': a, 'Runs': len(s),
                             **{k: mean_sd(s[k], 2 if k == 'CAR' else 1) for k in ['MSR', 'CAR', 'CLMR']}})
        tabs['table5_ablation'] = pd.DataFrame(rows)
    sens = df[df.experiment == 'sensitivity']
    if len(sens):
        rows = []
        dflt = sens[sens.method == 'default'].MSR
        for p in SENS_DEFAULT:
            vals = {SENS_DEFAULT[p]: dflt.mean() if len(dflt) else np.nan}
            for name in sens.method.unique():
                if name.startswith(p + '='):
                    vals[float(name.split('=')[1])] = sens[sens.method == name].MSR.mean()
            ok = {k: v for k, v in vals.items() if not np.isnan(v)}
            if len(ok) < 2:
                continue
            best = max(ok, key=ok.get)
            rows.append({'Hyperparameter': SENS_LABEL[p],
                         'MSR per value': '; '.join(f"{k:g}: {v:.1f}" for k, v in sorted(ok.items())),
                         'Best value': f"{best:g}", 'MSR range (%)': f"{min(ok.values()):.1f}–{max(ok.values()):.1f}",
                         'Range (pp)': round(max(ok.values()) - min(ok.values()), 2)})
        if rows:
            tabs['table6_sensitivity'] = pd.DataFrame(rows).sort_values('Range (pp)', ascending=False)
    tune = _read_all(dirs, 'tuning.csv')
    if len(tune):
        tune = tune.drop_duplicates(['candidate', 'seed'], keep='last')
        g = tune.groupby('candidate').agg(runs=('seed', 'count'), val_MSR=('val_MSR', 'mean'),
                                          val_CAR=('val_CAR', 'mean'), val_CLMR=('val_CLMR', 'mean'),
                                          val_CLMR_uav=('val_CLMR_uav', 'mean')).round(2)
        tabs['tableS_tuning'] = g.sort_values('val_MSR', ascending=False).reset_index()
    os.makedirs(os.path.join(out, 'tables'), exist_ok=True)
    for k, t in tabs.items():
        t.to_csv(os.path.join(out, 'tables', f'{k}.csv'), index=False)
        print(f"\n{k}\n" + t.to_string(index=False))
    return tabs


def figure_style():
    """All text large, plain black, one weight (paper figure style)."""
    import matplotlib as mpl
    mpl.rcParams.update({
        'font.size': 16, 'axes.titlesize': 17, 'axes.labelsize': 17, 'xtick.labelsize': 15,
        'ytick.labelsize': 15, 'legend.fontsize': 14, 'font.weight': 'normal',
        'axes.labelweight': 'normal', 'axes.titleweight': 'normal',
        'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black',
        'ytick.color': 'black', 'axes.edgecolor': 'black', 'legend.edgecolor': 'black',
        'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def make_figures(dirs, out=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dirs = [dirs] if isinstance(dirs, str) else list(dirs)
    out = out or dirs[0]
    figure_style()
    fdir = os.path.join(out, 'figures'); os.makedirs(fdir, exist_ok=True)
    df = _read_all(dirs, 'results.csv')
    if not len(df):
        return []
    df = df.drop_duplicates(['experiment', 'method', 'seed', 'env', 'n_uav'], keep='last')
    main = df[(df.experiment == 'main') & (df.env == 'SimNav-Base') & (df.n_uav == 4)]
    order = [m for m in METHODS if m in set(main.method)]
    figs = []
    palette = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#222222']
    if len(main):   # Fig. 3
        fig, ax = plt.subplots(figsize=(13, 5.5))
        x = np.arange(len(order)); wdt = 0.26
        for i, k in enumerate(['MSR', 'CAR', 'CLMR']):
            mu = [main[main.method == m][k].mean() for m in order]
            sd = [main[main.method == m][k].std(ddof=1) if (main.method == m).sum() > 1 else 0 for m in order]
            ax.bar(x + (i - 1) * wdt, mu, wdt, yerr=sd, capsize=3, label=k, color=palette[i], edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=20, ha='right')
        ax.set_ylabel('Rate (%)'); ax.set_ylim(0, 115)
        ax.legend(loc='upper left', ncol=3, frameon=True)
        figs.append(('fig3_main_rates.png', fig))
    cv = _read_all(dirs, 'curves.csv')
    if len(cv):     # Fig. 5
        cv = cv[cv.experiment == 'main']
        if len(cv):
            fig, ax = plt.subplots(figsize=(10, 5.5))
            for i, m in enumerate(order):
                s = cv[cv.method == m]
                if not len(s):
                    continue
                g = s.groupby('steps').val_MSR
                mu, sd = g.mean(), g.std(ddof=1).fillna(0)
                ax.plot(mu.index, mu.values, label=m, color=palette[i % len(palette)], lw=2)
                ax.fill_between(mu.index, mu - sd, mu + sd, color=palette[i % len(palette)], alpha=0.15)
            ax.set_xlabel('Environment steps'); ax.set_ylabel('Validation MSR (%)'); ax.set_ylim(0, 105)
            ax.legend(loc='lower right', ncol=2, frameon=True)
            figs.append(('fig5_convergence.png', fig))
    cross = df[(df.experiment == 'main') & (df.n_uav == 4)]
    if cross.env.nunique() > 1:   # Fig. 4
        fig, ax = plt.subplots(figsize=(13, 5.5))
        envs = ['SimNav-Base', 'SimNav-Ext', 'SimNav-Comm']
        x = np.arange(len(order)); wdt = 0.26
        for i, e in enumerate(envs):
            mu = [cross[(cross.method == m) & (cross.env == e)].MSR.mean() for m in order]
            ax.bar(x + (i - 1) * wdt, mu, wdt, label=e, color=palette[i + 3], edgecolor='black')
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=20, ha='right')
        ax.set_ylabel('MSR (%)'); ax.set_ylim(0, 115); ax.legend(loc='upper left', ncol=3, frameon=True)
        figs.append(('fig4_transfer.png', fig))
    scal = df[(df.experiment == 'main') & (df.method == 'PathGuard-Net') & (df.env == 'SimNav-Base')]
    if len(scal) and scal.n_uav.nunique() > 1:   # Fig. 6
        ns = sorted(scal.n_uav.unique())
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.bar([str(n) for n in ns], [scal[scal.n_uav == n].MSR.mean() for n in ns], color=palette[0],
               edgecolor='black', label='MSR')
        ax.set_xlabel('Number of UAVs (N)'); ax.set_ylabel('MSR (%)'); ax.set_ylim(0, 115)
        ax2 = ax.twinx()
        ax2.plot([str(n) for n in ns], [scal[scal.n_uav == n].CommLoad.mean() for n in ns], 'k-o', lw=2,
                 label='Communication load')
        ax2.set_ylabel('Messages per step')
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='upper left', frameon=True)
        figs.append(('fig6_scalability.png', fig))
    abl = df[df.experiment == 'ablation']
    if len(abl):   # Fig. 7
        names, mu, sd = [], [], []
        s = main[(main.method == 'PathGuard-Net') & main.seed.isin(set(abl.seed))].MSR
        if len(s):
            names.append('Full PathGuard-Net'); mu.append(s.mean()); sd.append(s.std(ddof=1) if len(s) > 1 else 0)
        for a in ABLATIONS:
            s = abl[abl.method == a].MSR
            if len(s):
                names.append(a); mu.append(s.mean()); sd.append(s.std(ddof=1) if len(s) > 1 else 0)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.bar(names, mu, yerr=sd, capsize=4, color=palette[:len(names)], edgecolor='black', label='MSR')
        ax.set_ylabel('MSR (%)'); ax.set_ylim(0, 115)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha='right')
        ax.legend(loc='upper right', frameon=True)
        figs.append(('fig7_ablation.png', fig))
    tpath = os.path.join(out, 'tables', 'table6_sensitivity.csv')
    if os.path.exists(tpath):   # Fig. 8
        t6 = pd.read_csv(tpath).sort_values('Range (pp)')
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(t6['Hyperparameter'], t6['Range (pp)'], color=palette[0], edgecolor='black', label='MSR range')
        ax.set_xlabel('MSR range (percentage points)'); ax.legend(loc='lower right', frameon=True)
        figs.append(('fig8_sensitivity.png', fig))
    for name, fig in figs:
        fig.savefig(os.path.join(fdir, name))
        plt.close(fig)
    print('figures saved to', fdir, [n for n, _ in figs])
    return [os.path.join(fdir, n) for n, _ in figs]


@torch.no_grad()
def inference_timing(dirs, out=None, n_uav=4, reps=300):
    """Per-tier latency of the trained PathGuard-Net (Table 7, Fig. 9) on this machine."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dirs = [dirs] if isinstance(dirs, str) else list(dirs)
    out = out or dirs[0]
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, '**', 'main_PathGuard-Net_s*.pt'), recursive=True))
    if not files:
        print('no PathGuard-Net checkpoint'); return None
    figure_style()
    ck = torch.load(files[0], weights_only=False)
    hp = HP(**ck['hp'])
    env_cfg = replace(EnvConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck['env'].items()}),
                      n_uav=n_uav)
    env = VecUAVEnv(env_cfg, 1, 0)
    ctrl = controller_from_snapshot(ck['spec'], ck['snap'], hp, env.obs_dim, env_cfg)
    net, q = ctrl.net, ctrl.q
    o = T(ctrl.obs_rms.norm(env.obs)); adj = T(env.adj, torch.bool); dist = T(env.dist)
    hc = (torch.zeros(1, n_uav, net.H, device=DEVICE), torch.zeros(1, n_uav, net.H, device=DEVICE))
    g, v = env.local_grid(np.zeros(n_uav, int), np.arange(n_uav)); g, v = T(g), T(v)
    sync = torch.cuda.synchronize if DEVICE.type == 'cuda' else (lambda: None)

    def tm(fn):
        for _ in range(20):
            fn()
        sync(); t = time.perf_counter()
        for _ in range(reps):
            fn()
        sync(); return (time.perf_counter() - t) / reps * 1000

    f = net.enc(o)
    h = net.gacm(f, adj, dist)
    x = torch.cat([f, o[..., 4:8]], -1)
    t_d3qn = tm(lambda: q(g, v))
    t_grid = tm(lambda: env.local_grid(np.zeros(n_uav, int), np.arange(n_uav)))
    t_gacm = tm(lambda: net.gacm(net.enc(o), adj, dist))
    t_film = tm(lambda: f * (1 + net.f_gamma(h)) + net.f_beta(h))

    def ppo():
        hh, cc = net.core(x.reshape(n_uav, -1), (hc[0].reshape(n_uav, -1), hc[1].reshape(n_uav, -1)))
        return net.pi(hh), net.v(hh)
    t_ppo = tm(ppo)
    obs_np = env.obs; a0 = np.zeros((1, n_uav, 4), np.float32)
    t_shield = tm(lambda: safety_filter(env, obs_np, a0))
    Tg = hp.T_g
    rows = [dict(Component='D3QN global planner (network)', Latency_ms=t_d3qn, Frequency=f'every {Tg} steps',
                 Amortised_ms=t_d3qn / Tg),
            dict(Component='Occupancy grid build (NumPy)', Latency_ms=t_grid, Frequency=f'every {Tg} steps',
                 Amortised_ms=t_grid / Tg),
            dict(Component='PPO local controller (LSTM + heads)', Latency_ms=t_ppo, Frequency='every step',
                 Amortised_ms=t_ppo),
            dict(Component=f'GACM (K={net.gacm.K}, N={n_uav}) incl. encoder', Latency_ms=t_gacm,
                 Frequency='every step', Amortised_ms=t_gacm),
            dict(Component='FiLM conditioning', Latency_ms=t_film, Frequency='every step', Amortised_ms=t_film),
            dict(Component='Safety filter (NumPy)', Latency_ms=t_shield, Frequency='every step',
                 Amortised_ms=t_shield)]
    df = pd.DataFrame(rows)
    df.loc[len(df)] = dict(Component='Total', Latency_ms=np.nan, Frequency='', Amortised_ms=df.Amortised_ms.sum())
    dev = torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'
    df['Device'] = dev
    os.makedirs(os.path.join(out, 'tables'), exist_ok=True); os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    df.round(3).to_csv(os.path.join(out, 'tables', 'table7_inference.csv'), index=False)
    print(df.round(3).to_string(index=False))
    d = df[df.Component != 'Total']
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh(d.Component, d.Amortised_ms, color='#4C72B0', edgecolor='black', label=f'Amortised ms/step ({dev})')
    ax.set_xlabel('Amortised latency (ms per control step)'); ax.legend(loc='lower right', frameon=True)
    fig.savefig(os.path.join(out, 'figures', 'fig9_inference.png')); plt.close(fig)
    return df


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='SMOKE', choices=list(MODES))
    ap.add_argument('--out', default='results')
    ap.add_argument('--methods', nargs='*', default=None)
    ap.add_argument('--seeds', nargs='*', type=int, default=None)
    ap.add_argument('--experiments', nargs='*', default=None,
                    help="subset of: tune main ablation sensitivity")
    ap.add_argument('--tuned-from', default=None, help="folder holding tuned.json")
    ap.add_argument('--tune-only', nargs='*', default=None, help="run only these tuning candidates")
    ap.add_argument('--names', nargs='*', default=None, help="only these ablation / sensitivity runs")
    ap.add_argument('--threads', type=int, default=None, help="torch CPU threads")
    ap.add_argument('--summarize', nargs='*', default=None, help="folders to merge; no training")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.summarize:
        summarize(a.summarize, a.out); make_figures(a.summarize, a.out); inference_timing(a.summarize, a.out)
    else:
        run_experiments(a.mode, a.out, a.methods, a.seeds, a.experiments, tuned_from=a.tuned_from,
                        tune_only=a.tune_only, names=a.names)
        summarize(a.out); make_figures(a.out); inference_timing(a.out)
