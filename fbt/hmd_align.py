"""Our camera space -> VRChat's tracking space, from the headset pose VRChat sends.

Model (both spaces in Unity coordinates: y up, left-handed):
    p_hmd(t) = Ry(yaw) * q(t) + t0 + R_hmd(t) * d
q: our head root from the cameras, the ear midpoint 4 cm straight down (world vertical);
d: the headset point relative to it, in the headset's own frame (~6 cm above and ~9 cm in
front, measured). It used to be 4 cm down the spine: the same point standing, but lying
propped up the head is bent ~60 deg to the spine and that point slid 4-5 cm off the head (§46).
A constant world offset changes no fit, only the height the trackers get, which stays as it
was (taking the ear midpoint itself sent everything 4 cm lower: feet under the floor, 21.11).
No scale: our metres come from the
calibration (the height setting). Learned during play, the scale wandered 0.93-1.10 and
every 1% of it moved the feet ~1.5 cm against the head: bent legs (ARCHITECTURE.md §29).

A T-pose sets it at once (reset_from_pose); a background fit over
the pairs since VRChat's space last moved (up to 15 min), taken only while the headset moves with our head and the torso is
upright, refines it slowly, and corrects a link that is clearly wrong (a Quest recenter, a T-pose
taken with the head turned) once the data show it. With it the trackers are sent already
in VRChat space and the head anchor is the real headset: on our recordings the feet
standing on the floor slid about half as much in VRChat as with the camera head (§23).
"""

from __future__ import annotations

import collections
import threading
import time

import numpy as np
from scipy.optimize import least_squares


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _turn(M) -> float:
    """The turn about the vertical in a rotation (exact when there is no other)."""
    return float(np.arctan2(M[0, 2] - M[2, 0], M[0, 0] + M[2, 2]))


def _facing(R) -> float:
    """Where the headset looks, about the vertical (radians)."""
    return float(np.arctan2(R[0, 2], R[2, 2]))


def unity_R(euler_deg) -> np.ndarray:
    """Unity eulerAngles (x, y, z degrees) -> rotation matrix (Ry Rx Rz)."""
    x, y, z = np.radians(euler_deg)
    return Ry(y) @ Rx(x) @ Rz(z)


class HmdAlign:
    LAG = -0.06          # our stabilised head trails the headset by ~60 ms (filter), measured
    # s of pairs a fit uses. The link is constant until VRChat's space moves, so in effect all
    # upright pairs since the last move (a followed recenter re-expresses them, a T-pose clears
    # them, a lost link drops the ones before), capped. 40 s windows scattered the yaw +-5 deg
    # sitting, and whatever yaw one lay down with stayed (§46).
    WINDOW = 900.0
    FIT_PAIRS = 4500     # at most this many, evenly spread, go into one fit (~0.4 s)
    WORN_ERR = 0.10      # m: pairs further than this from the link are not learned from

    def __init__(self):
        self.pairs = collections.deque()      # (t, q(3), p(3), R(3,3))
        self.x = None                         # yaw, tx, ty, tz, log s (always 0), dx, dy, dz  (in use)
        self.target = None                    # latest fit; x glides to it (tick)
        self._t_tick = None
        self.err = None                       # median residual of the last fit, m
        self.ready = False
        self.worn = False
        self._last_fit = 0.0
        self._bad_since = None
        self.lost = False                     # worn but off the link for 5 s: ask for a T-pose
        self._recent = collections.deque()
        self._resets = 0                      # T-pose resets so far (a fit started before one is dropped)
        self._on_since = self._off_since = None
        self._last_h = None                   # previous headset sample (t, p, R)
        self._hist = collections.deque()      # headset samples of the last 0.2 s before any unexplained step
        self._stepped = False                 # the previous sample was such a step
        self._jump = None                     # a space jump waiting for the cameras' word
        self._moved_t = -1e9                  # headset time of the last move of the space
        self.space_jumps = 0
        self.lock = threading.Lock()

    # ---------------- data
    D0 = np.array([0.0, 0.06, 0.09])   # headset vs head root before the first fit (measured)

    def _motion(self, t_cap, q, root):
        """How far our head root and the headset's head root moved in the last 1.5 s.
        Head roots on both sides: the headset itself sits ~10 cm in front of the ears and
        swings on every nod, which made a worn headset look like it moved on its own."""
        self._recent.append((t_cap, q, root))
        while self._recent and t_cap - self._recent[0][0] > 1.5:
            self._recent.popleft()
        if len(self._recent) < 10:
            return 0.0, 0.0
        Q = np.array([r[1] for r in self._recent])
        P = np.array([r[2] for r in self._recent])
        return float(np.ptp(Q, axis=0).max()), float(np.ptp(P, axis=0).max())

    def add(self, t_cap: float, q_root: np.ndarray, hmd_at, upright: bool = True) -> None:
        """q_root: our head root (Unity frame) at capture time t_cap.
        hmd_at(t) -> (position(3), euler(3)) or None.
        upright: the torso within 35 deg of vertical. Only those pairs are learned from: lying,
        the cameras' head is 4-7 cm off and the player barely moves, so fits there put the body
        11-17 cm off (§46). Lying, the link changes only with VRChat's space (headset_sample)."""
        h = hmd_at(t_cap + self.LAG)
        if h is None:
            return
        q = np.asarray(q_root, float)
        p, e = np.asarray(h[0], float), np.asarray(h[1], float)
        R = unity_R(e)
        with self.lock:
            if t_cap + self.LAG < self._moved_t:     # a frame from before the space moved: its headset
                return                               # pose is still in the old space
            if self._jump is not None and self.x is not None:
                self._judge_jump(t_cap + self.LAG, q, p, R)
            root = p - R @ (self.x[5:8] if self.x is not None else self.D0)
            mq, mp = self._motion(t_cap, q, root)
            r = None if self.x is None else float(np.linalg.norm(self.predict_hmd(q, R) - p))
            # Worn? Only clear evidence of a headset off the head, held 2 s, says no: it lies
            # still while we move, it is carried around, or it is far from the link.
            off = (mq > 0.10 and mp < 0.02) or (mp - mq > 0.30) or (r is not None and r > 0.25)
            if off:
                self._on_since = None
                self._off_since = self._off_since or t_cap
                if t_cap - self._off_since >= 2.0:
                    self.worn = False
            else:
                self._off_since = None
                self._on_since = self._on_since or t_cap
                if t_cap - self._on_since >= 0.5:
                    self.worn = True
            # Learn only from clean pairs: both head roots moving alike, close to the link.
            if mq == 0.0 or abs(mp - mq) >= max(0.04, 0.5 * mq):
                return
            if r is not None:
                if r >= self.WORN_ERR:
                    # On the head but off the link (the headset space was recentred, or the
                    # link is wrong): after 5 s the app asks for a T-pose. The pair is still
                    # learned from, so the fit can find the new link by itself (maybe_fit);
                    # the pairs from before are of the old link and go (the window is long).
                    self._bad_since = self._bad_since or t_cap
                    if not self.lost and t_cap - self._bad_since > 5.0:
                        self.lost = True
                        while self.pairs and self.pairs[0][0] < self._bad_since:
                            self.pairs.popleft()
                else:
                    self._bad_since, self.lost = None, False
            if not upright:
                return
            self.pairs.append((t_cap, q, p, R))
            while self.pairs and t_cap - self.pairs[0][0] > self.WINDOW:
                self.pairs.popleft()

    # ---------------- VRChat's space jumps (a Quest recenter)
    JUMP_M = 0.12        # head root step between two samples <= 0.1 s apart that no head makes
    LAND_M, LAND_DEG = 0.01, 2.5     # a recenter lands the headset at x, z = 0 facing 0, this close
    TURN_DEG = 5.0       # a smaller turn than this is not followed (and hardly shows)
    OWN_DEG = 5.0        # the head turning faster than this per sample: cannot tell
    TILT_DEG, RISE_M = 3.0, 0.03     # a recenter turns the space about the vertical only

    def headset_sample(self, t: float, p, euler) -> None:
        """Every headset pose as it arrives. A Quest recenter (by hand, or by the headset itself:
        lying down) moves VRChat's tracking space in one sample: the headset lands at the origin
        facing yaw 0, its tilt and height as they were, while the body did not move. The link then
        sends every tracker off until a T-pose (§44). Often the space only turns about the head
        (up to 107 deg with a step of 1-8 cm, game 25.11 00:16), so it is the landing that tells:
        the link follows it at once (_recentred). Any other step no head makes (> JUMP_M; playing:
        < 10 cm, 8 h of logs) is followed once the cameras confirm it (add -> _judge_jump)."""
        p = np.asarray(p, float)
        R = unity_R(euler)
        with self.lock:
            last, self._last_h = self._last_h, (t, p, R)
            if last is None or self.x is None or t - last[0] > 0.1:
                self._restart_hist(t, p, R)
                return
            moved = self._recentred(t, p, R)
            if moved is not None:
                self._jump = None
                self._move_space(t, *moved)
                self._restart_hist(t, p, R)
                return
            d = self.x[5:8]
            r1, r2 = last[1] - last[2] @ d, p - R @ d
            if np.linalg.norm(r2 - r1) >= self.JUMP_M:
                a = _turn(R @ last[2].T)               # the head itself barely turns in 0.1 s
                self._jump = (t, a, r2 - Ry(a) @ r1, [])
                self._stepped = True                   # _hist stays as it was before the step
                return
            if self._stepped:
                self._restart_hist(t, p, R)
                return
            self._hist.append((t, p, R))
            while t - self._hist[0][0] > 0.2:
                self._hist.popleft()

    def _restart_hist(self, t, p, R):
        self._hist.clear()
        self._hist.append((t, p, R))
        self._stepped = False

    def _recentred(self, t, p, R):
        """(turn, shift) of the space if this sample is a recenter's landing, else None. Compared
        with the last sample before any unexplained step: once in a while a sample with the new
        yaw and a wrong position comes first (25.11 147.4 min, 60 cm off).
        Between the two samples the head moves on by itself: as it did over the last 0.2 s, or
        it stops, or half as fast again. Only a turn (or a step) outside that is the space's."""
        if not self._hist or t - self._hist[-1][0] > 0.15:
            return None
        t0, p0, R0 = self._hist[-1]
        th, ph, Rh = self._hist[0]
        k = (t - t0) / (t0 - th) if t0 - th > 0.03 else 0.0
        own = k * _turn(R0 @ Rh.T)
        own_f = k * _turn(Ry(_facing(R0)) @ Ry(_facing(Rh)).T)   # its facing: lying, not the same as its turn
        own_m = k * np.hypot(p0[0] - ph[0], p0[2] - ph[2])
        if max(abs(own), abs(own_f)) > np.radians(self.OWN_DEG):
            return None
        if (np.hypot(p[0], p[2]) > self.LAND_M + 1.5 * own_m
                or abs(_facing(R)) > np.radians(self.LAND_DEG) + 1.5 * abs(own_f)):
            return None
        M = R @ R0.T
        full = _turn(M)
        turn = np.radians(self.TURN_DEG)
        d = self.x[5:8]
        r1, r2 = p0 - R0 @ d, p - R @ d
        if (min(0.0, 1.5 * own) - turn < full < max(0.0, 1.5 * own) + turn
                and np.linalg.norm(r2 - r1) < self.JUMP_M):
            return None
        tilt = np.arccos(np.clip((np.trace(Ry(full).T @ M) - 1) / 2, -1, 1))
        if tilt > np.radians(self.TILT_DEG) or abs(r2[1] - r1[1]) > self.RISE_M:
            return None
        a = float(np.angle(np.exp(1j * (full - own))))
        return a, r2 - Ry(a) @ r1

    def _judge_jump(self, t_h, q, p, R):
        """Our head vs the headset after a candidate jump: the link as it is, and moved with the
        jump. Three camera frames: the moved link far better -> the space moved; the link as it
        is still fine -> it was the head (a fast move)."""
        t_j, a, c, votes = self._jump
        if t_h < t_j:
            return
        if t_h - t_j > 1.5:
            self._jump = None
            return
        moved = self.x.copy()
        moved[0] += a
        moved[1:4] = Ry(a) @ self.x[1:4] + c
        _, _, s, d = self._unpack(self.x)
        old = np.linalg.norm(s * (Ry(self.x[0]) @ q) + self.x[1:4] + R @ d - p)
        new = np.linalg.norm(s * (Ry(moved[0]) @ q) + moved[1:4] + R @ d - p)
        votes.append((old, new))
        if len(votes) < 3:
            return
        old, new = np.median(votes, axis=0)
        self._jump = None
        if old > 0.10 and new < 0.5 * old:
            self._move_space(t_j, a, c)

    def _move_space(self, t, a, c):
        """Everything kept in VRChat's old space, re-expressed in the new one (lock held)."""
        self._moved_t = t
        Ra = Ry(a)
        for x in (self.x, self.target):
            if x is not None:
                x[1:4] = Ra @ x[1:4] + c
                x[0] += a
        self.pairs = collections.deque((t, q, Ra @ p + c, Ra @ R) for t, q, p, R in self.pairs)
        self._recent = collections.deque((t, q, Ra @ r + c) for t, q, r in self._recent)
        self._bad_since, self.lost = None, False
        self.space_jumps += 1
        print(f"align: VRChat's space moved ({np.degrees(a):+.0f} deg, {np.linalg.norm(c) * 100:.0f} cm),"
              f" the link follows", flush=True)

    # ---------------- model
    def _unpack(self, x):
        return x[0], x[1:4], np.exp(x[4]), x[5:8]

    def predict_hmd(self, q, R_hmd):
        yaw, t0, s, d = self._unpack(self.x)
        return s * (Ry(yaw) @ q) + t0 + R_hmd @ d

    def to_vrc(self, P: np.ndarray) -> np.ndarray:
        """Points (...,3) from our Unity frame to VRChat space."""
        yaw, t0, s, _ = self._unpack(self.x)
        return s * (P @ Ry(yaw).T) + t0

    def yaw_deg(self) -> float:
        return float(np.degrees(self.x[0]))

    def head_root(self, p_hmd, euler) -> np.ndarray:
        """The real head root in VRChat space from a headset pose."""
        _, _, _, d = self._unpack(self.x)
        return np.asarray(p_hmd, float) - unity_R(euler) @ d

    # ---------------- reset from a T-pose
    def reset_from_pose(self, q_root, facing_yaw_deg: float, p_hmd, euler_hmd) -> None:
        """The player holds a T-pose, looking straight ahead: the body facing from
        our cameras and the headset yaw are the same direction. That fixes the yaw at once;
        the offset follows from the head. The background fit then only refines it. A manual
        reset for whatever the automatic fit got wrong (it used to be the yaw alignment)."""
        R_h = unity_R(euler_hmd)
        with self.lock:
            yaw = np.radians(float(euler_hmd[1]) - facing_yaw_deg)
            d = self.x[5:8].copy() if self.x is not None else self.D0.copy()
            t0 = np.asarray(p_hmd, float) - R_h @ d - Ry(yaw) @ np.asarray(q_root, float)
            self.x = np.r_[yaw, t0, 0.0, d]
            self._resets += 1
            self.target = self.x.copy()
            self.pairs.clear()
            self.ready = self.worn = True
            self._bad_since, self.lost = None, False
            self.err = None

    # ---------------- fit
    MOVE_BIG = 0.4       # m walked in the window before a big correction is trusted

    def maybe_fit(self, now: float | None = None, every: float = 2.0) -> bool:
        now = time.perf_counter() if now is None else now
        if now - self._last_fit < every:
            return False
        self._last_fit = now
        with self.lock:
            pairs = list(self.pairs)[::max(1, -(-len(self.pairs) // self.FIT_PAIRS))]
            x_in_use = None if self.x is None else self.x.copy()
            moves = (self._resets, self.space_jumps)
        if len(pairs) < 150:
            return False
        q = np.array([p[1] for p in pairs])
        P = np.array([p[2] for p in pairs])
        Rh = np.array([p[3] for p in pairs])
        # The fit needs the head to travel: a still player cannot tell yaw from offset. Our head
        # root only: turning the head on the spot swings the headset 15+ cm and told the fit
        # nothing, and sitting the yaw crept 2-4 deg a fit (game 19.11 23:23: 12 deg in a minute, §46).
        move = float(np.ptp(q[:, [0, 2]], axis=0).max())
        if move < 0.15:
            return False

        # fitted: yaw, t0 (3), d (3); the scale stays 1 (x[4] = log s = 0)
        def full(y):
            return np.r_[y[:4], 0.0, y[4:]]

        def pred(y):
            return q @ Ry(y[0]).T + y[1:4] + np.einsum("nij,j->ni", Rh, y[4:])

        def res(y):
            return (pred(y) - P).ravel()

        # plausible people: the headset sits in front of and above the ear midpoint, roughly centred
        lo = [-np.inf, -np.inf, -np.inf, -np.inf, -0.02, -0.03, -0.02]
        hi = [np.inf, np.inf, np.inf, np.inf, 0.02, 0.16, 0.18]
        cur = None if x_in_use is None else float(np.median(np.linalg.norm(
            pred(np.r_[x_in_use[:4], x_in_use[5:]]) - P, axis=1)))
        starts = [] if x_in_use is None else [np.r_[x_in_use[:4], x_in_use[5:]]]
        if cur is None or cur > 0.06:            # no link, or the one in use does not explain the data
            for a0 in np.linspace(-np.pi, np.pi, 8, endpoint=False):
                starts.append(np.r_[a0, P.mean(0) - Ry(a0) @ q.mean(0), self.D0])
        best = None
        for y0 in starts:
            y0 = np.clip(y0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            r = least_squares(res, y0, loss="huber", f_scale=0.03, bounds=(lo, hi), max_nfev=200)
            if best is None or r.cost < best.cost:
                best = r
        err = float(np.median(np.linalg.norm(best.fun.reshape(-1, 3), axis=1)))
        if err > 0.06 or (x_in_use is not None and err >= 0.04):
            return False                         # not a usable fit (headset off most of the window?)
        new = full(best.x)
        with self.lock:
            if (self._resets, self.space_jumps) != moves:   # a T-pose or a recenter meanwhile: these data are old
                return False
            if self.x is not None:
                big = (abs(np.angle(np.exp(1j * (new[0] - self.x[0])))) > np.radians(5)
                       or np.linalg.norm(new[1:4] - self.x[1:4]) > 0.1)
                # A big change only when the window clearly shows the link in use is wrong
                # (a Quest recenter, a T-pose taken with the head turned): the new link explains
                # them within 3 cm, the old one at least twice worse, and the player walked
                # enough for the yaw to be certain. tick() glides it in over a few seconds.
                # Not even for a lost link: a yaw from 15 cm of travel was 15 deg off, and lying
                # down next kept it for 5 min (§46). Lost, the app asks for a T-pose.
                if big and not (err < 0.03 and cur > max(0.04, 2 * err) and move >= self.MOVE_BIG):
                    return False
            self.target = new
            if self.x is None:
                self.x = new.copy()
            self.err = err
            self.ready = True
        return True

    def tick(self, now: float, tau: float = 4.0) -> None:
        """Glide the transform in use towards the latest fit. Applied in jumps every 2 s,
        a few cm / degrees of refinement made planted feet slide in VRChat (seen on the
        replay); spread over seconds it is well under 1 cm/s."""
        with self.lock:
            if self.x is None or self.target is None:
                self._t_tick = now
                return
            dt = 0.0 if self._t_tick is None else max(0.0, now - self._t_tick)
            self._t_tick = now
            a = min(1.0, dt / tau)
            dyaw = np.angle(np.exp(1j * (self.target[0] - self.x[0])))
            nx = self.x + a * (self.target - self.x)
            nx[0] = self.x[0] + a * dyaw
            self.x = nx
