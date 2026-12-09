"""Anatomical reference frame of a bone and canal orientation.

Canal orientation is expressed, following Pratt & Cooper (2017), by
  phi   - angle to the local bone long axis (0 = longitudinal, 90 = transverse)
  theta - angle within the transverse plane (0 = radial, 90 = circumferential)
The long axis is the smoothed centre-line of the filled bone, so curved bones
are handled; radial/circumferential directions are defined about that line.
"""
from __future__ import annotations

import numpy as np


class BoneFrame:
    def __init__(self, env: np.ndarray, offset=(0, 0, 0), max_points=2_000_000, seed=0, scale=1):
        """``env``: filled bone mask, possibly sub-sampled by ``scale``."""
        rng = np.random.default_rng(seed)
        step = int(max(1, np.ceil((env.size / 1.5e7) ** (1 / 3))))   # <= ~1.5e7 lattice sites
        sub = env[::step, ::step, ::step]
        pts = np.argwhere(sub).astype(np.float64) * (step * scale) + np.asarray(offset, float)
        if len(pts) > max_points:
            pts = pts[rng.choice(len(pts), max_points, replace=False)]
        self.origin = pts.mean(0)
        w, v = np.linalg.eigh(np.cov((pts - self.origin).T))
        e1 = v[:, 2]
        if e1[np.argmax(np.abs(e1))] < 0:
            e1 = -e1
        e2 = v[:, 1]
        e3 = np.cross(e1, e2)
        self.e1, self.e2, self.e3 = e1, e2, e3
        self.eigenvalues = w[::-1]
        self.elongation = float(np.sqrt(w[2] / max(w[1], 1e-9)))
        s = (pts - self.origin) @ e1
        self.s_min, self.s_max = float(s.min()), float(s.max())
        # centre-line: cubic polynomial through the slab centroids
        nb = int(np.clip((self.s_max - self.s_min) / 20, 4, 60))
        edges = np.linspace(self.s_min, self.s_max, nb + 1)
        k = np.clip(np.digitize(s, edges) - 1, 0, nb - 1)
        cnt = np.bincount(k, minlength=nb)
        ok = cnt > 20
        cen = np.stack([np.bincount(k, weights=pts[:, i], minlength=nb) / np.maximum(cnt, 1) for i in range(3)], 1)
        sc = 0.5 * (edges[:-1] + edges[1:])
        deg = int(min(3, ok.sum() - 1))
        self._poly = [np.polynomial.Polynomial.fit(sc[ok], cen[ok, i], deg) for i in range(3)]
        self._dpoly = [p.deriv() for p in self._poly]

        self.joint_sign = 0            # +1: the joint is at the s_max end, -1: at the s_min end, 0: unknown
        self.frame_quality = "scanner"  # how the angular reference was defined (see orient)

    def axial(self, pts):
        return (np.asarray(pts, float) - self.origin) @ self.e1

    def orient(self, joint_ref=None, anterior_ref=None, lateral_ref=None, relative_ref=None, joint_end="auto",
               anterior_source=None, lateral_sign=None):
        """Give the frame an anatomical meaning.

        ``joint_ref``: a point of the neighbouring bone - the end of the long
        axis that faces it is the joint end (distance 0).  ``anterior_ref`` /
        ``lateral_ref``: points that define angle 0 (anterior) and the side of
        positive angles (lateral), e.g. patella and fibula; with both, sectors
        mean the same in left and right limbs.  ``relative_ref``: fallback,
        angle 0 points towards the neighbouring bones ("relative").
        ``anterior_source``: "patella" or "flexion" (anterior taken from the bend
        of the knee).  ``lateral_sign`` (+1 / -1): the side of positive angles as
        decided for the whole specimen; without it the bone decides alone."""
        def perp(p):
            v = np.asarray(p, float) - self.origin
            v = v - (v @ self.e1) * self.e1
            n = np.linalg.norm(v)
            return v / n if n > 1e-6 else None
        if joint_end in ("start", "end"):
            self.joint_sign = -1 if joint_end == "start" else 1
        elif joint_end != "none" and joint_ref is not None:
            self.joint_sign = 1 if (np.asarray(joint_ref, float) - self.origin) @ self.e1 > 0 else -1
        a = -self.joint_sign * self.e1 if self.joint_sign else self.e1      # from the joint towards the shaft
        ant = perp(anterior_ref) if anterior_ref is not None else None
        lat = perp(lateral_ref) if lateral_ref is not None else None
        if ant is not None:
            third = np.cross(a, ant)
            how = " (anterior from the bend of the knee)" if anterior_source == "flexion" else ""
            sgn = None
            if lateral_sign in (1, -1):
                sgn = float(lateral_sign)
            elif lat is not None and abs(lat @ third) > 0.2:
                sgn = float(np.sign(lat @ third))
            if sgn:
                self.e2, self.e3, self.frame_quality = ant, sgn * third, "anatomical" + how
            else:
                self.e2, self.e3, self.frame_quality = ant, third, "anterior only (left/right not resolved)" + how
        elif relative_ref is not None and perp(relative_ref) is not None:
            ref = perp(relative_ref)
            self.e2, self.e3, self.frame_quality = ref, np.cross(a, ref), "relative to neighbouring bones"
        return self

    def joint_distance(self, pts):
        """Distance (voxels) from the joint-side end of the bone, along the long axis."""
        s = np.clip(self.axial(pts), self.s_min, self.s_max)
        return (self.s_max - s) if self.joint_sign > 0 else (s - self.s_min)

    def local(self, pts):
        """Local frame at points (n,3): returns s_norm, tangent, radial, circumferential, sector angle."""
        pts = np.asarray(pts, float)
        s = np.clip(self.axial(pts), self.s_min, self.s_max)
        c = np.stack([p(s) for p in self._poly], 1)
        t = np.stack([p(s) for p in self._dpoly], 1)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        v = pts - c
        v -= (v * t).sum(1, keepdims=True) * t
        rad_dist = np.linalg.norm(v, axis=1)
        r = v / (rad_dist[:, None] + 1e-12)
        circ = np.cross(t, r)
        ang = np.degrees(np.arctan2(v @ self.e3, v @ self.e2)) % 360.0
        s_norm = (s - self.s_min) / max(self.s_max - self.s_min, 1e-9)
        return s_norm, t, r, circ, ang, rad_dist

    def angles(self, pts, vec):
        """phi, theta (degrees) of direction vectors ``vec`` at points ``pts``; also
        the normalised axial position, the sector angle and the distance from the bone axis."""
        s_norm, t, r, circ, ang, rad_dist = self.local(pts)
        vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
        ct = np.abs((vec * t).sum(1)).clip(0, 1)
        phi = np.degrees(np.arccos(ct))
        theta = np.degrees(np.arctan2(np.abs((vec * circ).sum(1)), np.abs((vec * r).sum(1))))
        return phi, theta, s_norm, ang, rad_dist

    def to_dict(self):
        return {"origin": self.origin.tolist(), "long_axis": self.e1.tolist(), "e2": self.e2.tolist(),
                "e3": self.e3.tolist(), "elongation": self.elongation,
                "axial_extent_vox": self.s_max - self.s_min, "joint_sign": int(self.joint_sign),
                "frame_quality": self.frame_quality}


def classify(phi, theta, long_max=30.0, trans_min=60.0):
    """Orientation class from phi/theta: longitudinal, radial, circumferential, oblique."""
    cls = np.full(len(phi), "oblique", dtype=object)
    cls[phi <= long_max] = "longitudinal"
    tr = phi >= trans_min
    cls[tr & (theta < 45)] = "radial"
    cls[tr & (theta >= 45)] = "circumferential"
    return cls


def orientation_tensor(vec, weights):
    """Length-weighted second-order orientation (fabric) tensor of unit vectors.
    Returns eigenvalues (desc.), eigenvectors (columns) and anisotropy measures."""
    vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
    T = np.einsum("n,ni,nj->ij", weights, vec, vec) / max(weights.sum(), 1e-12)
    w, v = np.linalg.eigh(T)
    w, v = w[::-1], v[:, ::-1]
    da = 1.0 - w[2] / max(w[0], 1e-12)
    fa = np.sqrt(1.5 * ((w - w.mean()) ** 2).sum() / max((w ** 2).sum(), 1e-12))
    return w, v, float(da), float(fa)
