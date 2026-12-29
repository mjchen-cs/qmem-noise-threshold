"""Ray-cast render of the ball-tetrahedron intersection (Pauli channels with sum lambda^2 <= 1) for Fig. 1b."""
import numpy as np
EL, AZ = np.radians(22), np.radians(-120)
VIEW = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])      # towards the viewer
RIGHT = np.array([-np.sin(AZ), np.cos(AZ), 0.0]); UP = np.cross(VIEW, RIGHT)
def proj(p):
    p = np.asarray(p, float); return np.stack([p @ RIGHT, p @ UP], -1)
NRM = -np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)   # outward normals of the faces
OFF = 1 / np.sqrt(3)                                                                       # faces: n.x <= 1/sqrt(3)
def render(n=900, span=1.75):
    s = np.linspace(-span, span, n); S, U = np.meshgrid(s, s[::-1])
    O = S[..., None] * RIGHT + U[..., None] * UP + 4 * VIEW; D = -VIEW
    # sphere |O + t D| = 1
    b = (O * D).sum(-1); c = (O * O).sum(-1) - 1; disc = b * b - c
    t_in_s = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf); t_out_s = np.where(disc > 0, -b + np.sqrt(np.maximum(disc, 0)), -np.inf)
    t_in, t_out = t_in_s.copy(), t_out_s.copy(); which = np.full(S.shape, -1)
    t_in_tet, t_out_tet = np.full(S.shape, -np.inf), np.full(S.shape, np.inf); which_tet = np.zeros(S.shape, int)
    for k, nv in enumerate(NRM):
        nd = D @ nv; no = (O * nv).sum(-1)
        t_hit = (OFF - no) / nd                     # n.(O+tD) = OFF
        if nd < 0:                                   # entering the half-space
            upd = t_hit > t_in; which[upd] = k; t_in = np.maximum(t_in, t_hit)
            upd2 = t_hit > t_in_tet; which_tet[upd2] = k; t_in_tet = np.maximum(t_in_tet, t_hit)
        else:
            t_out = np.minimum(t_out, t_hit); t_out_tet = np.minimum(t_out_tet, t_hit)
    hit = (disc > 0) & (t_in < t_out)
    P = O + t_in[..., None] * D
    N = np.where((which >= 0)[..., None], NRM[np.maximum(which, 0)], P)       # face normal or sphere normal
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)
    L = 0.75 * VIEW + 0.55 * UP - 0.35 * RIGHT; L /= np.linalg.norm(L); Hh = (L + VIEW); Hh /= np.linalg.norm(Hh)
    diff = np.clip((N * L).sum(-1), 0, 1); spec = np.clip((N * Hh).sum(-1), 0, 1) ** 40
    base_sph = np.array([0.38, 0.58, 0.86]); base_face = np.array([0.72, 0.83, 1.00])
    base = np.where((which >= 0)[..., None], base_face, base_sph)
    col = base * (0.70 + 0.30 * diff[..., None]) + 0.25 * spec[..., None]
    rgba = np.zeros(S.shape + (4,)); rgba[..., :3] = np.clip(col, 0, 1); rgba[..., 3] = hit
    # translucent tetrahedron outside the ball
    hit_tet = t_in_tet < t_out_tet
    tet_only = hit_tet & ~hit
    Nt = NRM[which_tet]; dt = np.clip((Nt * L).sum(-1), 0, 1)
    tc = np.array([0.99, 0.86, 0.74]) * (0.8 + 0.2 * dt[..., None])
    rgba[tet_only, :3] = tc[tet_only]; rgba[tet_only, 3] = 0.55
    return rgba, span
