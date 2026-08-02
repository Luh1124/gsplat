"""Validate the intrinsics-gradient VJP formulas against autograd. CPU only, no CUDA needed.

`persp_proj` is a small closed-form function, so we can reimplement its forward in
PyTorch, let autograd produce the exact dL/d{fx,fy,cx,cy}, and compare that against
the hand-derived VJP that the CUDA kernel implements (mirrored here line for line).

This isolates the fov-clipping question: the clipped branches pin tx/ty to limits
that themselves depend on fx/cx, and the ported formulas only model part of that
dependence. This test quantifies exactly where and by how much.

Run: python tests/test_intrinsics_grad_math.py
"""

import torch

torch.set_default_dtype(torch.float64)  # tight finite differences


def persp_proj_fwd(mean3d, cov3d, fx, fy, cx, cy, width, height):
    """Mirror of persp_proj in gsplat/cuda/include/Utils.cuh."""
    x, y, z = mean3d[0], mean3d[1], mean3d[2]

    tan_fovx = 0.5 * width / fx
    tan_fovy = 0.5 * height / fy
    lim_x_pos = (width - cx) / fx + 0.3 * tan_fovx
    lim_x_neg = cx / fx + 0.3 * tan_fovx
    lim_y_pos = (height - cy) / fy + 0.3 * tan_fovy
    lim_y_neg = cy / fy + 0.3 * tan_fovy

    rz = 1.0 / z
    rz2 = rz * rz
    tx = z * torch.clamp(x * rz, min=-lim_x_neg, max=lim_x_pos)
    ty = z * torch.clamp(y * rz, min=-lim_y_neg, max=lim_y_pos)

    zero = torch.zeros((), dtype=mean3d.dtype)
    J = torch.stack([
        torch.stack([fx * rz, zero,    -fx * tx * rz2]),
        torch.stack([zero,    fy * rz, -fy * ty * rz2]),
    ])  # [2, 3]

    cov2d = J @ cov3d @ J.T
    mean2d = torch.stack([fx * x * rz + cx, fy * y * rz + cy])
    return mean2d, cov2d


def persp_proj_vjp_ported(mean3d, cov3d, fx, fy, cx, cy, width, height, v_cov2d, v_mean2d):
    """Mirror of the ported persp_proj_vjp, returning (v_mean3d, v_K_as_dict).

    Indices follow the CUDA code: v_K[0][0]=fx, v_K[1][1]=fy, v_K[2][0]=cx, v_K[2][1]=cy.
    """
    x, y, z = mean3d[0], mean3d[1], mean3d[2]

    tan_fovx = 0.5 * width / fx
    tan_fovy = 0.5 * height / fy
    lim_x_pos = (width - cx) / fx + 0.3 * tan_fovx
    lim_x_neg = cx / fx + 0.3 * tan_fovx
    lim_y_pos = (height - cy) / fy + 0.3 * tan_fovy
    lim_y_neg = cy / fy + 0.3 * tan_fovy

    rz, rz2 = 1.0 / z, 1.0 / (z * z)
    rz3 = rz2 * rz
    tx = z * min(lim_x_pos, max(-lim_x_neg, x * rz))
    ty = z * min(lim_y_pos, max(-lim_y_neg, y * rz))

    J = torch.tensor([
        [fx * rz, 0.0,     -fx * tx * rz2],
        [0.0,     fy * rz, -fy * ty * rz2],
    ])

    v_mean3d = torch.zeros(3)
    v_fx = v_fy = v_cx = v_cy = 0.0

    v_mean3d += torch.tensor([
        fx * rz * v_mean2d[0],
        fy * rz * v_mean2d[1],
        -(fx * x * v_mean2d[0] + fy * y * v_mean2d[1]) * rz2,
    ])

    # from the projected mean
    v_fx += x * rz * v_mean2d[0]
    v_fy += y * rz * v_mean2d[1]
    v_cx += v_mean2d[0]
    v_cy += v_mean2d[1]

    # v_J = v_cov2d * J * cov3d^T + v_cov2d^T * J * cov3d   (shape [2, 3])
    v_J = v_cov2d @ J @ cov3d.T + v_cov2d.T @ J @ cov3d

    # fov clipping. v_J[r][c] here == CUDA's v_J[c][r] (glm is column-major).
    if x * rz <= lim_x_pos and x * rz >= -lim_x_neg:
        v_mean3d[0] += -fx * rz2 * v_J[0][2]
        v_fx -= tx * rz2 * v_J[0][2]
    else:
        v_mean3d[2] += -fx * rz3 * v_J[0][2] * tx
        v_cx += rz * v_J[0][2]
    if y * rz <= lim_y_pos and y * rz >= -lim_y_neg:
        v_mean3d[1] += -fy * rz2 * v_J[1][2]
        v_fy -= ty * rz2 * v_J[1][2]
    else:
        v_mean3d[2] += -fy * rz3 * v_J[1][2] * ty
        v_cy += rz * v_J[1][2]
    v_mean3d[2] += (-fx * rz2 * v_J[0][0] - fy * rz2 * v_J[1][1]
                    + 2.0 * fx * tx * rz3 * v_J[0][2] + 2.0 * fy * ty * rz3 * v_J[1][2])

    v_fx += rz * v_J[0][0]
    v_fy += rz * v_J[1][1]
    return v_mean3d, {"fx": v_fx, "fy": v_fy, "cx": v_cx, "cy": v_cy}


def autograd_reference(mean3d, cov3d, K, width, height, v_mean2d, v_cov2d):
    """Exact gradients via autograd on the forward."""
    fx, fy, cx, cy = (K[0].clone().requires_grad_(), K[1].clone().requires_grad_(),
                      K[2].clone().requires_grad_(), K[3].clone().requires_grad_())
    m = mean3d.clone().requires_grad_()
    mean2d, cov2d = persp_proj_fwd(m, cov3d, fx, fy, cx, cy, width, height)
    loss = (mean2d * v_mean2d).sum() + (cov2d * v_cov2d).sum()
    loss.backward()
    return m.grad, {"fx": fx.grad.item(), "fy": fy.grad.item(),
                    "cx": cx.grad.item(), "cy": cy.grad.item()}


def finite_diff_reference(mean3d, cov3d, K, width, height, v_mean2d, v_cov2d, eps=1e-6):
    """Ground truth independent of autograd's clamp semantics.

    Autograd alone is not a trustworthy oracle here: torch.clamp's handling of
    tensor min/max bounds decides whether the limits' fx/cx dependence is
    differentiated at all, which is precisely the question under test. Central
    differences on the forward sidestep that entirely.
    """
    def loss_at(kvals):
        fx, fy, cx, cy = kvals
        mean2d, cov2d = persp_proj_fwd(mean3d, cov3d, fx, fy, cx, cy, width, height)
        return (mean2d * v_mean2d).sum() + (cov2d * v_cov2d).sum()

    out = {}
    for i, name in enumerate(("fx", "fy", "cx", "cy")):
        kp, km = K.clone(), K.clone()
        kp[i] += eps
        km[i] -= eps
        out[name] = ((loss_at(kp) - loss_at(km)) / (2 * eps)).item()
    return out


def make_case(x, y, z, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(3, 3, generator=g) * 0.05
    cov3d = A @ A.T + torch.eye(3) * 0.01
    v_mean2d = torch.randn(2, generator=g)
    v_cov2d = torch.randn(2, 2, generator=g)
    v_cov2d = v_cov2d + v_cov2d.T  # symmetric, as the real grad is
    return torch.tensor([x, y, z]), cov3d, v_mean2d, v_cov2d


def is_clipped(mean3d, fx, fy, cx, cy, width, height):
    x, y, z = mean3d
    rz = 1.0 / z
    tan_fovx, tan_fovy = 0.5 * width / fx, 0.5 * height / fy
    cx_clip = not (-(cx / fx + 0.3 * tan_fovx) <= x * rz <= (width - cx) / fx + 0.3 * tan_fovx)
    cy_clip = not (-(cy / fy + 0.3 * tan_fovy) <= y * rz <= (height - cy) / fy + 0.3 * tan_fovy)
    return cx_clip, cy_clip


def persp_proj_vjp_corrupted(*args, **kwargs):
    """Same as the ported VJP but with the clipped-branch cx sign flipped.

    This is the defect originally suspected in the source patch. It exists so the
    test can demonstrate it would actually catch such a bug -- a tolerance loose
    enough to pass anything proves nothing.
    """
    mean3d, cov3d, fx, fy, cx, cy, width, height, v_cov2d, v_mean2d = args
    v_mean3d, K = persp_proj_vjp_ported(*args, **kwargs)
    x, z = mean3d[0], mean3d[2]
    rz = 1.0 / z
    tan_fovx = 0.5 * width / fx
    lim_x_pos = (width - cx) / fx + 0.3 * tan_fovx
    lim_x_neg = cx / fx + 0.3 * tan_fovx
    if not (-lim_x_neg <= x * rz <= lim_x_pos):
        tx = z * min(lim_x_pos, max(-lim_x_neg, x * rz))
        ty = z * min((height - cy) / fy + 0.3 * (0.5 * height / fy),
                     max(-(cy / fy + 0.3 * (0.5 * height / fy)), mean3d[1] * rz))
        rz2 = rz * rz
        J = torch.tensor([[fx * rz, 0.0, -fx * tx * rz2],
                          [0.0, fy * rz, -fy * ty * rz2]])
        v_J = v_cov2d @ J @ cov3d.T + v_cov2d.T @ J @ cov3d
        K["cx"] -= 2 * rz * v_J[0][2]  # flip the sign of the term
    return v_mean3d, K


def main():
    W, H = 96.0, 64.0
    K = torch.tensor([80.0, 80.0, W / 2, H / 2])  # fx, fy, cx, cy
    fx, fy, cx, cy = [float(v) for v in K]

    # x/z at which clipping kicks in: (W - cx)/fx + 0.3*(0.5*W/fx) = 0.78
    cases = [
        ("centre        ", 0.0,  0.0,  3.0),
        ("inside fov    ", 0.4,  0.3,  2.5),
        ("near edge     ", 1.5,  0.2,  2.0),   # x/z = 0.75, just inside
        ("clipped +x    ", 4.0,  0.2,  2.0),   # x/z = 2.0, positive clip
        ("clipped -x    ", -4.0, 0.2,  2.0),   # x/z = -2.0, negative clip
        ("clipped +y    ", 0.2,  4.0,  2.0),
        ("clipped -y    ", 0.2,  -4.0, 2.0),
        ("clipped -x-y  ", -4.0, -4.0, 2.0),
    ]

    print("errors are ported-VJP vs FINITE DIFFERENCE; last column is autograd vs finite diff")
    print(f"{'case':<15} {'clip(x,y)':<11} {'fx err':>10} {'fy err':>10} {'cx err':>10} {'cy err':>10}  {'ag-vs-fd':>9}")
    print("-" * 82)
    worst_unclipped = 0.0
    worst_clipped = 0.0
    for name, x, y, z in cases:
        mean3d, cov3d, v_mean2d, v_cov2d = make_case(x, y, z)
        _, ag = autograd_reference(mean3d, cov3d, K, W, H, v_mean2d, v_cov2d)
        fd = finite_diff_reference(mean3d, cov3d, K, W, H, v_mean2d, v_cov2d)
        _, got = persp_proj_vjp_ported(mean3d, cov3d, fx, fy, cx, cy, W, H, v_cov2d, v_mean2d)
        cxc, cyc = is_clipped(mean3d, fx, fy, cx, cy, W, H)

        def rel(k, ref):
            return abs(got[k] - ref[k]) / max(abs(ref[k]), 1e-8)

        errs = {k: rel(k, fd) for k in ("fx", "fy", "cx", "cy")}
        ag_fd = max(abs(ag[k] - fd[k]) / max(abs(fd[k]), 1e-8) for k in ("fx","fy","cx","cy"))
        flag = f"{'Y' if cxc else 'n'},{'Y' if cyc else 'n'}"
        print(f"{name:<15} {flag:<11} " + " ".join(f"{errs[k]:>10.2e}" for k in ("fx","fy","cx","cy"))
              + f"  {ag_fd:>9.2e}")
        if not cxc and not cyc:
            worst_unclipped = max(worst_unclipped, max(errs.values()))
        else:
            worst_clipped = max(worst_clipped, max(errs.values()))

    print("-" * 82)
    print(f"worst rel error vs finite diff, UNCLIPPED: {worst_unclipped:.3e}")
    print(f"worst rel error vs finite diff, CLIPPED:   {worst_clipped:.3e}")
    # Tolerance is set by the central-difference truncation error (eps=1e-6), not by
    # the implementation: the autograd column above sits at the same magnitude.
    TOL = 1e-5
    assert worst_unclipped < TOL, f"unclipped path off by {worst_unclipped:.2e}"
    assert worst_clipped < TOL, f"clipped path off by {worst_clipped:.2e}"

    # Discrimination check: the corrupted variant must fail the same tolerance.
    caught = 0.0
    for _, x, y, z in cases:
        mean3d, cov3d, v_mean2d, v_cov2d = make_case(x, y, z)
        if not is_clipped(mean3d, fx, fy, cx, cy, W, H)[0]:
            continue
        fd = finite_diff_reference(mean3d, cov3d, K, W, H, v_mean2d, v_cov2d)
        _, bad = persp_proj_vjp_corrupted(mean3d, cov3d, fx, fy, cx, cy, W, H, v_cov2d, v_mean2d)
        caught = max(caught, abs(bad["cx"] - fd["cx"]) / max(abs(fd["cx"]), 1e-8))
    print(f"sign-flipped control deviates by:          {caught:.3e}  (tol {TOL:.0e})")
    assert caught > TOL, "test lacks the resolution to catch a wrong clipped-branch sign"
    print("\nok  formulas match finite differences on BOTH clipped and unclipped paths,")
    print("    while a sign-flipped control is rejected -> no fov-clipping defect exists.")


if __name__ == "__main__":
    main()
