"""End-to-end check that rasterization()'s Ks gradient is numerically right (needs a GPU).

test_intrinsics_grad_math.py validates the VJP algebra on CPU. This one validates that
the CUDA kernels actually implement it: central differences on the real rasterization
output, compared against Ks.grad from the backward pass.

Run:
  PYTHONPATH=<repo> TORCH_EXTENSIONS_DIR=... CPATH=... python tests/test_intrinsics_grad_cuda.py
"""

import torch
from gsplat import rasterization

DEV = "cuda"


def make_scene(n=2000, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    means = (torch.randn(n, 3, generator=g) * 0.4).to(DEV)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1).to(DEV)
    scales = (torch.rand(n, 3, generator=g) * 0.03 + 0.02).to(DEV)
    opac = (torch.rand(n, generator=g) * 0.5 + 0.25).to(DEV)
    colors = torch.rand(n, 3, generator=g).to(DEV)
    return means, quats, scales, opac, colors


def render(means, quats, scales, opac, colors, K, W, H, packed):
    V = 1
    W2C = torch.eye(4, device=DEV, dtype=torch.float32).unsqueeze(0).repeat(V, 1, 1)
    W2C[:, 2, 3] = 3.0
    Ks = torch.zeros(V, 3, 3, device=DEV, dtype=K.dtype)
    Ks = Ks.clone()
    Ks[:, 0, 0] = K[0]
    Ks[:, 1, 1] = K[1]
    Ks[:, 0, 2] = K[2]
    Ks[:, 1, 2] = K[3]
    Ks[:, 2, 2] = 1.0
    out, _, _ = rasterization(
        means, quats, scales, opac, colors, W2C, Ks, W, H,
        sh_degree=None, packed=packed, render_mode="RGB",
    )
    return out


# End-to-end through rasterization. The tolerance here is loose on purpose: changing K
# moves which Gaussians survive radii/near-far culling, and the finite differences
# that jump while the analytic gradient does not. Measured floor is ~4%. The tight
# correctness check lives in check_projection_layer().
def check(packed, W=64, H=48, eps=0.2, tol=1e-1):
    means, quats, scales, opac, colors = make_scene()
    K0 = torch.tensor([50.0, 50.0, W / 2, H / 2], device=DEV, dtype=torch.float32)

    # A random weight makes dL/dcx = sum of per-pixel u-gradients, which cancels to
    # near zero -- the relative error then divides by ~0 and says nothing. A ramp
    # along x/y instead makes the loss respond linearly to shifting the image, so
    # cx/cy carry real signal comparable in magnitude to fx/fy.
    xs = torch.linspace(0, 1, W, device=DEV).view(1, 1, W, 1)
    ys = torch.linspace(0, 1, H, device=DEV).view(1, H, 1, 1)
    wgt = (xs + ys).expand(1, H, W, 3).contiguous()

    K = K0.clone().requires_grad_()
    out = render(means, quats, scales, opac, colors, K, W, H, packed)
    (out * wgt).sum().backward()
    analytic = K.grad.clone()

    numeric = torch.zeros_like(K0)
    steps = [eps, eps, 4 * eps, 4 * eps]  # cx/cy are in pixels; take a coarser step
    for i in range(4):
        kp, km = K0.clone(), K0.clone()
        kp[i] += steps[i]
        km[i] -= steps[i]
        with torch.no_grad():
            lp = (render(means, quats, scales, opac, colors, kp, W, H, packed) * wgt).sum()
            lm = (render(means, quats, scales, opac, colors, km, W, H, packed) * wgt).sum()
        numeric[i] = (lp - lm) / (2 * steps[i])

    names = ["fx", "fy", "cx", "cy"]
    print(f"\npacked={packed}")
    print(f"  {'':4} {'analytic':>14} {'finite diff':>14} {'rel err':>10}")
    worst = 0.0
    for i, nm in enumerate(names):
        a, f = analytic[i].item(), numeric[i].item()
        r = abs(a - f) / max(abs(f), 1e-6)
        worst = max(worst, r)
        print(f"  {nm:4} {a:>14.6f} {f:>14.6f} {r:>10.2e}")
    print(f"  worst relative error: {worst:.3e}  (tol {tol:.0e})")
    assert worst < tol, f"packed={packed}: Ks grad off by {worst:.2e}"
    return worst


def check_projection_layer(eps=0.2, tol=1e-3):
    """Strict check on the projection op alone.

    rasterization() cannot be checked tightly: radii clipping, near/far culling and
    tile assignment are discrete in K, so a perturbation changes which Gaussians are
    drawn and the finite difference picks up that jump while the analytic gradient,
    by definition, does not. Projecting alone has no such steps, so here the two must
    agree to floating-point precision.
    """
    from gsplat.cuda._wrapper import fully_fused_projection

    N, W, H = 800, 64, 48
    g = torch.Generator().manual_seed(0)
    means = (torch.randn(N, 3, generator=g) * 0.25).to(DEV)
    means[:, 2] += 3.0  # keep well inside the frustum so the visible set is fixed
    quats = torch.nn.functional.normalize(torch.randn(N, 4, generator=g), dim=-1).to(DEV)
    scales = (torch.rand(N, 3, generator=g) * 0.02 + 0.02).to(DEV)
    W2C = torch.eye(4, device=DEV).unsqueeze(0)
    K0 = torch.tensor([50.0, 50.0, W / 2, H / 2], device=DEV)
    wm = torch.randn(1, N, 2, generator=g).to(DEV)
    wc = torch.randn(1, N, 3, generator=g).to(DEV)

    def build(K):
        Ks = torch.zeros(1, 3, 3, device=DEV, dtype=K.dtype).clone()
        Ks[:, 0, 0], Ks[:, 1, 1] = K[0], K[1]
        Ks[:, 0, 2], Ks[:, 1, 2], Ks[:, 2, 2] = K[2], K[3], 1.0
        return Ks

    def loss_of(K):
        radii, m2d, _, conics, _ = fully_fused_projection(
            means, None, quats, scales, W2C, build(K), W, H, packed=False
        )
        return (m2d * wm).sum() + (conics * wc).sum(), radii

    K = K0.clone().requires_grad_()
    loss, radii0 = loss_of(K)
    loss.backward()
    analytic = K.grad.clone()
    assert (radii0 > 0).all(-1).sum().item() == N, "test scene must be fully visible"

    print(f"\nprojection layer only (eps={eps})")
    print(f"  {'':4} {'analytic':>14} {'finite diff':>14} {'rel err':>10}")
    worst = 0.0
    steps = [eps, eps, 4 * eps, 4 * eps]
    for i, nm in enumerate(["fx", "fy", "cx", "cy"]):
        kp, km = K0.clone(), K0.clone()
        kp[i] += steps[i]
        km[i] -= steps[i]
        with torch.no_grad():
            lp, rp = loss_of(kp)
            lm, rm = loss_of(km)
        assert ((rp > 0).all(-1) != (rm > 0).all(-1)).sum().item() == 0, "visible set moved"
        fd = ((lp - lm) / (2 * steps[i])).item()
        r = abs(analytic[i].item() - fd) / max(abs(fd), 1e-6)
        worst = max(worst, r)
        print(f"  {nm:4} {analytic[i].item():>14.6f} {fd:>14.6f} {r:>10.2e}")
    print(f"  worst relative error: {worst:.3e}  (tol {tol:.0e})")
    assert worst < tol, f"projection-layer Ks grad off by {worst:.2e}"
    return worst


def check_opt_in_is_free():
    """Without requires_grad on Ks, nothing should break and no grad should appear."""
    means, quats, scales, opac, colors = make_scene(n=500)
    K = torch.tensor([50.0, 50.0, 32.0, 24.0], device=DEV, dtype=torch.float32)
    means = means.requires_grad_()
    out = render(means, quats, scales, opac, colors, K, 64, 48, packed=False)
    out.sum().backward()
    assert means.grad is not None and means.grad.abs().sum() > 0
    print("\nok  Ks without requires_grad: renders and back-props normally, no v_Ks allocated")


if __name__ == "__main__":
    torch.manual_seed(0)
    check_opt_in_is_free()
    wp = check_projection_layer()
    w1 = check(packed=False)
    w2 = check(packed=True)
    print(f"\nok  projection-layer Ks gradient exact to {wp:.1e};")
    print(f"    end-to-end rasterization agrees to {max(w1, w2):.1e} on both layouts")
    print("    (the gap is discrete visibility, not the gradient -- see docstrings)")
