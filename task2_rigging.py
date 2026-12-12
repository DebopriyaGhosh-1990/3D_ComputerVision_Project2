"""
Task 2 - Rigging: bind the canonical 3D Gaussians to the SMPL skeleton (Problem Statement 2)
==========================================================================================

Takes the Task 1 model of a subject (canonical Gaussians + GauHuman's two small networks) and turns the
binding GauHuman uses internally into an explicit, standalone rig:
    - skeleton      : SMPL's 24 joints (subject's body shape), parent of each joint
    - binding       : per-Gaussian skinning weights w_i in R^24 (sum to 1)
    - rest geometry : every Gaussian moved from the canonical "big pose" back to the rest pose (T-pose)
    - skinning rule : how joint rotations theta in R^{24x3} move each Gaussian, two choices:
          LBS (eq. 3 of the problem statement):  mu' = sum_j w_ij (R_j mu + t_j),  Sigma' = A Sigma A^T, A = sum_j w_ij R_j
          DQS (dual-quaternion skinning, Kavan et al. 2007): blend unit dual quaternions instead of matrices,
                so every Gaussian moves rigidly (no shrinking when a joint twists)

Steps (each prints its inputs, outputs and PASS/FAIL checks; results in results/task2/<subject>/):
    bind     build the rig from the Task 1 model; weight statistics and figures; save rig.pt
    verify   pose the rig with LBS for every test frame and check it reproduces GauHuman exactly
             (same Gaussian positions, same PSNR/SSIM/LPIPS as Task 1 on the 22 unseen cameras)
    stress   rigging stress test: twist / bend the elbow and bend the knee from 0 to 180 degrees,
             LBS vs DQS: Gaussian volume, limb radius, neighbour drift; close-up renders + GIF
    compare  render all test views with the DQS rig and compare with the LBS rig (quality, posing time)
    summary  table over all subjects that finished the steps above

Usage (same folder as task1_canonical_3dgs.py and GauHuman/; Task 1 must be done for the subject):
    python task2_rigging.py --step bind    --subject my_377
    python task2_rigging.py --step verify  --subject my_377
    python task2_rigging.py --step stress  --subject my_377
    python task2_rigging.py --step compare --subject my_377
    python task2_rigging.py --step summary
    python task2_rigging.py --step all     --subject my_377
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task1_canonical_3dgs as t1  # noqa: E402  (shared helpers: Config, printing, GauHuman loading)
from task1_canonical_3dgs import banner, check, finish, load_json, plt_module, save_json, show, sub  # noqa: E402

JOINTS = t1.JOINTS
# SMPL kinematic tree: parent of each joint (pelvis = root)
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
L_KNEE, L_ANKLE, L_ELBOW, L_WRIST = 4, 7, 18, 20

# Stress tests: (name, joint, child joint, kind, max angle in degrees)
STRESS_TESTS = [("elbow_twist", L_ELBOW, L_WRIST, "twist", 180),
                ("elbow_bend", L_ELBOW, L_WRIST, "bend", 150),
                ("knee_bend", L_KNEE, L_ANKLE, "knee", 150)]


def make_cfg(a):
    """Task 1 Config pointed at results/task2 (Task 1 outputs are read from results/task1)."""
    cfg = t1.Config(subject=a.subject, gauhuman=a.gauhuman, results=a.results, iterations=a.iterations)
    cfg.task1_results = os.path.join(os.path.abspath(a.task1_results), a.subject)
    cfg.max_views = a.max_views
    return cfg


# ======================================================================================= rig maths
def gh():
    """GauHuman functions used by the rig (imported after enter_gauhuman)."""
    from scene import gaussian_model as gm
    from utils.general_utils import build_rotation
    return gm, build_rotation


def posedir_offsets(smpl, rot_mats, vid):
    """SMPL pose-corrective offsets (posedirs) for rotation matrices rot_mats (1,24,3,3), taken at each
    Gaussian's nearest SMPL vertex vid (1,N,1) -> (1,N,3). Same computation as GauHuman's coarse_deform_c2source."""
    import torch
    posedirs = smpl["posedirs"].float()
    nv = posedirs.shape[0]
    feat = (rot_mats[:, 1:] - torch.eye(3, device=rot_mats.device)).reshape(1, -1)
    off = torch.matmul(feat.unsqueeze(1), posedirs.view(nv * 3, -1).t().unsqueeze(0)).view(1, -1, 3)
    return torch.gather(off, 1, vid.expand(-1, -1, 3))


def shape_offsets(smpl, shapes, vid):
    """SMPL shape offsets (shapedirs . betas) at each Gaussian's nearest vertex -> (1,N,3)."""
    import torch
    sd = smpl["shapedirs"][..., :shapes.shape[-1]]
    off = torch.matmul(sd.unsqueeze(0), shapes.reshape(1, 1, -1, 1)).squeeze(-1)
    return torch.gather(off, 1, vid.expand(-1, -1, 3))


def build_rig(gs, view):
    """Explicit rig from a trained GauHuman model. Mirrors coarse_deform_c2source up to the rest pose:
       weights  w = softmax(log W_smpl[nearest vertex] + learned offset(mu))
       rest     x_T = (sum_j w_j A_big_j)^-1 (mu - t) - posedir_offset(big pose)   with rest_linear R_T."""
    import torch
    import torch.nn.functional as F
    gm, _ = gh()
    smpl = gs.SMPL_NEUTRAL
    xyz = gs.get_xyz.detach()
    n = xyz.shape[0]
    tv = view.big_pose_world_vertex[None].float()
    _, vid = gs.knn(tv, xyz[None].float())                       # (1,N,1) nearest canonical SMPL vertex
    w_smpl = smpl["weights"][vid].view(1, n, -1)                   # (1,N,24) SMPL's own weights
    offset = gs.lweight_offset_decoder(xyz[None]).permute(0, 2, 1)  # learned correction (GauHuman)
    w = F.softmax(torch.log(w_smpl + 1e-9) + offset, dim=-1)        # (1,N,24) final skinning weights
    A_big, _, _, _ = gm.get_transform_params_torch(smpl, view.big_pose_smpl_param)
    M = torch.matmul(w, A_big.reshape(1, A_big.shape[1], -1)).reshape(1, n, 4, 4)
    R_T = torch.inverse(M[..., :3, :3].float())                    # canonical -> rest, linear part
    x_T = torch.matmul(R_T, (xyz[None] - M[..., :3, 3])[..., None]).squeeze(-1)
    rot_big = gm.batch_rodrigues(view.big_pose_smpl_param["poses"].view(-1, 3)).view(1, -1, 3, 3)
    x_T = x_T - posedir_offsets(smpl, rot_big, vid)
    shapes = view.smpl_param["shapes"]
    _, _, _, joints = gm.get_transform_params_torch(smpl, {"shapes": shapes, "poses": torch.zeros_like(
        view.big_pose_smpl_param["poses"]), "R": view.smpl_param["R"], "Th": view.smpl_param["Th"]})
    x_rest = x_T + shape_offsets(smpl, shapes, vid)                 # rest pose with the subject's body shape
    return dict(xyz_c=xyz, vid=vid, w=w, w_smpl=w_smpl, R_T=R_T, x_T=x_T, x_rest=x_rest, joints_rest=joints[0],
                parents=torch.tensor(PARENTS))


def quat_mul(a, b):
    """Hamilton product of quaternions (w, x, y, z), shapes (..., 4)."""
    import torch
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def dqs(A, w):
    """Dual-quaternion skinning. A (24,4,4) rigid joint transforms, w (N,24) weights.
    Returns per-Gaussian rotation (N,3,3) and translation (N,3). Each joint becomes a unit dual quaternion
    (q_r, q_d = 0.5 (0,t) q_r); they are blended with the weights after flipping signs to the hemisphere of
    the Gaussian's dominant joint, normalised, and converted back to a rigid transform."""
    import torch
    from scipy.spatial.transform import Rotation
    _, build_rotation = gh()
    xyzw = Rotation.from_matrix(A[:, :3, :3].detach().double().cpu().numpy()).as_quat()     # SciPy: (x,y,z,w)
    q_r = torch.tensor(xyzw[:, [3, 0, 1, 2]], dtype=torch.float32, device=A.device)         # -> (w,x,y,z)
    t = torch.cat([torch.zeros_like(A[:, :1, 3]), A[:, :3, 3]], -1)                           # (24,4) pure quat
    q_d = 0.5 * quat_mul(t, q_r)
    pivot = w.argmax(-1)                                                                      # dominant joint
    sign = torch.sign(q_r[pivot] @ q_r.t())
    sign[sign == 0] = 1
    ws = w * sign
    b_r, b_d = ws @ q_r, ws @ q_d
    norm = b_r.norm(dim=-1, keepdim=True)
    b_r, b_d = b_r / norm, b_d / norm
    conj = b_r * torch.tensor([1.0, -1.0, -1.0, -1.0], device=A.device)
    trans = 2 * quat_mul(b_d, conj)[:, 1:]
    return build_rotation(b_r), trans


def pose_rig(rig, gs, smpl_param, method="lbs", pose_correction=True):
    """Move the rigged Gaussians to the pose in smpl_param ({'poses','shapes','R','Th'}).
    Returns transforms (1,N,3,3) and translation (1,N,3) in the form GauHuman's render() takes
    (world mean = transforms @ mu_canonical + translation, covariance = transforms Sigma transforms^T),
    plus SMPL-space positions x_s (N,3), linear parts L (N,3,3) and joint transforms A (24,4,4)."""
    import torch
    gm, _ = gh()
    smpl = gs.SMPL_NEUTRAL
    poses = smpl_param["poses"].reshape(1, -1)
    rot = gm.batch_rodrigues(poses.view(-1, 3)).view(1, -1, 3, 3)
    if pose_correction:                                            # GauHuman's learned pose refinement
        correct = gs.pose_decoder(poses[:, 3:])["Rs"]
        rest = torch.matmul(rot[:, 1:].reshape(-1, 3, 3), correct.reshape(-1, 3, 3)).reshape(1, -1, 3, 3)
        rot = torch.cat([rot[:, :1], rest], 1)
    x = rig["x_T"] + shape_offsets(smpl, smpl_param["shapes"], rig["vid"]) + posedir_offsets(smpl, rot, rig["vid"])
    A, R, Th, _ = gm.get_transform_params_torch(smpl, smpl_param, rot_mats=rot)
    A = A[0]
    w = rig["w"][0]
    if method == "lbs":
        M = (w @ A.reshape(-1, 16)).reshape(-1, 4, 4)
        rot_i, t_i = M[:, :3, :3], M[:, :3, 3]
    else:
        rot_i, t_i = dqs(A, w)
    x_s = torch.matmul(rot_i, x[0][..., None]).squeeze(-1) + t_i                  # posed, SMPL space
    L = torch.matmul(rot_i, rig["R_T"][0])                                         # canonical -> posed, linear
    R = R.reshape(3, 3)
    x_w = torch.matmul(x_s, torch.inverse(R)) + Th.reshape(1, 3)                   # GauHuman's world convention
    T = torch.matmul(R, L)
    translation = x_w - torch.matmul(T, rig["xyz_c"][..., None]).squeeze(-1)
    return dict(transforms=T[None], translation=translation[None], x_s=x_s, L=L, A=A, x_w=x_w)


def gauhuman_reference(gs, view):
    """GauHuman's own posing for a view (exactly what render() does when no transforms are given)."""
    xyz = gs.get_xyz
    correct = gs.pose_decoder(view.smpl_param["poses"][:, 3:])["Rs"]
    lbs = gs.lweight_offset_decoder(xyz[None].detach()).permute(0, 2, 1)
    _, world, _, T, trans = gs.coarse_deform_c2source(xyz[None], view.smpl_param, view.big_pose_smpl_param,
                                                       view.big_pose_world_vertex[None], lbs_weights=lbs,
                                                       correct_Rs=correct, return_transl=True)
    return world[0], T, trans


def project(view, pts):
    """World points (N,3) -> pixel coordinates (N,2) with the camera's projection (3DGS convention)."""
    import torch
    ph = torch.cat([pts, torch.ones_like(pts[:, :1])], 1) @ view.full_proj_transform
    ndc = ph[:, :3] / ph[:, 3:4]
    return torch.stack([((ndc[:, 0] + 1) * view.image_width - 1) * 0.5,
                        ((ndc[:, 1] + 1) * view.image_height - 1) * 0.5], 1)


def load_rig(cfg):
    import torch
    path = os.path.join(cfg.paths["results"], "rig.pt")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found - run --step bind first")
    return {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in torch.load(path).items()}


def image_metrics(cfg):
    """GauHuman's PSNR / SSIM and LPIPS(VGG), fed exactly as its render.py does."""
    import lpips
    t1.enter_gauhuman(cfg)
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    lp = lpips.LPIPS(net="vgg", verbose=False).cuda()
    return lambda r, g: (psnr(r, g).mean().item(), ssim(r, g).mean().item(), lp(r, g).mean().item())


def render_view(gs, pipe, view, posed, bg, use_bound_mask=True):
    """GauHuman render with our transforms.
    use_bound_mask=True: pixels outside the person's 3D box are set to background, exactly as render.py
    does (used for metrics, so they match Task 1). The box comes from the camera's own video frame, so for
    a NEW pose (stress test) it would cut off limbs that move outside it: there use_bound_mask=False."""
    import torch
    from gaussian_renderer import render
    img = render(view, gs, pipe, bg, transforms=posed["transforms"], translation=posed["translation"])["render"]
    if use_bound_mask:
        img.permute(1, 2, 0)[view.bound_mask[0] == 0] = 0 if bg.sum().item() == 0 else 1
    return torch.clamp(img, 0, 1)


L_ARM_BONES = [16, 18, 20, 22]                                    # L_shoulder, L_elbow, L_wrist, L_hand


def arm_crop_box(cam, posed, rig, margin=0.15):
    """Pixel box (top, left, bottom, right) around the whole left arm, clamped to the image."""
    import torch
    dom = rig["w"][0].argmax(1)
    arm = torch.isin(dom, torch.tensor(L_ARM_BONES, device=dom.device))
    px = project(cam, posed["x_w"][arm]).cpu().numpy()
    (x0, y0), (x1, y1) = px.min(0), px.max(0)
    pad = margin * max(x1 - x0, y1 - y0) + 10
    H, W = cam.image_height, cam.image_width
    box = (max(0, int(y0 - pad)), max(0, int(x0 - pad)), min(H, int(y1 + pad)), min(W, int(x1 + pad)))
    outside = float(((px[:, 0] < 0) | (px[:, 0] >= W) | (px[:, 1] < 0) | (px[:, 1] >= H)).mean())
    return box, outside


def to_uint8(img):
    return (img.detach().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


# ======================================================================================= step: bind
def step_bind(cfg):
    banner("STEP bind", f"Build the explicit rig of {cfg.subject} from its Task 1 model")
    import torch
    plt = plt_module()
    res = cfg.paths["results"]
    sub("bind.1 Input: Task 1 model")
    show("canonical Gaussians", cfg.paths["ply"])
    if not check("Task 1 model exists", os.path.isfile(cfg.paths["ply"])):
        return False
    with torch.no_grad():
        scene, gs, pipe = t1.load_trained_scene(cfg)
        view = scene.getTestCameras()[0]
        rig = build_rig(gs, view)
    n = rig["xyz_c"].shape[0]
    show("number of Gaussians N", f"{n:,}")
    show("skeleton", f"{len(PARENTS)} SMPL joints, root = {JOINTS[0]}")
    show("learned networks used", "lweight_offset_decoder (weight correction), pose_decoder (pose correction)")

    sub("bind.2 Skinning weights w (N x 24)")
    w = rig["w"][0]
    ws = rig["w_smpl"][0]
    sums = w.sum(-1)
    ok = check("weights >= 0 and sum to 1 for every Gaussian", bool((w >= 0).all()) and
               float((sums - 1).abs().max()) < 1e-4, f"max |sum-1| = {float((sums - 1).abs().max()):.1e}")
    dom = w.argmax(-1).cpu().numpy()
    dom_smpl = ws.argmax(-1).cpu().numpy()
    n_inf = (w > 0.05).sum(-1).cpu().numpy()
    show("bones influencing a Gaussian (w > 0.05)", f"mean {n_inf.mean():.2f}, max {n_inf.max()}")
    show("|learned w - SMPL nearest-vertex w|", f"mean {float((w - ws).abs().sum(-1).mean()):.3f} (L1 per Gaussian)")
    show("dominant bone changed by learned offset", f"{np.mean(dom != dom_smpl) * 100:.1f}% of Gaussians")
    counts = np.bincount(dom, minlength=24)
    show("Gaussians per dominant bone (top 6)", ", ".join(f"{JOINTS[j]}:{counts[j]}" for j in np.argsort(-counts)[:6]))
    near = ((w[:, L_ELBOW] > 0.1) & (w[:, 16] > 0.1)).sum().item()
    show("Gaussians blending upper arm + forearm", f"{near} (the elbow zone used in the stress test)")

    sub("bind.3 Rest pose (T-pose) geometry")
    xT = rig["x_rest"][0].cpu().numpy()                          # rest pose, subject's shape
    J = rig["joints_rest"].cpu().numpy()
    detR = torch.det(rig["R_T"][0]).cpu().numpy()
    show("rest-pose Gaussians extent", f"{np.round(np.ptp(xT, 0).astype(float), 2).tolist()} m")
    show("joint positions (rest)", f"{J.shape}, pelvis {np.round(J[0].astype(float), 3).tolist()} m")
    show("det(canonical->rest linear part)", f"min {detR.min():.3f}, median {np.median(detR):.3f}, max {detR.max():.3f}")
    ok &= check("canonical->rest transform is invertible everywhere", bool(np.all(np.abs(detR) > 1e-3)))

    sub("bind.4 Save the rig and figures")
    torch.save({k: v.detach().cpu() if hasattr(v, "detach") else v for k, v in rig.items()},
               os.path.join(res, "rig.pt"))
    np.savez_compressed(os.path.join(res, "rig.npz"), xyz_canonical=rig["xyz_c"].cpu().numpy(), xyz_rest=xT,
                        weights=w.cpu().numpy(), weights_smpl=ws.cpu().numpy(), nearest_smpl_vertex=rig["vid"][0, :, 0].cpu().numpy(),
                        rest_linear=rig["R_T"][0].cpu().numpy(), joints_rest=J, parents=np.array(PARENTS))
    show("saved", "rig.pt (for the next steps), rig.npz (portable: numpy arrays)")

    xc = rig["xyz_c"].cpu().numpy()
    fig = plt.figure(figsize=(15, 5.5))
    for k, (title, pts, a, b) in enumerate([("canonical (big pose), front", xc, 0, 1),
                                            ("rest pose (T-pose), front", xT, 0, 1),
                                            ("rest pose, side", xT, 2, 1)]):
        ax = fig.add_subplot(1, 3, k + 1)
        ax.scatter(pts[:, a], pts[:, b], c=dom, cmap="tab20", s=0.4, vmin=0, vmax=23)
        if k > 0:
            for j, p in enumerate(PARENTS):
                if p >= 0:
                    ax.plot([J[p, a], J[j, a]], [J[p, b], J[j, b]], "k-", lw=1)
            ax.scatter(J[:, a], J[:, b], c="k", s=10)
        ax.set_title(title + "\ncolour = dominant bone; lines = skeleton" if k > 0 else title + "\ncolour = dominant bone")
        ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(os.path.join(res, "fig_rig_weights.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].hist(n_inf, bins=np.arange(0.5, n_inf.max() + 1.5), color="#5B8DB8", rwidth=0.85)
    ax[0].set_title("bones per Gaussian (w > 0.05)")
    ax[1].bar(range(24), counts, color="#5B8DB8"); ax[1].set_xticks(range(24))
    ax[1].set_xticklabels(JOINTS, rotation=90, fontsize=7); ax[1].set_title("Gaussians per dominant bone")
    welb = w[:, L_ELBOW].cpu().numpy()
    sc = ax[2].scatter(xT[:, 0], xT[:, 1], c=welb, cmap="magma", s=0.4)
    ax[2].set_aspect("equal"); ax[2].axis("off"); ax[2].set_title("weight of the L_elbow bone (forearm), rest pose")
    fig.colorbar(sc, ax=ax[2], fraction=0.03)
    fig.savefig(os.path.join(res, "fig_rig_weight_stats.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    show("saved", "fig_rig_weights.png, fig_rig_weight_stats.png")

    save_json(dict(subject=cfg.subject, num_gaussians=n, joints=24, bones_per_gaussian_mean=float(n_inf.mean()),
                   bones_per_gaussian_max=int(n_inf.max()), weight_change_l1_mean=float((w - ws).abs().sum(-1).mean()),
                   dominant_bone_changed_frac=float(np.mean(dom != dom_smpl)), elbow_zone_gaussians=int(near),
                   gaussians_per_bone={JOINTS[j]: int(counts[j]) for j in range(24)}),
              os.path.join(res, "rig_summary.json"))
    return finish("STEP bind", ok, "go to --step verify.")


# ======================================================================================= step: verify
def step_verify(cfg):
    banner("STEP verify", f"Does the explicit LBS rig reproduce GauHuman on {cfg.subject}?")
    import torch
    res = cfg.paths["results"]
    rig = load_rig(cfg)
    metric = image_metrics(cfg)
    with torch.no_grad():
        scene, gs, pipe = t1.load_trained_scene(cfg)
        views = scene.getTestCameras()[: cfg.max_views or None]
        bg = torch.zeros(3, device="cuda")

        sub("verify.1 Geometry: rig (LBS) vs GauHuman's own posing, every test frame")
        seen, err_pos, err_T = set(), [], []
        for v in views:
            if v.pose_id in seen:
                continue
            seen.add(v.pose_id)
            ref_world, ref_T, _ = gauhuman_reference(gs, v)
            ours = pose_rig(rig, gs, v.smpl_param, "lbs")
            err_pos.append(float((ours["x_w"] - ref_world).norm(dim=-1).max()))
            err_T.append(float((ours["transforms"] - ref_T).abs().max()))
        show("test frames compared", len(seen))
        show("max position difference", f"{max(err_pos) * 1000:.4f} mm")
        show("max transform difference", f"{max(err_T):.2e}")
        ok = check("rig positions match GauHuman (< 0.1 mm)", max(err_pos) < 1e-4)

        sub("verify.2 Images: render all test views with the rig (LBS)")
        rows = []
        for i, v in enumerate(views):
            img = render_view(gs, pipe, v, pose_rig(rig, gs, v.smpl_param, "lbs"), bg)
            p, s, l = metric(img, v.original_image[:3].cuda())
            rows.append((p, s, l))
        m = np.mean(rows, 0)
    show("views rendered", len(rows))
    show("rig (LBS)  PSNR / SSIM / LPIPS", f"{m[0]:.3f} / {m[1]:.4f} / {m[2]:.4f}")
    t1_eval = os.path.join(cfg.task1_results, "eval_stats.json")
    if os.path.isfile(t1_eval) and not cfg.max_views:
        ref = load_json(t1_eval)["official_render_py"]
        show("Task 1 (GauHuman) PSNR / SSIM / LPIPS", f"{ref['psnr']:.3f} / {ref['ssim']:.4f} / {ref['lpips']:.4f}")
        ok &= check("same quality as Task 1 (|dPSNR| < 0.05 dB)", abs(m[0] - ref["psnr"]) < 0.05,
                    f"dPSNR {m[0] - ref['psnr']:+.4f} dB")
    else:
        show("Task 1 comparison", "skipped (no Task 1 eval_stats.json, or --max_views used)")
    save_json(dict(subject=cfg.subject, frames=len(seen), max_pos_err_m=max(err_pos), max_transform_err=max(err_T),
                   views=len(rows), psnr=m[0], ssim=m[1], lpips=m[2]), os.path.join(res, "verify.json"))
    return finish("STEP verify", ok, "the rig is exact - go to --step stress.")


# ======================================================================================= step: stress
def stress_pose(base, test, angle_deg, rig):
    """Big (canonical) pose plus a rotation at one joint. Rotation axis in the joint's rest frame:
    twist = along the bone to the child joint; bend = perpendicular to it (elbow: about z; knee: about x)."""
    import torch
    name, j, child, kind, _ = test
    J = rig["joints_rest"]
    bone = (J[child] - J[j]) / (J[child] - J[j]).norm()
    if kind == "twist":
        axis = bone
    elif kind == "bend":
        axis = torch.linalg.cross(bone, torch.tensor([0.0, 1.0, 0.0], device=bone.device))
        axis = axis / axis.norm()
    else:
        axis = torch.tensor([1.0, 0.0, 0.0], device=bone.device)
    poses = base["poses_big"].clone().reshape(1, -1)
    poses[0, 3 * j:3 * j + 3] = poses[0, 3 * j:3 * j + 3] + np.deg2rad(angle_deg) * axis
    return {"poses": poses, "shapes": base["shapes"], "R": base["R"], "Th": base["Th"]}


def zone(rig, j):
    """Gaussians in the blend zone of joint j: weight on both the joint's bone and its parent's bone."""
    w = rig["w"][0]
    return ((w[:, j] > 0.1) & (w[:, PARENTS[j]] > 0.1)).nonzero().squeeze(-1)


def stress_metrics(posed, rest, idx, edges, test, rig):
    """volume ratio |det L| / |det L_rest|, limb radius ratio (twist only), neighbour drift |l/l0 - 1|."""
    import torch
    vol = (torch.det(posed["L"][idx]).abs() / torch.det(rest["L"][idx]).abs()).mean().item()
    a, b = edges
    l0 = (rest["x_s"][a] - rest["x_s"][b]).norm(dim=-1)
    l1 = (posed["x_s"][a] - posed["x_s"][b]).norm(dim=-1)
    drift = ((l1 / l0.clamp_min(1e-6)) - 1).abs().mean().item()
    radius = float("nan")
    if test[3] == "twist":
        _, j, child, _, _ = test

        def axis_radius(p):
            Jr = rig["joints_rest"]
            pj = p["A"][j, :3, :3] @ Jr[j] + p["A"][j, :3, 3]
            pc = p["A"][child, :3, :3] @ Jr[child] + p["A"][child, :3, 3]
            d = (pc - pj) / (pc - pj).norm()
            v = p["x_s"][idx] - pj
            return (v - (v @ d)[:, None] * d).norm(dim=-1)
        radius = (axis_radius(posed) / axis_radius(rest).clamp_min(1e-6)).mean().item()
    return vol, radius, drift


def step_stress(cfg):
    banner("STEP stress", f"Rigging stress test on {cfg.subject}: twist and bend, LBS vs DQS")
    import imageio.v2 as imageio
    import torch
    plt = plt_module()
    res = cfg.paths["results"]
    rig = load_rig(cfg)
    with torch.no_grad():
        scene, gs, pipe = t1.load_trained_scene(cfg)
        cam = scene.getTrainCameras()[0]                      # training camera (front view), frame 0
        base = dict(poses_big=cam.big_pose_smpl_param["poses"], shapes=cam.smpl_param["shapes"],
                    R=cam.smpl_param["R"], Th=cam.smpl_param["Th"])
        bg = torch.ones(3, device="cuda")
        results, csv_rows = {}, []
        for test in STRESS_TESTS:
            name, j, child, kind, amax = test
            idx = zone(rig, j)
            sub(f"stress.{name}: joint {JOINTS[j]}, {kind}, 0..{amax} deg, {len(idx)} Gaussians in the joint zone")
            pts = rig["x_T"][0][idx]
            k = min(7, len(idx))
            nb = neighbours(pts, k)                               # (M,k), first column = the point itself
            a = idx.repeat_interleave(k - 1)
            b = idx[nb[:, 1:].reshape(-1)]
            angles = list(range(0, amax + 1, 15))
            out = {m: dict(vol=[], radius=[], drift=[]) for m in ("lbs", "dqs")}
            for method in ("lbs", "dqs"):
                rest = pose_rig(rig, gs, stress_pose(base, test, 0, rig), method, pose_correction=False)
                for ang in angles:
                    posed = pose_rig(rig, gs, stress_pose(base, test, ang, rig), method, pose_correction=False)
                    vol, rad, drift = stress_metrics(posed, rest, idx, (a, b), test, rig)
                    out[method]["vol"].append(vol); out[method]["radius"].append(rad); out[method]["drift"].append(drift)
                    csv_rows.append(dict(test=name, method=method, angle=ang, volume_ratio=vol, radius_ratio=rad, neighbour_drift=drift))
            for method in ("lbs", "dqs"):
                o = out[method]
                show(f"{method.upper()} at {angles[-1]} deg",
                     f"volume x{o['vol'][-1]:.3f}  radius x{o['radius'][-1]:.3f}  drift {o['drift'][-1] * 100:.1f}%"
                     if kind == "twist" else f"volume x{o['vol'][-1]:.3f}  drift {o['drift'][-1] * 100:.1f}%")
            results[name] = dict(angles=angles, **out)

        sub("stress.render Close-up renders of the elbow twist (front camera)")
        test = STRESS_TESTS[0]
        idx = zone(rig, test[1])
        frames, grid = [], {}
        for ang in list(range(0, 181, 15)) + list(range(165, -1, -15)):
            row = []
            for method in ("lbs", "dqs"):
                posed = pose_rig(rig, gs, stress_pose(base, test, ang, rig), method, pose_correction=False)
                img = render_view(gs, pipe, cam, posed, bg, use_bound_mask=False)
                if not frames and method == "lbs":
                    box, outside = arm_crop_box(cam, posed, rig)
                    show("close-up box (top, left, bottom, right) px", box)
                    show("arm Gaussians outside the camera image", f"{outside * 100:.1f}%")
                    if outside > 0.01:
                        print("   note: part of the arm is outside this camera's image, so it cannot be shown")
                crop = to_uint8(img)[box[0]:box[2], box[1]:box[3]]
                row.append(crop)
                if ang in (0, 90, 180) and len(frames) < 13:
                    grid[(ang, method)] = crop
            frames.append(np.concatenate(row, 1))
    imageio.mimsave(os.path.join(res, "stress_elbow_twist.gif"), frames, duration=0.15)
    fig, axs = plt.subplots(3, 2, figsize=(7, 10))
    for r, ang in enumerate((0, 90, 180)):
        for c, method in enumerate(("lbs", "dqs")):
            axs[r, c].imshow(grid[(ang, method)]); axs[r, c].axis("off")
            axs[r, c].set_title(f"{method.upper()}, elbow twist {ang} deg", fontsize=10)
    fig.savefig(os.path.join(res, "fig_stress_twist_renders.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(len(STRESS_TESTS), 3, figsize=(15, 3.6 * len(STRESS_TESTS)))
    for r, (name, *_rest) in enumerate(STRESS_TESTS):
        R_ = results[name]
        for c, (key, label) in enumerate([("vol", "Gaussian volume ratio (1 = kept)"),
                                          ("radius", "limb radius ratio (1 = kept)"),
                                          ("drift", "neighbour drift |l/l0 - 1|")]):
            ax = axs[r, c]
            if name != "elbow_twist" and key == "radius":
                ax.axis("off"); continue
            for method, col in (("lbs", "#c0392b"), ("dqs", "#1f4e79")):
                ax.plot(R_["angles"], R_[method][key], "o-", ms=3, color=col, label=method.upper())
            ax.set_title(f"{name}: {label}", fontsize=10); ax.set_xlabel("angle (deg)"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(res, "fig_stress_curves.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    with open(os.path.join(res, "stress_metrics.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        wr.writeheader(); wr.writerows(csv_rows)
    show("saved", "fig_stress_curves.png, fig_stress_twist_renders.png, stress_elbow_twist.gif, stress_metrics.csv")

    sub("stress.checks")
    tw = results["elbow_twist"]
    ok = check("DQS keeps Gaussian volume under twist (within 2%)", abs(tw["dqs"]["vol"][-1] - 1) < 0.02,
               f"DQS x{tw['dqs']['vol'][-1]:.3f}")
    check("LBS loses volume under twist (candy-wrapper reproduced; informational)", tw["lbs"]["vol"][-1] < 0.9,
          f"LBS x{tw['lbs']['vol'][-1]:.3f}")
    check("DQS keeps the limb radius better than LBS under twist (informational)",
          tw["dqs"]["radius"][-1] > tw["lbs"]["radius"][-1],
          f"DQS x{tw['dqs']['radius'][-1]:.3f} vs LBS x{tw['lbs']['radius'][-1]:.3f}")
    save_json(dict(subject=cfg.subject, tests=results), os.path.join(res, "stress.json"))
    return finish("STEP stress", ok, "go to --step compare.")


def neighbours(pts, k):
    """k nearest neighbours of pts among themselves, with the KNN module GauHuman uses (first = the point itself)."""
    import knn_cuda
    _, nb = knn_cuda.KNN(k=k, transpose_mode=True)(pts[None], pts[None])
    return nb[0]


# ======================================================================================= step: compare
def step_compare(cfg):
    banner("STEP compare", f"DQS rig vs LBS rig on {cfg.subject}'s held-out views")
    import torch
    plt = plt_module()
    res = cfg.paths["results"]
    rig = load_rig(cfg)
    metric = image_metrics(cfg)
    rows, examples = [], []
    timing = {"lbs": [], "dqs": []}
    with torch.no_grad():
        scene, gs, pipe = t1.load_trained_scene(cfg)
        views = scene.getTestCameras()[: cfg.max_views or None]
        bg = torch.zeros(3, device="cuda")
        for i, v in enumerate(views):
            out = {}
            for method in ("lbs", "dqs"):
                torch.cuda.synchronize(); t0 = time.time()
                posed = pose_rig(rig, gs, v.smpl_param, method)
                torch.cuda.synchronize(); timing[method].append(time.time() - t0)
                out[method] = render_view(gs, pipe, v, posed, bg)
            gt = v.original_image[:3].cuda()
            pl, sl, ll = metric(out["lbs"], gt)
            pd, sd, ld = metric(out["dqs"], gt)
            diff = (out["lbs"] - out["dqs"]).abs().max().item()
            rows.append(dict(index=i, pose_id=v.pose_id, psnr_lbs=pl, psnr_dqs=pd, ssim_lbs=sl, ssim_dqs=sd,
                             lpips_lbs=ll, lpips_dqs=ld, max_pixel_diff=diff))
            if len(examples) < 4 and i % max(1, len(views) // 4) == 0:
                examples.append((to_uint8(gt), to_uint8(out["lbs"]), to_uint8(out["dqs"])))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("index", "pose_id")}
    sub("compare.1 Quality on held-out views (same split as Task 1)")
    show("views", len(rows))
    show("LBS rig  PSNR / SSIM / LPIPS", f"{mean['psnr_lbs']:.3f} / {mean['ssim_lbs']:.4f} / {mean['lpips_lbs']:.4f}")
    show("DQS rig  PSNR / SSIM / LPIPS", f"{mean['psnr_dqs']:.3f} / {mean['ssim_dqs']:.4f} / {mean['lpips_dqs']:.4f}")
    show("difference DQS - LBS", f"PSNR {mean['psnr_dqs'] - mean['psnr_lbs']:+.3f} dB, "
                                 f"LPIPS {mean['lpips_dqs'] - mean['lpips_lbs']:+.4f}")
    show("largest pixel difference between the two", f"{max(r['max_pixel_diff'] for r in rows):.3f}")
    check("DQS keeps held-out-view quality (dPSNR > -0.3 dB; informational - the model was trained with LBS)",
          mean["psnr_dqs"] - mean["psnr_lbs"] > -0.3)
    ok = len(rows) > 0

    sub("compare.2 Posing time per frame (skinning only, GPU-synchronised)")
    t_l, t_d = np.median(timing["lbs"]) * 1000, np.median(timing["dqs"]) * 1000
    show("LBS / DQS", f"{t_l:.2f} ms / {t_d:.2f} ms (median)")

    with open(os.path.join(res, "compare_per_view.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    fig, axs = plt.subplots(len(examples), 4, figsize=(12, 3.2 * len(examples)))
    for r, (g, l, d) in enumerate(examples):
        for c, (img, title) in enumerate([(g, "ground truth"), (l, "LBS rig"), (d, "DQS rig"),
                                          (np.abs(l.astype(int) - d.astype(int)).mean(-1), "|LBS - DQS| x5")]):
            axs[r, c].imshow(img * 5 if c == 3 else img, cmap="inferno" if c == 3 else None, vmin=0, vmax=255)
            axs[r, c].axis("off"); axs[r, c].set_title(title, fontsize=9)
    fig.savefig(os.path.join(res, "fig_compare_views.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    show("saved", "compare_per_view.csv, fig_compare_views.png")
    save_json(dict(subject=cfg.subject, views=len(rows), mean=mean, pose_ms_lbs=t_l, pose_ms_dqs=t_d),
              os.path.join(res, "compare.json"))
    return finish("STEP compare", ok, "go to --step summary.")


# ======================================================================================= step: summary
def step_summary(cfg):
    banner("STEP summary", "Task 2 results over all subjects")
    root = os.path.abspath(os.path.dirname(cfg.paths["results"]))
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "my_*"))):
        s = os.path.basename(d)
        need = ["rig_summary.json", "verify.json", "stress.json", "compare.json"]
        if not all(os.path.isfile(os.path.join(d, f)) for f in need):
            print(f"   skipping {s}: not all of bind / verify / stress / compare done")
            continue
        rs, vf, st, cp = (load_json(os.path.join(d, f)) for f in need)
        tw = st["tests"]["elbow_twist"]
        kn = st["tests"]["knee_bend"]
        rows.append(dict(subject=s, gaussians=rs["num_gaussians"], bones_per_gaussian=rs["bones_per_gaussian_mean"],
                         verify_err_mm=vf["max_pos_err_m"] * 1000, psnr_lbs=cp["mean"]["psnr_lbs"],
                         psnr_dqs=cp["mean"]["psnr_dqs"], lpips_lbs=cp["mean"]["lpips_lbs"], lpips_dqs=cp["mean"]["lpips_dqs"],
                         twist_vol_lbs=tw["lbs"]["vol"][-1], twist_vol_dqs=tw["dqs"]["vol"][-1],
                         twist_radius_lbs=tw["lbs"]["radius"][-1], twist_radius_dqs=tw["dqs"]["radius"][-1],
                         twist_drift_lbs=tw["lbs"]["drift"][-1], twist_drift_dqs=tw["dqs"]["drift"][-1],
                         knee_drift_lbs=kn["lbs"]["drift"][-1], knee_drift_dqs=kn["dqs"]["drift"][-1],
                         pose_ms_lbs=cp["pose_ms_lbs"], pose_ms_dqs=cp["pose_ms_dqs"]))
    if not rows:
        return check("at least one finished subject", False)
    keys = [k for k in rows[0] if k != "subject"]
    mean = {"subject": f"mean ({len(rows)})", **{k: float(np.mean([r[k] for r in rows])) for k in keys}}
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows + [mean])
    md = ["## Task 2 - Rigging the canonical Gaussians to the SMPL skeleton", "",
          "Rig check: the explicit LBS rig reproduces GauHuman's posing (max position error) and its held-out-view quality.",
          "Stress test: elbow twisted 180 deg, knee bent 150 deg from the canonical pose (no pose correction).", "",
          "| Subject | max rig error (mm) | PSNR LBS | PSNR DQS | Twist volume LBS | Twist volume DQS | Twist radius LBS | "
          "Twist radius DQS | Twist drift LBS | Twist drift DQS | Knee drift LBS | Knee drift DQS |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows + [mean]:
        md.append(f"| {r['subject']} | {r['verify_err_mm']:.4f} | {r['psnr_lbs']:.2f} | {r['psnr_dqs']:.2f} | "
                  f"{r['twist_vol_lbs']:.3f} | {r['twist_vol_dqs']:.3f} | {r['twist_radius_lbs']:.3f} | {r['twist_radius_dqs']:.3f} | "
                  f"{r['twist_drift_lbs'] * 100:.1f}% | {r['twist_drift_dqs'] * 100:.1f}% | {r['knee_drift_lbs'] * 100:.1f}% | "
                  f"{r['knee_drift_dqs'] * 100:.1f}% |")
    md += ["", "Volume / radius ratio: 1.000 = preserved. Drift: mean relative change in distance between neighbouring Gaussians."]
    with open(os.path.join(root, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    sub("summary.1 Table")
    print("\n".join("   " + line for line in md[4:]))
    show("saved", f"{root}/summary.csv, summary.md")
    return finish("STEP summary", True, "paste summary.md into the report's Task 2 section.")


# ======================================================================================= command line
STEPS = {"bind": step_bind, "verify": step_verify, "stress": step_stress, "compare": step_compare, "summary": step_summary}


def main():
    ap = argparse.ArgumentParser(description="Task 2: rig the canonical Gaussians to SMPL (LBS and DQS)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--step", required=True, choices=list(STEPS) + ["all"])
    ap.add_argument("--subject", default="my_377")
    ap.add_argument("--gauhuman", default=os.path.join(HERE, "GauHuman"))
    ap.add_argument("--results", default=os.path.join(HERE, "results", "task2"))
    ap.add_argument("--task1_results", default=os.path.join(HERE, "results", "task1"))
    ap.add_argument("--iterations", type=int, default=1200, help="which Task 1 model to load")
    ap.add_argument("--max_views", type=int, default=0, help="verify/compare: only the first N test views (0 = all)")
    a = ap.parse_args()
    cfg = make_cfg(a)
    for name in (list(STEPS) if a.step == "all" else [a.step]):
        if not STEPS[name](cfg):
            sys.exit(f"\nStopped at step '{name}'.")


if __name__ == "__main__":
    main()