"""
Task 3 - Animation with motions not seen in training (Problem Statement 2)
==========================================================================

Drives the rigged Gaussians of Task 2 with new motions and measures how well they hold together:
    - held-out poses WITH ground truth : ZJU-MoCap frames >= 500 (the person kept moving after the training
                                        frames 0..495), seen by all 23 cameras -> PSNR / SSIM / LPIPS, mask IoU
    - AMASS motions (no ground truth)  : neighbour drift (do nearby Gaussians stay together?), tearing,
                                        volume loss, holes and floaters against the SMPL silhouette, FPS

Rig variants compared (training-free: all use the same Task 1 model and Task 2 rig):
    gauhuman    baseline = GauHuman's own LBS + its learned pose correction (exactly Task 1 / Task 2 verify)
    lbs_nopc    LBS without the learned pose correction            -> does the pose MLP help on unseen poses?
    lbs_smooth  LBS with neighbour-smoothed skinning weights        -> effect of smoothing alone
    dqs         Task 2 DQS (forward DQS, canonical->rest with LBS)  -> effect of DQS alone
    dqs_c       consistent DQS: canonical->rest ALSO with DQS, so the rig is rigid both ways
    ours        consistent DQS + neighbour-smoothed weights         -> the proposed method
Neighbour-smoothed weights: w~_i = sum_k a_ik w_k / sum_k a_ik over the K nearest canonical Gaussians,
a_ik = exp(-d_ik^2 / 2 sigma^2), sigma^2 = median squared neighbour distance (one pass). Neighbouring
Gaussians then follow almost the same bones, so they cannot drift apart under a new motion.

Steps (each prints its inputs, outputs and PASS/FAIL checks; results in results/task3/<subject>/):
    motions   ZJU held-out poses + AMASS clips in ZJU/SMPL format; how far each pose is from the training poses
    rigs      build the six rig variants; check weights, canonical reproduction and volume of each
    heldout   held-out poses (ground truth) and held-out views (Task 1 split) for every variant
    animate   AMASS clips for every variant: drift, tearing, volume, holes / floaters, FPS; figures and GIFs
    summary   tables over all subjects: main result (baseline vs ours) and the ablation of every variant

Usage (same folder as task1_canonical_3dgs.py, task2_rigging.py and GauHuman/; Tasks 1 and 2 done for the subject):
    python task3_animation.py --step motions --subject my_377 --amass /path/to/AMASS/CMU/01/01_01_poses.npz /path/...
    python task3_animation.py --step rigs    --subject my_377
    python task3_animation.py --step heldout --subject my_377
    python task3_animation.py --step animate --subject my_377
    python task3_animation.py --step summary
--amass also takes a folder: the first --max_clips motion files found in it are used.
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
import task1_canonical_3dgs as t1  # noqa: E402  (Config, printing, GauHuman loading, data helpers)
import task2_rigging as t2  # noqa: E402         (rig maths: pose_rig, dqs, posedir_offsets, metrics, ...)
from task1_canonical_3dgs import banner, check, finish, load_json, plt_module, save_json, show, sub  # noqa: E402

JOINTS, PARENTS = t1.JOINTS, t2.PARENTS
BODY_JOINTS = list(range(1, 22))          # joints compared for pose novelty (AMASS has no SMPL hand joints)
TEAR_RATIO = 1.5                          # an edge stretched to > 1.5x its canonical length counts as torn
VOLUME_LOSS = 0.8                         # a Gaussian with |det| < 0.8 lost more than 20% of its volume

# name: (label, forward skinning, canonical->rest inverse, smoothed weights, learned pose correction)
VARIANTS = {
    "gauhuman":   ("GauHuman baseline (LBS)",       "lbs", "lbs", False, True),
    "lbs_nopc":   ("LBS, no pose correction",       "lbs", "lbs", False, False),
    "lbs_smooth": ("LBS + smoothed weights",        "lbs", "lbs", True, True),
    "dqs":        ("DQS (Task 2, LBS inverse)",     "dqs", "lbs", False, True),
    "dqs_c":      ("consistent DQS",                "dqs", "dqs", False, True),
    "ours":       ("consistent DQS + smoothed w",   "dqs", "dqs", True, True),
}
BASELINE, OURS = "gauhuman", "ours"
EXAMPLE_CAMS = [0, 8, 16]                 # cameras shown in the held-out-pose figure (one per held-out frame)
COLOURS = {"gauhuman": "#c0392b", "lbs_nopc": "#e59866", "lbs_smooth": "#a569bd", "dqs": "#5dade2",
           "dqs_c": "#2e86c1", "ours": "#1e8449"}


def make_cfg(a):
    """Task 1 Config pointed at results/task3; Task 1 and Task 2 outputs are read from their own folders."""
    cfg = t1.Config(subject=a.subject, gauhuman=a.gauhuman, results=a.results, iterations=a.iterations)
    cfg.task1_results = os.path.join(os.path.abspath(a.task1_results), a.subject)
    cfg.task2_results = os.path.join(os.path.abspath(a.task2_results), a.subject)
    cfg.a = a
    cfg.variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    for v in cfg.variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant '{v}' (choose from {', '.join(VARIANTS)})")
    if BASELINE not in cfg.variants:
        cfg.variants.insert(0, BASELINE)
    os.makedirs(os.path.join(cfg.paths["results"], "motions"), exist_ok=True)
    return cfg


class GpuStep:
    """Wall time and peak PyTorch GPU memory of one step (for the compute table of the report)."""
    def __init__(self):
        import torch
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time()

    def done(self):
        import torch
        out = dict(minutes=(time.time() - self.t0) / 60, peak_vram_GB=torch.cuda.max_memory_allocated() / 1e9)
        show("step time / peak GPU memory (PyTorch)", f"{out['minutes']:.1f} min / {out['peak_vram_GB']:.2f} GB")
        return out


# ======================================================================================= data and motions
def zju_param(cfg, frame):
    """The subject's SMPL parameters of one ZJU frame: poses (1,72), shapes (1,10), Rh (1,3), Th (1,3)."""
    return np.load(os.path.join(cfg.paths["data"], "smpl_params", f"{frame}.npy"), allow_pickle=True).item()


def heldout_frames(cfg):
    """ZJU frames after the training range (>= 500, every 30th) whose images and SMPL files exist."""
    annots = t1.load_annots(cfg)
    ims, _, _, novel = t1.split_image_lists(annots)
    frames = sorted({f for f, _, _ in novel})
    ok = [f for f in frames if os.path.isfile(os.path.join(cfg.paths["data"], "smpl_params", f"{f}.npy"))
          and all(os.path.isfile(os.path.join(cfg.paths["data"], ims[f][v])) for v in range(len(ims[f])))]
    return ok, len(ims[0])


def train_frames(cfg):
    annots = t1.load_annots(cfg)
    return t1.frame_indices(len(annots["ims"]), **t1.TRAIN_FRAMES)


def find_amass_files(paths, max_clips):
    """AMASS motion files (.npz with 'poses') from files or folders, sorted, at most max_clips."""
    files = []
    for p in paths or []:
        files += sorted(glob.glob(os.path.join(p, "**", "*.npz"), recursive=True)) if os.path.isdir(p) else [p]
    out = []
    for f in files:
        try:
            if "poses" in np.load(f, allow_pickle=True).files:
                out.append(f)
        except Exception:                                               # unreadable file: skip it
            pass
        if len(out) >= max_clips:
            break
    return out


def clip_name(path):
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return f"{parent}_{os.path.splitext(os.path.basename(path))[0]}".replace(" ", "_")


def amass_to_zju(path, ref, smpl, fps_out, max_frames, root="inplace"):
    """One AMASS clip (SMPL+H or SMPL-X 'poses') -> ZJU/EasyMocap SMPL parameters of the trained subject.
    Body joints 1..21 come from AMASS, SMPL's hand joints 22-23 stay 0, the body SHAPE is the subject's
    (its Gaussians fit that body), and the placement comes from ZJU training frame 0 so the person stays
    where the cameras look: 'inplace' keeps frame 0's position and facing, 'follow' adds the clip's own
    turning and travel relative to its first frame. Convention: x_world = R(Rh) x + Th."""
    d = np.load(path, allow_pickle=True)
    fps_in = float(d["mocap_framerate"] if "mocap_framerate" in d.files else d["mocap_frame_rate"])
    step = max(1, int(round(fps_in / fps_out)))
    poses_in, trans = d["poses"][::step], d["trans"][::step]
    if max_frames:
        poses_in, trans = poses_in[:max_frames], trans[:max_frames]
    shapes = np.asarray(ref["shapes"], np.float32).reshape(1, 10)
    _, j0 = smpl(np.zeros(72, np.float32), shapes.reshape(-1))
    J0 = j0[0].astype(np.float64)                                       # subject's pelvis, zero pose
    R_ref = t1.rodrigues(ref["Rh"]) @ t1.rodrigues(np.asarray(ref["poses"]).reshape(-1)[:3])
    p_ref = t1.rodrigues(ref["Rh"]) @ J0 + np.asarray(ref["Th"], np.float64).reshape(3)
    R0 = t1.rodrigues(poses_in[0, :3])
    n = len(poses_in)
    poses = np.zeros((n, 72), np.float32)
    poses[:, 3:66] = poses_in[:, 3:66]
    Rh, Th = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
    for i in range(n):
        if root == "follow":
            R_w = R_ref @ R0.T @ t1.rodrigues(poses_in[i, :3])
            p = p_ref + R_ref @ R0.T @ (trans[i] - trans[0])
        else:
            R_w, p = R_ref, p_ref
        Rh[i] = cv2_rotvec(R_w)
        Th[i] = p - R_w @ J0
    return dict(poses=poses, shapes=shapes, Rh=Rh, Th=Th, fps=fps_in / step, source=path, step=step)


def cv2_rotvec(R):
    import cv2
    return cv2.Rodrigues(np.asarray(R, np.float64))[0].reshape(3)


def rotmats(poses):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(poses, np.float64).reshape(-1, 3)).as_matrix().reshape(len(poses), 24, 3, 3)


def pose_distance_deg(P, Q, joints=BODY_JOINTS):
    """For each pose in P: mean joint-rotation angle (degrees) to the NEAREST pose in Q (body joints 1-21)."""
    A, B = rotmats(P)[:, joints], rotmats(Q)[:, joints]
    out = []
    for i in range(0, len(A), 64):                                      # chunks keep memory small
        tr = np.einsum("njab,mjab->nmj", A[i:i + 64], B)                 # trace(R_a^T R_b)
        ang = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))).mean(-1)
        out.append(ang.min(1))
    return np.concatenate(out)


def load_motions(cfg, kind=None):
    path = os.path.join(cfg.paths["results"], "motions.json")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found - run --step motions first")
    ms = load_json(path)["motions"]
    out = []
    for m in ms:
        if kind and m["kind"] != kind:
            continue
        d = np.load(m["file"], allow_pickle=True)
        out.append(dict(m, **{k: d[k] for k in d.files}))
    return out


# ======================================================================================= cameras
def zju_cameras(cfg, dataset, frames, views):
    """GauHuman Camera objects (images on the GPU) for any frames / cameras; see zju_camera_infos."""
    from utils.camera_utils import cameraList_from_camInfos
    infos, keys = zju_camera_infos(cfg, bool(dataset.white_background), frames, views)
    out = cameraList_from_camInfos(infos, 1.0, dataset)
    for c, (f, v) in zip(out, keys):
        c.frame, c.cam_index = f, v
    return out


def zju_camera_infos(cfg, white, frames, views):
    """GauHuman CameraInfo records for ANY frames / cameras of the subject. Built line by line as GauHuman's
    readCamerasZJUMoCapRefine (scene/dataset_readers.py) builds its test cameras: undistort, half resolution,
    background removed with the mask, 3D-box mask from that frame's SMPL vertices. GauHuman's reader only
    loads its fixed train/test frames, so held-out poses (frames >= 500) need this; heldout.1 checks it
    against GauHuman's own test camera."""
    t1.enter_gauhuman(cfg)
    from scene import dataset_readers as dr
    path = cfg.paths["data_rel"]
    annots = np.load(os.path.join(path, "annots.npy"), allow_pickle=True).item()
    cams, ims = annots["cams"], annots["ims"]
    smpl_model = dr.SMPL(sex="neutral", model_dir="assets/SMPL_NEUTRAL_renderpeople.pkl")
    big = dict(R=np.eye(3).astype(np.float32), Th=np.zeros((1, 3), np.float32),
               shapes=np.zeros((1, 10), np.float32), poses=t1.big_pose()[None].astype(np.float32))
    big_xyz, _ = smpl_model(big["poses"], big["shapes"].reshape(-1))
    big_xyz = (np.matmul(big_xyz, big["R"].transpose()) + big["Th"]).astype(np.float32)
    big_bound = np.stack([big_xyz.min(0) - 0.05, big_xyz.max(0) + 0.05], 0)
    infos, keys = [], []
    for f in frames:
        for v in views:
            rel = ims[f]["ims"][v]
            image_path = os.path.join(path, rel.replace("\\", "/"))
            image = np.array(dr.imageio.imread(image_path).astype(np.float32) / 255.)
            msk = dr.imageio.imread(image_path.replace("images", "mask").replace("jpg", "png"))
            msk = (msk != 0).astype(np.uint8)
            K, D = np.array(cams["K"][v]), np.array(cams["D"][v])
            R, T = np.array(cams["R"][v]), np.array(cams["T"][v]) / 1000.
            image, msk = dr.cv2.undistort(image, K, D), dr.cv2.undistort(msk, K, D)
            image[msk == 0] = 1 if white else 0
            w2c = np.eye(4)
            w2c[:3, :3], w2c[:3, 3:4] = R, T
            H, W = int(image.shape[0] * 0.5), int(image.shape[1] * 0.5)
            image = dr.cv2.resize(image, (W, H), interpolation=dr.cv2.INTER_AREA)
            msk = dr.cv2.resize(msk, (W, H), interpolation=dr.cv2.INTER_NEAREST)
            K[:2] = K[:2] * 0.5
            image = dr.Image.fromarray(np.array(image * 255.0, dtype=np.uint8), "RGB")
            i = int(os.path.basename(image_path)[:-4])
            xyz = np.load(os.path.join(path, "smpl_vertices", f"{i}.npy")).astype(np.float32)
            sp = np.load(os.path.join(path, "smpl_params", f"{i}.npy"), allow_pickle=True).item()
            sp["R"] = dr.cv2.Rodrigues(sp["Rh"])[0].astype(np.float32)
            for k in ("Th", "shapes", "poses"):
                sp[k] = sp[k].astype(np.float32)
            bound = np.stack([xyz.min(0) - 0.05, xyz.max(0) + 0.05], 0)
            bmask = dr.get_bound_2d_mask(bound, K, w2c[:3], image.size[1], image.size[0])
            infos.append(dr.CameraInfo(
                uid=len(infos), pose_id=f, R=np.transpose(w2c[:3, :3]), T=w2c[:3, 3], K=K,
                FovY=dr.focal2fov(K[1, 1], image.size[1]), FovX=dr.focal2fov(K[0, 0], image.size[0]),
                image=image, image_path=image_path, image_name=rel.split(".")[0],
                bkgd_mask=dr.Image.fromarray(np.array(msk * 255.0, dtype=np.uint8)),
                bound_mask=dr.Image.fromarray(np.array(bmask * 255.0, dtype=np.uint8)),
                width=image.size[0], height=image.size[1], smpl_param=sp, world_vertex=xyz, world_bound=bound,
                big_pose_smpl_param=big, big_pose_world_vertex=big_xyz, big_pose_world_bound=big_bound))
            keys.append((f, v))
    return infos, keys


def smpl_param_cuda(poses, shapes, Rh, Th):
    """One pose as the dict GauHuman's functions take (tensors on the GPU)."""
    import torch
    R = t1.rodrigues(np.asarray(Rh).reshape(3)).astype(np.float32)
    f = lambda x, s: torch.tensor(np.asarray(x, np.float32).reshape(s), device="cuda")  # noqa: E731
    return dict(poses=f(poses, (1, 72)), shapes=f(shapes, (1, 10)), R=f(R, (3, 3)), Th=f(Th, (1, 3)))


# ======================================================================================= rig variants
def load_task2_rig(cfg, gs):
    import torch
    path = os.path.join(cfg.task2_results, "rig.pt")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found - run task2_rigging.py --step bind --subject {cfg.subject} first")
    rig = {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in torch.load(path).items()}
    same = rig["xyz_c"].shape == gs.get_xyz.shape and float((rig["xyz_c"] - gs.get_xyz).abs().max()) < 1e-6
    if not same:
        raise SystemExit("Task 2 rig.pt belongs to a different Task 1 model - rerun task2_rigging.py --step bind")
    return rig


def smooth_weights(xyz, w, k):
    """Neighbour-smoothed skinning weights: Gaussian-kernel average of w over the k nearest canonical
    neighbours (the point itself included). Convex combination, so weights stay >= 0 and sum to 1."""
    import torch
    nb = t2.neighbours(xyz, k + 1)                                      # (N, k+1), column 0 = itself
    d2 = ((xyz[nb] - xyz[:, None]) ** 2).sum(-1)
    sigma2 = d2[:, 1:].median().clamp_min(1e-12)
    a = torch.exp(-d2 / (2 * sigma2))
    ws = (a[..., None] * w[nb]).sum(1) / a.sum(1, keepdim=True)
    return ws / ws.sum(-1, keepdim=True), float(sigma2.sqrt())


def variant_rig(base, gs, view, w, inverse):
    """Rig with weights w whose canonical -> rest mapping uses LBS (as GauHuman / Task 2) or DQS.
    With the DQS inverse every Gaussian is moved rigidly to the rest pose, so posing it back to the big
    pose with DQS gives exactly the canonical Gaussians (and no volume change on the way)."""
    import torch
    gm, _ = t2.gh()
    smpl = gs.SMPL_NEUTRAL
    xc = base["xyz_c"]
    A_big = gm.get_transform_params_torch(smpl, view.big_pose_smpl_param)[0][0]          # (24,4,4)
    rot_big = gm.batch_rodrigues(view.big_pose_smpl_param["poses"].view(-1, 3)).view(1, -1, 3, 3)
    if inverse == "lbs":
        M = (w @ A_big.reshape(24, 16)).reshape(-1, 4, 4)
        R_T = torch.inverse(M[:, :3, :3].float())
        x_T = torch.matmul(R_T, (xc - M[:, :3, 3])[..., None]).squeeze(-1)
    else:
        rot, t = t2.dqs(A_big, w)
        R_T = rot.transpose(1, 2)
        x_T = torch.matmul(R_T, (xc - t)[..., None]).squeeze(-1)
    x_T = x_T - t2.posedir_offsets(smpl, rot_big, base["vid"])[0]
    rig = dict(base)
    rig.update(w=w[None], R_T=R_T[None], x_T=x_T[None])
    return rig


def build_variants(cfg, gs, view, names=None):
    """{name: (rig, spec)} for the requested variants, all from the Task 2 rig and the same Task 1 model."""
    base = load_task2_rig(cfg, gs)
    w0 = base["w"][0]
    ws, sigma = smooth_weights(base["xyz_c"], w0, cfg.a.smooth_k)
    out = {}
    for name in names or cfg.variants:
        label, fwd, inv, smooth, pc = VARIANTS[name]
        rig = variant_rig(base, gs, view, ws if smooth else w0, inv)
        out[name] = (rig, dict(label=label, method=fwd, inverse=inv, smooth=smooth, pose_correction=pc))
    return out, base, ws, sigma


def pose_variant(variant, gs, param):
    rig, spec = variant
    return t2.pose_rig(rig, gs, param, spec["method"], pose_correction=spec["pose_correction"])


# ======================================================================================= metrics
def render_full(gs, pipe, view, posed, bg, bound=True):
    """Image (3,H,W) and alpha (H,W). bound=True: outside the frame's 3D box set to background, as render.py."""
    import torch
    from gaussian_renderer import render
    out = render(view, gs, pipe, bg, transforms=posed["transforms"], translation=posed["translation"])
    img = out["render"]
    alpha = out["render_alpha"].reshape(img.shape[1], img.shape[2]).clone()
    if bound:
        m = view.bound_mask[0] == 0
        img.permute(1, 2, 0)[m] = 0 if bg.sum().item() == 0 else 1
        alpha[m] = 0
    return torch.clamp(img, 0, 1), alpha.clamp(0, 1)


def neighbour_edges(xyz, k):
    """Edges between each canonical Gaussian and its k nearest neighbours (the evaluation graph)."""
    import torch
    nb = t2.neighbours(xyz, k + 1)[:, 1:]
    a = torch.arange(xyz.shape[0], device=xyz.device).repeat_interleave(k)
    return a, nb.reshape(-1)


def drift_metrics(posed, xyz_c, edges, zone):
    """Neighbour drift: relative change of the canonical neighbour distances after posing.
    drift = mean |l/l0 - 1|, p95 = its 95th percentile, tear = share of edges stretched > TEAR_RATIO,
    zone = drift on edges inside the joint zones (Gaussians blending >= 2 bones)."""
    import torch
    a, b = edges
    l0 = (xyz_c[a] - xyz_c[b]).norm(dim=-1).clamp_min(1e-6)
    r = (posed["x_w"][a] - posed["x_w"][b]).norm(dim=-1) / l0
    e = (r - 1).abs()
    z = zone[a] & zone[b]
    det = torch.det(posed["L"]).abs()
    return dict(drift=e.mean().item(), drift_p95=torch.quantile(e[:: max(1, len(e) // 200000)], 0.95).item(),
                tear=(r > TEAR_RATIO).float().mean().item(), drift_zone=e[z].mean().item() if z.any() else float("nan"),
                volume_mean=det.mean().item(), volume_loss=(det < VOLUME_LOSS).float().mean().item(),
                volume_gain=(det > 1 / VOLUME_LOSS).float().mean().item())


def smpl_silhouette(cam, verts_world, faces):
    """Filled silhouette (H,W) bool of the posed SMPL mesh in a camera (the body the motion asks for)."""
    import cv2
    import torch
    px = t2.project(cam, torch.tensor(verts_world, dtype=torch.float32, device="cuda")).cpu().numpy()
    mask = np.zeros((cam.image_height, cam.image_width), np.uint8)
    cv2.fillPoly(mask, list(np.round(px[faces]).astype(np.int32)), 1)
    return mask.astype(bool)


def silhouette_metrics(alpha, sil, tol):
    """holes = share of the (slightly shrunk) SMPL silhouette the Gaussians leave uncovered (alpha < 0.5);
    floaters = share of covered pixels far (> tol px) outside it (scattered / needle splats). SMPL has no
    clothes or hair, so absolute values include that mismatch; compare variants with each other."""
    import cv2
    a = alpha.cpu().numpy() > 0.5
    inner = cv2.erode(sil.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    outer = cv2.dilate(sil.astype(np.uint8), np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)) > 0
    return dict(holes=float((~a[inner]).mean()) if inner.any() else float("nan"),
                floaters=float((a & ~outer).sum() / max(1, a.sum())))


def mask_iou(alpha, gt_mask):
    a = alpha > 0.5
    g = gt_mask > 0.5
    return ((a & g).sum() / (a | g).sum().clamp_min(1)).item()


def to_uint8(img):
    return t2.to_uint8(img)


def crop_box(cam, verts_list, margin=0.1):
    """Pixel box (top, left, bottom, right) around the posed SMPL body over a whole clip, clamped to the image."""
    import torch
    px = np.concatenate([t2.project(cam, torch.tensor(v[::20], dtype=torch.float32, device="cuda")).cpu().numpy()
                         for v in verts_list])
    (x0, y0), (x1, y1) = px.min(0), px.max(0)
    pad = margin * max(x1 - x0, y1 - y0) + 4
    H, W = cam.image_height, cam.image_width
    return (max(0, int(y0 - pad)), max(0, int(x0 - pad)), min(H, int(y1 + pad)), min(W, int(x1 + pad)))


def labelled(img, text, height=None):
    import cv2
    out = np.ascontiguousarray(img)
    if height:
        out = cv2.resize(out, (max(1, round(out.shape[1] * height / out.shape[0])), height), interpolation=cv2.INTER_AREA)
        out = np.ascontiguousarray(out)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    show("saved", path)


def mean_by(rows, keys, group):
    """Means of `keys` over rows, grouped by the tuple of `group` fields."""
    out = {}
    for r in rows:
        out.setdefault(tuple(r[g] for g in group), []).append(r)
    return {g: dict({k: float(np.nanmean([r[k] for r in rs])) for k in keys}, n=len(rs)) for g, rs in out.items()}


# ======================================================================================= step: motions
def step_motions(cfg):
    banner("STEP motions", f"Unseen motions for {cfg.subject}: ZJU held-out poses and AMASS clips")
    plt = plt_module()
    res = cfg.paths["results"]
    mdir = os.path.join(res, "motions")
    smpl = t1.smpl_numpy_model(cfg)

    sub("motions.1 Inputs")
    tr = train_frames(cfg)
    held, n_frames = heldout_frames(cfg)
    files = find_amass_files(cfg.a.amass, cfg.a.max_clips)
    show("subject data", cfg.paths["data"])
    show("training poses (Task 1)", f"{len(tr)} frames: {tr[0]}..{tr[-1]} every {t1.TRAIN_FRAMES['interval']}th")
    show("ZJU held-out poses", f"{len(held)} frames: {held}" if held else "none found")
    show("AMASS motion files", f"{len(files)} (of --amass {cfg.a.amass or 'not given'})")
    for f in files:
        show("  file", f)
    ok = check("ZJU held-out frames present (extracted by Task 1)", len(held) > 0)
    ok &= check("at least one AMASS motion file", len(files) > 0,
                "give --amass <file.npz ...> or a folder" if not files else "")
    train_poses = np.stack([np.asarray(zju_param(cfg, f)["poses"]).reshape(72) for f in tr])
    ref = zju_param(cfg, tr[0])

    sub("motions.2 ZJU held-out poses (ground-truth images exist for these)")
    motions, fig_poses = [], {}
    if held:
        ps = [zju_param(cfg, f) for f in held]
        z = dict(poses=np.stack([np.asarray(p["poses"]).reshape(72) for p in ps]).astype(np.float32),
                 shapes=np.asarray(ps[0]["shapes"], np.float32).reshape(1, 10),
                 Rh=np.stack([np.asarray(p["Rh"]).reshape(3) for p in ps]).astype(np.float32),
                 Th=np.stack([np.asarray(p["Th"]).reshape(3) for p in ps]).astype(np.float32),
                 frames=np.array(held))
        path = os.path.join(mdir, "zju_heldout.npz")
        np.savez(path, **z)
        nov = pose_distance_deg(z["poses"], train_poses)
        show("frames", len(held))
        show("distance to nearest training pose", f"median {np.median(nov):.1f} deg, max {nov.max():.1f} deg")
        motions.append(dict(name="zju_heldout", kind="zju", file=path, frames=len(held), fps=None,
                            novelty_median_deg=float(np.median(nov)), novelty_max_deg=float(nov.max())))
        fig_poses["zju_heldout"] = (z, nov)

    sub("motions.3 AMASS clips -> SMPL parameters of this subject (its body shape, placed in front of the cameras)")
    for f in files:
        m = amass_to_zju(f, ref, smpl, cfg.a.fps, cfg.a.max_frames, cfg.a.root)
        name = "amass_" + clip_name(f)
        finite = bool(np.isfinite(m["poses"]).all() and np.isfinite(m["Th"]).all())
        nov = pose_distance_deg(m["poses"], train_poses)
        path = os.path.join(mdir, name + ".npz")
        np.savez(path, **{k: v for k, v in m.items() if k != "source"}, source=str(f))
        show(name, f"{len(m['poses'])} frames at {m['fps']:.0f} fps (every {m['step']}th of the original), root {cfg.a.root}")
        show("  largest joint rotation", f"{np.degrees(np.abs(m['poses'][:, 3:66]).max()):.0f} deg (axis-angle component)")
        show("  distance to nearest training pose", f"median {np.median(nov):.1f} deg, max {nov.max():.1f} deg")
        ok &= check(f"  {name}: all values finite", finite)
        motions.append(dict(name=name, kind="amass", file=path, frames=len(m["poses"]), fps=m["fps"], source=f,
                            novelty_median_deg=float(np.median(nov)), novelty_max_deg=float(nov.max())))
        fig_poses[name] = (m, nov)

    sub("motions.4 How unseen are the motions?")
    tr_self = pose_distance_deg(train_poses[::2], train_poses[1::2])
    show("training poses vs each other (reference)", f"median {np.median(tr_self):.1f} deg")
    for m in motions:
        show(m["name"], f"median {m['novelty_median_deg']:.1f} deg from the nearest training pose")
    am = [m for m in motions if m["kind"] == "amass"]
    if am and held:
        check("AMASS motions are further from training than the ZJU held-out poses (informational)",
              np.median([m["novelty_median_deg"] for m in am]) > motions[0]["novelty_median_deg"])

    sub("motions.5 Figures")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(tr_self, bins=30, alpha=0.5, color="grey", label="training vs training (reference)", density=True)
    for name, (_, nov) in fig_poses.items():
        ax.hist(nov, bins=30, alpha=0.5, label=name, density=True)
    ax.set_xlabel("mean joint-rotation angle to the nearest training pose (deg)"); ax.legend(fontsize=8)
    ax.set_title(f"{cfg.subject}: how far the test motions are from the training poses")
    fig.savefig(os.path.join(res, "fig_motion_novelty.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    n_show = 6
    fig, axs = plt.subplots(len(fig_poses), n_show, figsize=(2.2 * n_show, 3.2 * len(fig_poses)), squeeze=False)
    for r, (name, (m, nov)) in enumerate(fig_poses.items()):
        for ax in axs[r]:
            ax.axis("off")
        for c, i in enumerate(np.unique(np.linspace(0, len(m["poses"]) - 1, n_show).astype(int))):
            _, J = smpl(m["poses"][i], np.asarray(m["shapes"]).reshape(-1))
            ax = axs[r, c]
            for j, p in enumerate(PARENTS):
                if p >= 0:
                    ax.plot([J[p, 0], J[j, 0]], [J[p, 1], J[j, 1]], "-", color="#1f4e79", lw=2)
            ax.set_aspect("equal"); ax.axis("off")
            ax.set_title(f"{name[:22]}\nframe {i}, {nov[i]:.0f} deg" if c == 0 else f"frame {i}, {nov[i]:.0f} deg", fontsize=8)
    fig.savefig(os.path.join(res, "fig_motion_preview.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    show("saved", "fig_motion_novelty.png, fig_motion_preview.png, motions/*.npz")
    save_json(dict(subject=cfg.subject, training_frames=tr, motions=motions,
                   training_self_distance_median_deg=float(np.median(tr_self))), os.path.join(res, "motions.json"))
    return finish("STEP motions", ok, "go to --step rigs.")


# ======================================================================================= step: rigs
def step_rigs(cfg):
    banner("STEP rigs", f"Build and check the rig variants of {cfg.subject}")
    import torch
    plt = plt_module()
    res = cfg.paths["results"]
    with torch.no_grad():
        scene, gs, pipe = t1.load_trained_scene(cfg)
        view = scene.getTestCameras()[0]
        variants, base, ws, sigma = build_variants(cfg, gs, view)
        w0 = base["w"][0]

        sub("rigs.1 Input: Task 2 rig")
        show("rig", os.path.join(cfg.task2_results, "rig.pt"))
        show("Gaussians / bones", f"{w0.shape[0]:,} / {w0.shape[1]}")
        rebuilt = variants[BASELINE][0]
        err = float((rebuilt["x_T"] - base["x_T"]).abs().max())
        ok = check("baseline rig rebuilt here = Task 2 rig (rest positions)", err < 1e-5, f"max diff {err * 1000:.4f} mm")

        sub("rigs.2 Neighbour-smoothed skinning weights (used by lbs_smooth and ours)")
        dw = (ws - w0).abs().sum(-1)
        show("neighbours K / kernel width sigma", f"{cfg.a.smooth_k} / {sigma * 1000:.1f} mm")
        show("weight change |w~ - w| (L1)", f"mean {dw.mean().item():.3f}, 95% {torch.quantile(dw, 0.95).item():.3f}, max {dw.max().item():.3f}")
        show("dominant bone changed", f"{(ws.argmax(-1) != w0.argmax(-1)).float().mean().item() * 100:.1f}% of Gaussians")
        nb = t2.neighbours(base["xyz_c"], cfg.a.drift_k + 1)[:, 1:]
        for name, w in (("original", w0), ("smoothed", ws)):
            show(f"neighbour weight difference ({name})", f"mean L1 {(w[:, None] - w[nb]).abs().sum(-1).mean().item():.3f}")
        ok &= check("smoothed weights >= 0 and sum to 1", bool((ws >= 0).all()) and float((ws.sum(-1) - 1).abs().max()) < 1e-4)

        sub("rigs.3 Every variant: back to the canonical pose, and canonical -> rest volume")
        rows = []
        for name, (rig, spec) in variants.items():
            posed = t2.pose_rig(rig, gs, view.big_pose_smpl_param, spec["method"], pose_correction=False)
            e = float((posed["x_w"] - base["xyz_c"]).norm(dim=-1).max())
            det = torch.det(rig["R_T"][0])
            rows.append(dict(variant=name, label=spec["label"], canonical_err_mm=e * 1000, det_min=det.min().item(),
                             det_median=det.median().item(), det_max=det.max().item()))
            show(f"{name:<11} {spec['label']}", f"canonical error {e * 1000:.4f} mm, det {det.min().item():.3f} / "
                                                f"{det.median().item():.3f} / {det.max().item():.3f} (min/median/max)")
            if spec["method"] == spec["inverse"]:
                ok &= check(f"  {name} reproduces the canonical Gaussians (< 0.1 mm)", e < 1e-4)
            if spec["inverse"] == "dqs":
                ok &= check(f"  {name} keeps every Gaussian's volume canonical -> rest (|det - 1| < 1e-3)",
                            float((det - 1).abs().max()) < 1e-3)
        dq = [r for r in rows if r["variant"] == "dqs"]
        if dq:
            show("note", f"Task 2 DQS (LBS inverse) misses the canonical pose by up to {dq[0]['canonical_err_mm']:.2f} mm "
                         "- the inconsistency the consistent DQS removes")

    sub("rigs.4 Figures")
    xr = base["x_rest"][0].cpu().numpy()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    dets = {n: torch.det(variants[n][0]["R_T"][0]).cpu().numpy() for n in ("gauhuman", "dqs_c") if n in variants}
    bins = np.linspace(0.95, max(1.05, max(float(d.max()) for d in dets.values())), 60)   # shared bins
    for name, d in dets.items():
        axs[0].hist(np.clip(d, bins[0], bins[-1]), bins=bins, alpha=0.6, color=COLOURS[name], label=VARIANTS[name][0], log=True)
    axs[0].set_xlabel("det of canonical -> rest (1 = volume kept)"); axs[0].legend(fontsize=8)
    axs[0].set_title("volume change when un-posing the big pose")
    sc = axs[1].scatter(xr[:, 0], xr[:, 1], c=dw.cpu().numpy(), s=0.5, cmap="viridis")
    axs[1].set_aspect("equal"); axs[1].axis("off"); axs[1].set_title("weight change from smoothing (L1), rest pose")
    fig.colorbar(sc, ax=axs[1], fraction=0.03)
    axs[2].bar([r["variant"] for r in rows], [max(r["canonical_err_mm"], 1e-6) for r in rows],
               color=[COLOURS[r["variant"]] for r in rows], log=True)
    axs[2].set_ylabel("max error (mm, log)"); axs[2].set_title("posed back to the canonical pose")
    axs[2].tick_params(axis="x", rotation=30)
    fig.savefig(os.path.join(res, "fig_rig_variants.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    save_json(dict(subject=cfg.subject, smooth_k=cfg.a.smooth_k, smooth_sigma_m=sigma,
                   weight_change_l1_mean=dw.mean().item(),
                   dominant_bone_changed_frac=(ws.argmax(-1) != w0.argmax(-1)).float().mean().item(), variants=rows),
              os.path.join(res, "rigs.json"))
    show("saved", "fig_rig_variants.png")
    return finish("STEP rigs", ok, "go to --step heldout.")


# ======================================================================================= step: heldout
def step_heldout(cfg):
    banner("STEP heldout", f"Held-out poses (ground truth) and held-out views of {cfg.subject}, every variant")
    import torch
    plt = plt_module()
    res = cfg.paths["results"]
    metric = t2.image_metrics(cfg)
    gstep = GpuStep()
    held, n_cams = heldout_frames(cfg)
    if cfg.a.max_heldout_frames:
        held = held[: cfg.a.max_heldout_frames]
    rows, examples = [], []
    with torch.no_grad():
        dataset, _ = t1.gauhuman_model_args(cfg)
        scene, gs, pipe = t1.load_trained_scene(cfg)
        test = scene.getTestCameras()
        variants, base, _, _ = build_variants(cfg, gs, test[0])
        bg = torch.zeros(3, device="cuda")

        sub("heldout.1 Our camera loader vs GauHuman's (frame 0, first test camera)")
        mine = zju_cameras(cfg, dataset, [0], [0])[0]               # GauHuman's first test image: frame 0, camera 0
        ref = test[0]
        d_img = (mine.original_image - ref.original_image).abs().max().item()
        d_bnd = (mine.bound_mask - ref.bound_mask).abs().max().item()
        d_msk = (mine.bkgd_mask - ref.bkgd_mask).abs().max().item()
        d_prj = (mine.full_proj_transform - ref.full_proj_transform).abs().max().item()
        d_pose = (mine.smpl_param["poses"] - ref.smpl_param["poses"]).abs().max().item()
        show("max difference image / box mask / mask", f"{d_img:.1e} / {d_bnd:.1e} / {d_msk:.1e}")
        show("max difference projection / SMPL pose", f"{d_prj:.1e} / {d_pose:.1e}")
        ok = check("same camera, image, masks and SMPL as GauHuman's loader", max(d_img, d_bnd, d_msk, d_prj, d_pose) < 1e-5)

        def evaluate(views, split):
            for i, v in enumerate(views):
                gt = v.original_image[:3].cuda()
                outs = {}
                for name, var in variants.items():
                    posed = pose_variant(var, gs, v.smpl_param)
                    img, alpha = render_full(gs, pipe, v, posed, bg)
                    p, s, l = metric(img, gt)
                    outs[name] = img
                    rows.append(dict(split=split, frame=int(getattr(v, "frame", -1)), camera=int(getattr(v, "cam_index", -1)),
                                     index=i, variant=name, psnr=p, ssim=s, lpips=l, mask_iou=mask_iou(alpha, v.bkgd_mask[0].cuda())))
                if split == "novel_pose" and len(examples) < 3 and v.cam_index == EXAMPLE_CAMS[len(examples)] and (
                        len(held) < 3 or not examples or examples[-1][0] != v.frame):
                    examples.append((v.frame, v.cam_index, to_uint8(gt), {k: to_uint8(x) for k, x in outs.items()}))

        sub(f"heldout.2 Held-out poses: frames {held} x {n_cams} cameras")
        cams_np = []
        for f in held:                                                  # one frame at a time keeps GPU memory low
            cams_np = zju_cameras(cfg, dataset, [f], list(range(n_cams)))
            evaluate(cams_np, "novel_pose")
            del cams_np
        show("images evaluated", f"{len(held) * n_cams} per variant")

        sub(f"heldout.3 Held-out views, seen poses (Task 1 split, {len(test)} images)")
        if not cfg.a.skip_seen:
            for v in test:
                v.frame, v.cam_index = -1, -1
            evaluate(test, "novel_view")
        else:
            show("skipped", "--skip_seen")
    comp = gstep.done()

    sub("heldout.4 Results (means)")
    for r in rows:
        r["group"] = ("novel_pose_train_cam" if r["camera"] == t1.TRAIN_VIEW else "novel_pose") if r["split"] == "novel_pose" else "novel_view"
    keys = ["psnr", "ssim", "lpips", "mask_iou"]
    means = mean_by(rows, keys, ("group", "variant"))
    print(f"   {'variant':<11} {'held-out views':>22} {'held-out poses (22 cams)':>27} {'poses, train cam':>18} {'mask IoU':>9}")
    for name in variants:
        nv = means.get(("novel_view", name), {})
        npz = means.get(("novel_pose", name), {})
        nt = means.get(("novel_pose_train_cam", name), {})
        print(f"   {name:<11} {nv.get('psnr', np.nan):8.2f} {nv.get('ssim', np.nan):.4f} {nv.get('lpips', np.nan):.4f}"
              f"   {npz.get('psnr', np.nan):8.2f} {npz.get('ssim', np.nan):.4f} {npz.get('lpips', np.nan):.4f}"
              f"   {nt.get('psnr', np.nan):8.2f}   {npz.get('mask_iou', np.nan):.4f}")
    vf = os.path.join(cfg.task2_results, "verify.json")
    if ("novel_view", BASELINE) in means and os.path.isfile(vf):
        ref_psnr = load_json(vf)["psnr"]
        ok &= check("baseline on held-out views = Task 2 verify (|dPSNR| < 0.05 dB)",
                    abs(means[("novel_view", BASELINE)]["psnr"] - ref_psnr) < 0.05,
                    f"{means[('novel_view', BASELINE)]['psnr']:.3f} vs {ref_psnr:.3f}")
    if ("novel_pose", OURS) in means:
        d = means[("novel_pose", OURS)]["psnr"] - means[("novel_pose", BASELINE)]["psnr"]
        check("ours keeps held-out-pose quality (dPSNR > -0.3 dB; informational)", d > -0.3, f"dPSNR {d:+.3f} dB")
    ok &= check("all metrics finite", all(np.isfinite([r[k] for r in rows for k in keys])))

    sub("heldout.5 Figures and files")
    write_csv([{k: v for k, v in r.items()} for r in rows], os.path.join(res, "heldout_per_view.csv"))
    groups = [("novel_view", "held-out views"), ("novel_pose", "held-out poses"), ("novel_pose_train_cam", "poses, train cam")]
    names = list(variants)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    for c, (key, lab) in enumerate((("psnr", "PSNR (dB, higher better)"), ("lpips", "LPIPS (lower better)"), ("mask_iou", "mask IoU"))):
        for gi, (g, glab) in enumerate(groups):
            vals = [means.get((g, n), {}).get(key, np.nan) for n in names]
            axs[c].bar(np.arange(len(names)) + gi * 0.27, vals, width=0.27, label=glab, alpha=0.85)
        axs[c].set_xticks(np.arange(len(names)) + 0.27); axs[c].set_xticklabels(names, rotation=30, fontsize=8)
        finite = [v for g, _ in groups for n in names for v in [means.get((g, n), {}).get(key, np.nan)] if np.isfinite(v)]
        if finite:
            lo, hi = min(finite), max(finite)
            axs[c].set_ylim(lo - 0.15 * (hi - lo + 1e-6), hi + 0.15 * (hi - lo + 1e-6))
        axs[c].set_title(lab, fontsize=10)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(res, "fig_heldout_metrics.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    if examples:
        cols = ["ground truth", BASELINE, OURS, f"|{BASELINE} - GT|", f"|{OURS} - GT|"]
        fig, axs = plt.subplots(len(examples), 5, figsize=(15, 3.3 * len(examples)), squeeze=False)
        for r, (f, cam, gt, outs) in enumerate(examples):
            b, o = outs[BASELINE], outs.get(OURS, outs[BASELINE])
            imgs = [gt, b, o, np.abs(b.astype(int) - gt.astype(int)).mean(-1), np.abs(o.astype(int) - gt.astype(int)).mean(-1)]
            for c, img in enumerate(imgs):
                axs[r, c].imshow(img, cmap="inferno" if c > 2 else None, vmin=0, vmax=80 if c > 2 else 255)
                axs[r, c].axis("off"); axs[r, c].set_title(f"{cols[c]}" + (f"\nframe {f}, camera {cam}" if c == 0 else ""), fontsize=9)
        fig.savefig(os.path.join(res, "fig_heldout_views.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    show("saved", "fig_heldout_metrics.png, fig_heldout_views.png")
    save_json(dict(subject=cfg.subject, heldout_frames=held, cameras=n_cams, compute=comp,
                   means={f"{g}|{v}": m for (g, v), m in means.items()}), os.path.join(res, "heldout.json"))
    return finish("STEP heldout", ok, "go to --step animate.")


# ======================================================================================= step: animate
def step_animate(cfg):
    banner("STEP animate", f"Drive {cfg.subject} with AMASS motions, every variant (no ground truth)")
    import imageio.v2 as imageio
    import torch
    plt = plt_module()
    res = cfg.paths["results"]
    clips = load_motions(cfg, "amass")
    if not check("AMASS clips prepared (--step motions)", len(clips) > 0):
        return False
    gstep = GpuStep()
    smpl = t1.smpl_numpy_model(cfg)
    faces = smpl.faces
    cam_ids = [int(c) for c in cfg.a.cams.split(",")]
    rows, per_clip_examples, timing = [], {}, {n: [] for n in cfg.variants}
    with torch.no_grad():
        dataset, _ = t1.gauhuman_model_args(cfg)
        scene, gs, pipe = t1.load_trained_scene(cfg)
        variants, base, _, _ = build_variants(cfg, gs, scene.getTestCameras()[0])
        cams = zju_cameras(cfg, dataset, [0], cam_ids)
        bg = torch.ones(3, device="cuda")
        tol = max(3, round(0.02 * max(cams[0].image_height, cams[0].image_width)))
        xc = base["xyz_c"]
        edges = neighbour_edges(xc, cfg.a.drift_k)
        w0 = base["w"][0]
        zone = (w0 > 0.1).sum(-1) >= 2

        sub("animate.1 Inputs")
        show("clips", ", ".join(f"{c['name']} ({c['frames']} frames)" for c in clips))
        show("variants", ", ".join(cfg.variants))
        show("cameras (index in ZJU)", f"{cam_ids} (camera {t1.TRAIN_VIEW} = the training camera)")
        show("neighbour graph for drift", f"{len(edges[0]):,} edges (K = {cfg.a.drift_k} canonical neighbours)")
        show("Gaussians in joint zones", f"{int(zone.sum()):,} of {len(zone):,}")
        show("silhouette tolerance", f"{tol} px")

        sub("animate.2 Reference: the same measures on the 100 TRAINING poses (what the model is used to)")
        ref_rows = []
        for f in train_frames(cfg):
            p = zju_param(cfg, f)
            param = smpl_param_cuda(p["poses"], p["shapes"], p["Rh"], p["Th"])
            for name, var in variants.items():
                ref_rows.append(dict(variant=name, **drift_metrics(pose_variant(var, gs, param), xc, edges, zone)))
        ref_means = mean_by(ref_rows, ["drift", "tear", "volume_loss"], ("variant",))
        for name in variants:
            m = ref_means[(name,)]
            show(name, f"drift {m['drift'] * 100:.2f}%  torn edges {m['tear'] * 100:.3f}%  volume loss {m['volume_loss'] * 100:.2f}%")

        for ci, clip in enumerate(clips):
            sub(f"animate.{ci + 3} {clip['name']}: {len(clip['poses'])} frames")
            T = len(clip["poses"])
            verts = []
            for i in range(T):
                v, _ = smpl(clip["poses"][i], np.asarray(clip["shapes"]).reshape(-1))
                verts.append(v @ t1.rodrigues(clip["Rh"][i]).T + clip["Th"][i])
            boxes = [crop_box(c, verts) for c in cams[:2]]               # the two cameras shown in figures
            box = boxes[0]
            gif, worst = [], {}
            for i in range(T):
                param = smpl_param_cuda(clip["poses"][i], clip["shapes"], clip["Rh"][i], clip["Th"][i])
                sils = [smpl_silhouette(c, verts[i], faces) for c in cams]
                gif_row = {}
                for name, var in variants.items():
                    torch.cuda.synchronize(); t0 = time.time()
                    posed = pose_variant(var, gs, param)
                    img0, alpha0 = render_full(gs, pipe, cams[0], posed, bg, bound=False)
                    torch.cuda.synchronize(); timing[name].append(time.time() - t0)
                    r = dict(clip=clip["name"], frame=i, variant=name, **drift_metrics(posed, xc, edges, zone))
                    hs, fl = [], []
                    for c, (cam, sil) in enumerate(zip(cams, sils)):
                        img, alpha = (img0, alpha0) if c == 0 else render_full(gs, pipe, cam, posed, bg, bound=False)
                        s = silhouette_metrics(alpha, sil, tol)
                        hs.append(s["holes"]); fl.append(s["floaters"])
                        if name in (BASELINE, OURS) and c < 2:
                            gif_row[(name, c)] = to_uint8(img)
                    r.update(holes=float(np.nanmean(hs)), floaters=float(np.mean(fl)))
                    rows.append(r)
                if BASELINE in variants and OURS in variants:
                    d = next(r["drift"] for r in rows[-len(variants):] if r["variant"] == BASELINE)
                    if not worst or d > worst["drift"]:
                        worst = dict(drift=d, frame=i, imgs=dict(gif_row))
                    crop = lambda im: im[box[0]:box[2], box[1]:box[3]]  # noqa: E731
                    gif.append(np.concatenate([labelled(crop(gif_row[(BASELINE, 0)]), f"baseline (LBS)  frame {i}", 360),
                                               np.full((360, 6, 3), 255, np.uint8),
                                               labelled(crop(gif_row[(OURS, 0)]), "ours", 360)], 1))
            cm = mean_by([r for r in rows if r["clip"] == clip["name"]],
                         ["drift", "drift_p95", "tear", "volume_loss", "holes", "floaters"], ("variant",))
            for name in variants:
                m = cm[(name,)]
                show(name, f"drift {m['drift'] * 100:.2f}% (p95 {m['drift_p95'] * 100:.1f}%)  torn {m['tear'] * 100:.3f}%  "
                           f"volume loss {m['volume_loss'] * 100:.2f}%  holes {m['holes'] * 100:.1f}%  floaters {m['floaters'] * 100:.2f}%")
            if gif:
                imageio.mimsave(os.path.join(res, f"animate_{clip['name']}.gif"), gif[:: max(1, cfg.a.gif_stride)],
                                duration=1 / max(1, clip["fps"] / max(1, cfg.a.gif_stride)))
                show("saved", f"animate_{clip['name']}.gif (camera {cam_ids[0]}, baseline | ours)")
            if worst:
                per_clip_examples[clip["name"]] = (worst["frame"], worst["imgs"], boxes)
    comp = gstep.done()

    sub("animate.9 Overall results and checks")
    keys = ["drift", "drift_p95", "drift_zone", "tear", "volume_mean", "volume_loss", "volume_gain", "holes", "floaters"]
    overall = mean_by(rows, keys, ("variant",))
    fps = {n: 1 / np.median(timing[n]) for n in variants}
    print(f"   {'variant':<11} {'drift':>7} {'joint-zone':>10} {'torn':>8} {'vol.loss':>9} {'holes':>7} {'floaters':>9} {'FPS':>6}")
    for n in variants:
        m = overall[(n,)]
        print(f"   {n:<11} {m['drift'] * 100:6.2f}% {m['drift_zone'] * 100:9.2f}% {m['tear'] * 100:7.3f}% "
              f"{m['volume_loss'] * 100:8.2f}% {m['holes'] * 100:6.1f}% {m['floaters'] * 100:8.2f}% {fps[n]:6.0f}")
    show("FPS", f"pose + render, {cams[0].image_width}x{cams[0].image_height}, median over frames (shared GPU: indicative)")
    ok = check("all measures finite", all(np.isfinite(r[k]) for r in rows for k in ("drift", "tear", "volume_mean", "floaters")))
    for n in variants:
        vm = [r["volume_mean"] for r in rows if r["variant"] == n]
        if VARIANTS[n][1] == "dqs" and VARIANTS[n][2] == "dqs":
            ok &= check(f"{n}: consistent DQS keeps every Gaussian's volume (mean |det| = 1 within 1e-3)",
                        max(abs(v - 1) for v in vm) < 1e-3)
        elif VARIANTS[n][1] == "dqs":
            show(f"{n} (LBS inverse): mean |det|", f"{min(vm):.3f} .. {max(vm):.3f} (not exactly 1: its rest pose was made with LBS)")
    if OURS in variants:
        b, o = overall[(BASELINE,)], overall[(OURS,)]
        check("ours: less neighbour drift than the baseline (informational)", o["drift"] < b["drift"],
              f"{o['drift'] * 100:.2f}% vs {b['drift'] * 100:.2f}%")
        check("ours: fewer torn edges than the baseline (informational)", o["tear"] <= b["tear"],
              f"{o['tear'] * 100:.3f}% vs {b['tear'] * 100:.3f}%")
        check("ours: no more holes than the baseline (informational)", o["holes"] <= b["holes"] + 1e-3,
              f"{o['holes'] * 100:.1f}% vs {b['holes'] * 100:.1f}%")

    sub("animate.10 Figures and files")
    write_csv(rows, os.path.join(res, "animate_per_frame.csv"))
    metrics = [("drift", "neighbour drift (%)"), ("tear", "torn edges (%)"), ("holes", "holes vs SMPL silhouette (%)")]
    fig, axs = plt.subplots(len(clips), 3, figsize=(16, 3.4 * len(clips)), squeeze=False)
    for r, clip in enumerate(clips):
        for c, (k, lab) in enumerate(metrics):
            for n in variants:
                y = [x[k] * 100 for x in rows if x["clip"] == clip["name"] and x["variant"] == n]
                axs[r, c].plot(y, color=COLOURS[n], lw=1.6 if n in (BASELINE, OURS) else 0.9, label=n)
            axs[r, c].set_title(f"{clip['name'][:30]}: {lab}", fontsize=9); axs[r, c].set_xlabel("frame")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(res, "fig_animate_curves.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    if per_clip_examples:
        fig, axs = plt.subplots(len(per_clip_examples), 4, figsize=(13, 4 * len(per_clip_examples)), squeeze=False)
        for r, (name, (f, imgs, boxes)) in enumerate(per_clip_examples.items()):
            for c, key in enumerate([(BASELINE, 0), (OURS, 0), (BASELINE, 1), (OURS, 1)]):
                if key in imgs:
                    b = boxes[min(key[1], len(boxes) - 1)]
                    axs[r, c].imshow(imgs[key][b[0]:b[2], b[1]:b[3]])
                axs[r, c].axis("off")
                axs[r, c].set_title(f"{'baseline (LBS)' if key[0] == BASELINE else 'ours'}, camera {cam_ids[key[1]]}"
                                    + (f"\n{name[:28]}, frame {f} (largest baseline drift)" if c == 0 else ""), fontsize=9)
        fig.savefig(os.path.join(res, "fig_animate_frames.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
    names = list(variants)
    for c, (k, lab) in enumerate([("drift", "drift (%)"), ("tear", "torn edges (%)"), ("volume_loss", "volume loss (%)"),
                                  ("holes", "holes (%)")]):
        axs[c].bar(names, [overall[(n,)][k] * 100 for n in names], color=[COLOURS[n] for n in names])
        axs[c].set_title(f"AMASS: {lab}", fontsize=10); axs[c].tick_params(axis="x", rotation=40, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(res, "fig_animate_bars.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    show("saved", "fig_animate_curves.png, fig_animate_frames.png, fig_animate_bars.png")
    save_json(dict(subject=cfg.subject, clips=[c["name"] for c in clips], cameras=cam_ids, compute=comp,
                   overall={n: overall[(n,)] for n in variants}, fps=fps,
                   train_reference={n: ref_means[(n,)] for n in variants},
                   per_clip={f"{c}|{v}": m for (c, v), m in mean_by(rows, keys, ("clip", "variant")).items()}),
              os.path.join(res, "animate.json"))
    return finish("STEP animate", ok, "go to --step summary.")


# ======================================================================================= step: summary
def collect(root):
    """One row per (subject, variant) with every number the report tables need."""
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "my_*"))):
        s = os.path.basename(d)
        if not all(os.path.isfile(os.path.join(d, f)) for f in ("heldout.json", "animate.json")):
            print(f"   skipping {s}: heldout / animate not done")
            continue
        h, a = load_json(os.path.join(d, "heldout.json")), load_json(os.path.join(d, "animate.json"))
        for v in a["overall"]:
            g = lambda grp, k: h["means"].get(f"{grp}|{v}", {}).get(k, float("nan"))  # noqa: E731
            o = a["overall"][v]
            rows.append(dict(subject=s, variant=v,
                             nv_psnr=g("novel_view", "psnr"), nv_ssim=g("novel_view", "ssim"), nv_lpips=g("novel_view", "lpips"),
                             np_psnr=g("novel_pose", "psnr"), np_ssim=g("novel_pose", "ssim"), np_lpips=g("novel_pose", "lpips"),
                             np_train_cam_psnr=g("novel_pose_train_cam", "psnr"), np_mask_iou=g("novel_pose", "mask_iou"),
                             drift=o["drift"], drift_zone=o["drift_zone"], tear=o["tear"], volume_loss=o["volume_loss"],
                             holes=o["holes"], floaters=o["floaters"], fps=a["fps"][v],
                             minutes=h["compute"]["minutes"] + a["compute"]["minutes"],
                             peak_vram_GB=max(h["compute"]["peak_vram_GB"], a["compute"]["peak_vram_GB"])))
    return rows


def step_summary(cfg):
    banner("STEP summary", "Task 3 results over all subjects")
    plt = plt_module()
    root = os.path.abspath(os.path.dirname(cfg.paths["results"]))
    rows = collect(root)
    if not check("at least one finished subject", len(rows) > 0):
        return False
    subjects = sorted({r["subject"] for r in rows})
    keys = [k for k in rows[0] if k not in ("subject", "variant")]
    mean = {v: {k: float(np.nanmean([r[k] for r in rows if r["variant"] == v])) for k in keys}
            for v in VARIANTS if any(r["variant"] == v for r in rows)}
    write_csv(rows + [dict(subject=f"mean ({len(subjects)})", variant=v, **m) for v, m in mean.items()],
              os.path.join(root, "summary.csv"))

    def line(name, r):
        return (f"| {name} | {r['nv_psnr']:.2f} | {r['np_psnr']:.2f} | {r['np_ssim']:.4f} | {r['np_lpips'] * 1000:.1f} | "
                f"{r['np_mask_iou']:.3f} | {r['drift'] * 100:.2f} | {r['tear'] * 100:.3f} | {r['volume_loss'] * 100:.2f} | "
                f"{r['holes'] * 100:.1f} | {r['floaters'] * 100:.2f} | {r['fps']:.0f} |")
    head = ("| {} | PSNR held-out views | PSNR held-out poses | SSIM poses | LPIPS* poses | mask IoU | drift % | "
            "torn % | volume loss % | holes % | floaters % | FPS |")
    md = ["## Task 3 - Animation with unseen motions", "",
          "Held-out views: Task 1 split (22 unseen cameras, training frames). Held-out poses: ZJU frames >= 500, the 22 "
          "non-training cameras. AMASS columns: mean over clips and frames. LPIPS* = LPIPS x 1000.", "",
          "### Main result: baseline (GauHuman LBS) vs ours (consistent DQS + neighbour-smoothed weights)", "",
          head.format("Subject / method"), "|" + "---|" * 12]
    for s in subjects:
        for v in (BASELINE, OURS):
            r = next((r for r in rows if r["subject"] == s and r["variant"] == v), None)
            if r:
                md.append(line(f"{s} {'baseline' if v == BASELINE else 'ours'}", r))
    for v in (BASELINE, OURS):
        if v in mean:
            md.append(line(f"**mean {'baseline' if v == BASELINE else 'ours'}**", mean[v]))
    md += ["", f"### Ablation (mean over {len(subjects)} subjects)", "", head.format("Variant"), "|" + "---|" * 12]
    for v, m in mean.items():
        md.append(line(f"{v}: {VARIANTS[v][0]}", m))
    if BASELINE in mean and OURS in mean:
        b, o = mean[BASELINE], mean[OURS]
        md += ["", f"Ours vs baseline: held-out poses PSNR {o['np_psnr'] - b['np_psnr']:+.2f} dB, drift "
                   f"{(o['drift'] / b['drift'] - 1) * 100:+.0f}%, torn edges {(o['tear'] / max(b['tear'], 1e-12) - 1) * 100:+.0f}%, "
                   f"volume loss {o['volume_loss'] * 100:.2f}% vs {b['volume_loss'] * 100:.2f}%."]
    md += ["", "Compute (heldout + animate, per subject): " + ", ".join(
        f"{s} {next(r['minutes'] for r in rows if r['subject'] == s):.1f} min / "
        f"{next(r['peak_vram_GB'] for r in rows if r['subject'] == s):.2f} GB" for s in subjects)]
    with open(os.path.join(root, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    sub("summary.1 Tables")
    print("\n".join("   " + x for x in md[4:]))
    names = list(mean)
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for c, (k, lab, scale) in enumerate([("np_psnr", "held-out poses PSNR (dB)", 1), ("drift", "AMASS drift (%)", 100),
                                         ("tear", "AMASS torn edges (%)", 100), ("volume_loss", "AMASS volume loss (%)", 100)]):
        vals = [mean[n][k] * scale for n in names]
        axs[c].bar(names, vals, color=[COLOURS[n] for n in names])
        if k == "np_psnr" and np.isfinite(vals).all():
            axs[c].set_ylim(min(vals) - 0.5, max(vals) + 0.3)
        axs[c].set_title(lab, fontsize=10); axs[c].tick_params(axis="x", rotation=40, labelsize=8)
    fig.suptitle(f"Task 3 ablation, mean over {len(subjects)} subjects", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "fig_summary_ablation.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    show("saved", f"{root}/summary.csv, summary.md, fig_summary_ablation.png")
    return finish("STEP summary", True, "paste summary.md into the report's Task 3 section.")


# ======================================================================================= command line
STEPS = {"motions": step_motions, "rigs": step_rigs, "heldout": step_heldout, "animate": step_animate,
         "summary": step_summary}


def main():
    ap = argparse.ArgumentParser(description="Task 3: animate the rigged Gaussians with unseen motions",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--step", required=True, choices=list(STEPS) + ["all"])
    ap.add_argument("--subject", default="my_377")
    ap.add_argument("--gauhuman", default=os.path.join(HERE, "GauHuman"))
    ap.add_argument("--results", default=os.path.join(HERE, "results", "task3"))
    ap.add_argument("--task1_results", default=os.path.join(HERE, "results", "task1"))
    ap.add_argument("--task2_results", default=os.path.join(HERE, "results", "task2"))
    ap.add_argument("--iterations", type=int, default=1200, help="which Task 1 model to load")
    ap.add_argument("--amass", nargs="*", default=[], help="motions: AMASS .npz files or folders")
    ap.add_argument("--max_clips", type=int, default=3, help="motions: AMASS clips to use")
    ap.add_argument("--max_frames", type=int, default=120, help="motions: frames per clip after resampling")
    ap.add_argument("--fps", type=float, default=30, help="motions: resample AMASS to about this frame rate")
    ap.add_argument("--root", choices=["inplace", "follow"], default="inplace",
                    help="motions: keep the body in place (default) or follow the clip's turning / walking")
    ap.add_argument("--variants", default=",".join(VARIANTS), help="comma list of rig variants")
    ap.add_argument("--smooth_k", type=int, default=8, help="neighbours for the weight smoothing")
    ap.add_argument("--drift_k", type=int, default=10, help="neighbours for the drift measure")
    ap.add_argument("--cams", default="4,12,20", help="animate: ZJU cameras to render from (first one for GIF / FPS)")
    ap.add_argument("--gif_stride", type=int, default=2, help="animate: keep every n-th frame in the GIF")
    ap.add_argument("--max_heldout_frames", type=int, default=0, help="heldout: only the first N held-out frames (0 = all)")
    ap.add_argument("--skip_seen", action="store_true", help="heldout: skip the Task 1 split (held-out views)")
    a = ap.parse_args()
    cfg = make_cfg(a)
    for name in (list(STEPS) if a.step == "all" else [a.step]):
        if not STEPS[name](cfg):
            sys.exit(f"\nStopped at step '{name}'.")


if __name__ == "__main__":
    main()