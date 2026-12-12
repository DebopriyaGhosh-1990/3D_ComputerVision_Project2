"""
Task 1 - Canonical 3D Gaussian Splatting of a human from video (Problem Statement 2)
=====================================================================================

Trains a canonical 3DGS model G_i = {mu_i, Sigma_i, alpha_i, c_i} (at most 200k Gaussians) of ZJU-MoCap
subject my_377 with the GauHuman baseline (Hu et al., CVPR 2024), evaluates it on held-out camera views,
logs compute cost (peak VRAM, GPU-hours) and analyses the learned Gaussians.

Steps (each prints its inputs, outputs and PASS/FAIL checks, and saves a JSON in results/task1/<subject>/):
    patch      apply small compatibility fixes to GauHuman + KNN fallback (run once, BEFORE building)
    env        check Python packages, GPU, CUDA extensions; draw 3 test Gaussians
    inspect    list the contents of my_377.tar.gz without unpacking it
    extract    one pass: keep annots.npy, SMPL files and the split images / masks; skip everything else
    data       check cameras, images, masks; project SMPL vertices into an image
    smpl       check the SMPL model against the dataset; canonical pose figure
    train      train GauHuman (canonical Gaussians + LBS), record VRAM / time / #Gaussians, plot training curves
    eval       PSNR / SSIM / LPIPS on 22 unseen cameras, per-image re-check, FPS with GPU sync
    canonical  statistics of the learned Gaussians, viewable .ply exports, 360-degree turntable
    summary    results table over all finished subjects, compared with the GauHuman paper

Usage (from the folder that contains this file and the GauHuman clone):
    python task1_canonical_3dgs.py --step patch
    python task1_canonical_3dgs.py --step env
    python task1_canonical_3dgs.py --step inspect --archive /path/to/my_377.tar.gz
    python task1_canonical_3dgs.py --step extract --archive /path/to/my_377.tar.gz
    python task1_canonical_3dgs.py --step data
    python task1_canonical_3dgs.py --step smpl
    python task1_canonical_3dgs.py --step train            [--iterations 300 for a quick test]
    python task1_canonical_3dgs.py --step eval
    python task1_canonical_3dgs.py --step canonical
    python task1_canonical_3dgs.py --step summary
    python task1_canonical_3dgs.py --step all --archive /path/to/my_377.tar.gz
In a notebook:  from task1_canonical_3dgs import *;  cfg = Config(subject="my_377");  step_data(cfg)

Protocol (identical to GauHuman's dataset reader):
    train : camera 4 only, frames 0..495 every 5th (100 images), 1200 iterations, images at half resolution
    test  : the other 22 cameras, frames 0..480 every 30th (374 images)  -> novel VIEWS
    novel : all 23 cameras, frames 500.. every 30th, extracted now and kept for Task 3 (novel POSES)
"""
import argparse
import csv
import glob
import json
import os
import pickle
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ======================================================================================= constants
EXP_SUFFIX = "_100_pose_correction_lbs_offset_split_clone_merge_prune"   # GauHuman's experiment name
MAX_GAUSSIANS = 200_000                                                 # Task 1 limit
TRAIN_VIEW = 4
TRAIN_FRAMES = dict(start=0, interval=5, num=100)
TEST_FRAMES = dict(start=0, interval=30, num=17)
NOVEL_POSE_START, NOVEL_POSE_STEP = 500, 30
ALL_SUBJECTS = ["my_377", "my_386", "my_387", "my_392", "my_393", "my_394"]
PAPER_GAUHUMAN = dict(psnr=31.34, ssim=0.9647, lpips_x1000=30.51,       # GauHuman paper, Table 6
                      num_gaussians=11800, train_minutes=1, fps=189)    # (6-subject ZJU-MoCap average)
SH_C0 = 0.28209479177387814
IMG_EXT = (".jpg", ".jpeg", ".png")


# ======================================================================================= config
@dataclass
class Config:
    subject: str = "my_377"
    gauhuman: str = os.path.join(HERE, "GauHuman")
    results: str = os.path.join(HERE, "results", "task1")
    iterations: int = 1200
    eval_every: int = 200            # train: also evaluate test/train PSNR every N iterations (0 = only at the end)
    archive: str = ""
    fps_repeats: int = 3             # eval: passes over the test views when timing
    turntable_views: int = 24        # canonical: views in the 360-degree render
    no_render: bool = False          # canonical: skip the GPU turntable
    paths: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        gh = os.path.abspath(self.gauhuman)
        exp = f"zju_mocap_refine/{self.subject}{EXP_SUFFIX}"
        res = os.path.join(os.path.abspath(self.results), self.subject)
        os.makedirs(res, exist_ok=True)
        self.paths = dict(
            gauhuman=gh,
            data_rel=f"data/zju_mocap_refine/{self.subject}",   # GauHuman needs 'zju_mocap_refine' in the path
            data=os.path.join(gh, "data", "zju_mocap_refine", self.subject),
            smpl=os.path.join(gh, "assets", "SMPL_NEUTRAL.pkl"),
            exp=exp,
            model_rel=f"output/{exp}",
            model=os.path.join(gh, "output", exp),
            ply=os.path.join(gh, "output", exp, "point_cloud", f"iteration_{self.iterations}", "point_cloud.ply"),
            results=res,
        )


# ======================================================================================= printing helpers
def banner(step, title):
    print(f"\n{'=' * 78}\n{step}: {title}\n{'=' * 78}", flush=True)


def sub(title):
    print(f"\n--- {title}", flush=True)


def show(name, value):
    print(f"   {name:<36} {value}", flush=True)


def check(name, ok, detail=""):
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    return bool(ok)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    show("saved", path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def finish(step, ok, next_hint):
    print(f"\n{step} " + (f"PASSED - {next_hint}" if ok else "has FAIL lines - fix them before continuing."))
    return ok


class Tee:
    """Copy stdout into a log file (used to parse the metrics GauHuman prints)."""
    def __init__(self, path):
        self.file, self.stdout = open(path, "w"), sys.stdout

    def write(self, x):
        self.stdout.write(x)
        self.file.write(x)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


_NUM = re.compile(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+")


def first_number(text):
    m = _NUM.search(text)
    return float(m.group()) if m else None


def parse_eval_lines(log_text):
    """Parse GauHuman lines such as
    '[ITER 1200] Evaluating test #374: L1 tensor(0.01..) PSNR tensor(31.2..) SSIM tensor(..) LPIPS tensor(..)'."""
    out, pat = {}, re.compile(r"\[ITER (\d+)\] Evaluating (\w+) #(\d+):(.*)")
    for line in log_text.splitlines():
        m = pat.search(line)
        if not m:
            continue
        vals = {"iteration": int(m.group(1)), "num_images": int(m.group(3))}
        for key in ("L1", "PSNR", "SSIM", "LPIPS"):
            km = re.search(rf"\b{key}\b(.*?)(?=\b(?:L1|PSNR|SSIM|LPIPS)\b|$)", m.group(4))
            if km:
                vals[key.lower()] = first_number(km.group(1))
        out[m.group(2)] = vals
    return out


def parse_eval_history(log_text):
    """All '[ITER n] Evaluating <split> ...' lines in order: [{'iteration', 'split', 'psnr', ...}, ...]."""
    hist = []
    for line in log_text.splitlines():
        parsed = parse_eval_lines(line)
        for split, vals in parsed.items():
            hist.append(dict(split=split, **vals))
    return hist


def run_gauhuman_script(cfg, script, argv, log_path):
    """Run one of GauHuman's own scripts (train.py / render.py) in this process, logging its output."""
    enter_gauhuman(cfg)
    tee = Tee(log_path)
    old_stdout, old_argv = sys.stdout, sys.argv
    sys.stdout, sys.argv = tee, [script] + argv
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.stdout, sys.argv = old_stdout, old_argv      # train.py replaces sys.stdout (safe_state)
        tee.close()
    with open(log_path) as f:
        return f.read()


def enter_gauhuman(cfg):
    """GauHuman uses paths relative to its own folder, so its code must run from there."""
    gh = cfg.paths["gauhuman"]
    os.chdir(gh)
    if gh not in sys.path:
        sys.path.insert(0, gh)


def gauhuman_model_args(cfg):
    """Build GauHuman's (dataset, pipeline) parameter objects for loading a trained model."""
    from argparse import ArgumentParser
    enter_gauhuman(cfg)
    from arguments import ModelParams, PipelineParams
    parser = ArgumentParser()
    lp, pp = ModelParams(parser), PipelineParams(parser)
    a = parser.parse_args(["-s", cfg.paths["data_rel"], "-m", cfg.paths["model_rel"], "--eval",
                           "--exp_name", cfg.paths["exp"], "--motion_offset_flag", "--smpl_type", "smpl",
                           "--actor_gender", "neutral"])
    return lp.extract(a), pp.extract(a)


def load_trained_scene(cfg):
    """Load the trained Gaussians + MLPs and the dataset cameras (no shuffling)."""
    dataset, pipe = gauhuman_model_args(cfg)
    from scene import Scene, GaussianModel
    gs = GaussianModel(dataset.sh_degree, dataset.smpl_type, dataset.motion_offset_flag, dataset.actor_gender)
    scene = Scene(dataset, gs, load_iteration=cfg.iterations, shuffle=False)
    return scene, gs, pipe


# ======================================================================================= data helpers
def frame_indices(n_frames, start, interval, num):
    return list(range(start, min(start + num * interval, n_frames), interval))


def split_image_lists(annots):
    """GauHuman's train/test lists plus our novel-pose list: [(frame, camera, relative_image_path), ...]."""
    ims = [[p.replace("\\", "/") for p in d["ims"]] for d in annots["ims"]]
    n_frames, n_cams = len(ims), len(ims[0])
    train = [(f, TRAIN_VIEW, ims[f][TRAIN_VIEW]) for f in frame_indices(n_frames, **TRAIN_FRAMES)]
    test = [(f, v, ims[f][v]) for f in frame_indices(n_frames, **TEST_FRAMES)
            for v in range(n_cams) if v != TRAIN_VIEW]             # same order as GauHuman's test set
    novel = [(f, v, ims[f][v]) for f in range(NOVEL_POSE_START, n_frames, NOVEL_POSE_STEP) for v in range(n_cams)]
    return ims, train, test, novel


def mask_path_for(image_rel):
    return image_rel.replace("images", "mask").rsplit(".", 1)[0] + ".png"


def load_annots(cfg):
    return np.load(os.path.join(cfg.paths["data"], "annots.npy"), allow_pickle=True).item()


def read_smpl_pickle(path):
    """Same loader as GauHuman (latin1 pickle), without importing its GPU code."""
    with open(path, "rb") as f:
        u = pickle._Unpickler(f)
        u.encoding = "latin1"
        return u.load()


def smpl_numpy_model(cfg):
    """GauHuman's numpy SMPL (CPU). It always reads assets/SMPL_NEUTRAL.pkl relative to GauHuman/."""
    enter_gauhuman(cfg)
    from smpl.smpl_numpy import SMPL
    return SMPL(sex="neutral", model_dir="assets")


def big_pose():
    """GauHuman's canonical 'big pose' (dataset_readers.py): hips +-45 deg (legs apart), ankles -+30 deg (feet flat), arms as in the T-pose."""
    poses = np.zeros(72, dtype=np.float32)
    poses[5], poses[8] = np.deg2rad(45), np.deg2rad(-45)
    poses[23], poses[26] = np.deg2rad(-30), np.deg2rad(30)
    return poses


def rodrigues(rotvec):
    import cv2
    return cv2.Rodrigues(np.asarray(rotvec, np.float64).reshape(3, 1))[0]


def plt_module():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ======================================================================================= KNN fallback
# GauHuman does `from knn_cuda import KNN` (github.com/unlimblue/KNN_CUDA), but KNN_CUDA's prebuilt wheel link
# now returns 404. GauHuman only needs exact nearest neighbours (k=1: Gaussian -> nearest SMPL vertex for skinning
# weights and 5 cm pruning; k=2: nearest neighbour for densification), so an exact brute-force PyTorch search
# returns the same neighbours. --step patch writes it as GauHuman/knn_cuda.py when KNN_CUDA is not installed.
KNN_FALLBACK_SOURCE = '''"""Pure-PyTorch drop-in for KNN_CUDA's KNN (written by task1_canonical_3dgs.py --step patch, v3).
Exact k-nearest-neighbour search; returns (Euclidean distances, int64 indices) like KNN_CUDA.
Step 1: a fast float32 search (|q|^2 + |r|^2 - 2 q.r with one matrix multiply) keeps k+4 candidates per query.
Step 2: the candidates are re-measured exactly in float64 and the k nearest are returned (exact to ~1e-8 m)."""
import torch


class KNN(torch.nn.Module):
    def __init__(self, k, transpose_mode=False):
        super().__init__()
        self.k, self.transpose_mode = k, transpose_mode

    @torch.no_grad()
    def forward(self, ref, query):
        # transpose_mode=True : ref (B, Nr, D), query (B, Nq, D) -> dist, idx (B, Nq, k)
        # transpose_mode=False: ref (B, D, Nr), query (B, D, Nq) -> dist, idx (B, k, Nq)
        if not self.transpose_mode:
            ref, query = ref.transpose(1, 2), query.transpose(1, 2)
        ref64, query64 = ref.double().contiguous(), query.double().contiguous()
        center = ref64.mean(1, keepdim=True)                 # centring keeps float32 accurate
        r32, q32all = (ref64 - center).float(), (query64 - center).float()
        B, n_ref, n_query = ref.shape[0], ref.shape[1], query.shape[1]
        kc = min(self.k + 4, n_ref)
        rr = (r32 * r32).sum(-1).unsqueeze(1)                # (B, 1, Nr)
        chunk = max(1, int(5e7 // max(n_ref, 1)))            # about 0.2 GB of float32 per chunk
        dists, idxs = [], []
        for s in range(0, n_query, chunk):
            q = q32all[:, s:s + chunk]
            d2 = (q * q).sum(-1, keepdim=True) + rr - 2 * torch.bmm(q, r32.transpose(1, 2))
            cand = d2.topk(kc, dim=-1, largest=False, sorted=False).indices          # (B, c, kc)
            rc = torch.stack([ref64[b][cand[b]] for b in range(B)])                   # (B, c, kc, D)
            dd = ((query64[:, s:s + chunk, None, :] - rc) ** 2).sum(-1)               # exact, float64
            v, j = dd.topk(self.k, dim=-1, largest=False, sorted=True)
            idxs.append(cand.gather(-1, j))
            dists.append(v.sqrt().float())
        dist, idx = torch.cat(dists, 1), torch.cat(idxs, 1)
        if not self.transpose_mode:
            dist, idx = dist.transpose(1, 2), idx.transpose(1, 2)
        return dist, idx
'''


def installed_knn_cuda_works():
    """True if a real (compiled) KNN_CUDA package imports, ignoring any fallback file inside GauHuman/."""
    code = "import knn_cuda, os, sys; sys.exit(0 if 'GauHuman' not in os.path.dirname(knn_cuda.__file__) else 1)"
    try:
        return subprocess.run([sys.executable, "-c", code], cwd=os.path.expanduser("~"),
                              capture_output=True, timeout=600).returncode == 0
    except Exception:  # noqa: BLE001
        return False


# ======================================================================================= step: patch
def step_patch(cfg):
    """Idempotent compatibility fixes to GauHuman. Run BEFORE building its CUDA extensions.
    1) simple-knn uses FLT_MAX without <cfloat>        -> build error with some compilers
    2) the rasterizer uses uint32_t without <cstdint>   -> build error with GCC >= 13
    3) dataset_readers.py builds PIL images from int8 arrays; Pillow >= 11 (Kaggle/Colab) rejects them.
       uint8 gives identical pixel values (0..255).
    4) if KNN_CUDA is not installed (its wheel link is dead), write the exact PyTorch fallback GauHuman/knn_cuda.py."""
    banner("STEP patch", "Compatibility fixes to GauHuman")
    gh = cfg.paths["gauhuman"]
    ok = check("GauHuman folder exists", os.path.isdir(gh), gh)
    if not ok:
        return False
    edits = [
        ("submodules/simple-knn/simple_knn.cu", "prepend", "#include <cfloat>\n"),
        ("submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h", "prepend", "#include <cstdint>\n"),
        ("scene/dataset_readers.py", "replace", ("dtype=np.byte", "dtype=np.uint8")),
    ]
    for rel, kind, arg in edits:
        path = os.path.join(gh, rel)
        if not os.path.isfile(path):
            check(f"{rel} found", False)
            ok = False
            continue
        with open(path) as f:
            text = f.read()
        if kind == "prepend" and arg.strip() not in text:
            text, changed = arg + text, True
        elif kind == "replace" and arg[0] in text:
            text, changed = text.replace(arg[0], arg[1]), True
        else:
            changed = False
        if changed:
            with open(path, "w") as f:
                f.write(text)
        show(rel, "patched" if changed else "already ok")
    shim = os.path.join(gh, "knn_cuda.py")
    current = open(shim).read() if os.path.isfile(shim) else None
    if current is not None and "written by task1_canonical_3dgs.py" in current and current != KNN_FALLBACK_SOURCE:
        with open(shim, "w") as f:
            f.write(KNN_FALLBACK_SOURCE)
        show("knn_cuda.py (PyTorch KNN fallback)", "updated to the current (faster) version")
    elif current is not None:
        show("knn_cuda.py (PyTorch KNN fallback)", "already present and up to date")
    elif installed_knn_cuda_works():
        show("knn_cuda", "compiled KNN_CUDA is installed - no fallback needed")
    else:
        with open(shim, "w") as f:
            f.write(KNN_FALLBACK_SOURCE)
        show("knn_cuda.py (PyTorch KNN fallback)", f"written to {shim} (KNN_CUDA not installed)")
    return finish("STEP patch", ok, "now build the CUDA extensions (see setup instructions), then --step env.")


# ======================================================================================= step: env
def step_env(cfg):
    banner("STEP env", "Environment and GPU check")
    import importlib
    import platform
    rep, ok = {}, True

    def cmd(c):
        try:
            return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"n/a ({e})"

    sub("env.1 System")
    rep.update(python=sys.version.split()[0], platform=platform.platform(),
               nvcc=cmd("nvcc --version | tail -n 2 | head -n 1"),
               nvidia_smi=cmd("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader"))
    for k, v in rep.items():
        show(k, v)

    sub("env.2 PyTorch and GPU")
    import torch
    rep.update(torch=torch.__version__, torch_cuda=torch.version.cuda)
    show("torch", f"{torch.__version__} (CUDA {torch.version.cuda})")
    ok &= check("CUDA GPU visible to PyTorch", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        rep.update(gpu=p.name, gpu_memory_GB=round(p.total_memory / 1e9, 2), compute_capability=f"{p.major}.{p.minor}")
        show("GPU 0", f"{p.name}, {rep['gpu_memory_GB']} GB, compute {p.major}.{p.minor}")
        show("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "(not set)"))

    sub("env.3 Python packages")
    for mod in ["numpy", "scipy", "cv2", "imageio", "PIL", "plyfile", "lpips", "h5py", "matplotlib", "tqdm"]:
        try:
            m = importlib.import_module(mod)
            rep[f"pkg_{mod}"] = getattr(m, "__version__", "ok")
            ok &= check(f"import {mod}", True, rep[f"pkg_{mod}"])
        except Exception as e:  # noqa: BLE001
            ok &= check(f"import {mod}", False, str(e))

    sub("env.4 GauHuman CUDA extensions")
    if cfg.paths["gauhuman"] not in sys.path:
        sys.path.insert(0, cfg.paths["gauhuman"])          # so GauHuman/knn_cuda.py (fallback) is found, as in training
    for mod in ["diff_gaussian_rasterization", "simple_knn._C", "knn_cuda"]:
        try:
            importlib.import_module(mod)
            ok &= check(f"import {mod}", True)
        except Exception as e:  # noqa: BLE001
            ok &= check(f"import {mod}", False, str(e))
    try:
        import knn_cuda
        fallback = os.path.dirname(os.path.abspath(knn_cuda.__file__)) == cfg.paths["gauhuman"]
        rep["knn"] = "PyTorch fallback (GauHuman/knn_cuda.py)" if fallback else f"KNN_CUDA at {knn_cuda.__file__}"
        show("KNN implementation", rep["knn"])
        if torch.cuda.is_available():
            ref, qry = torch.rand(1, 6890, 3, device="cuda"), torch.rand(1, 500, 3, device="cuda")
            d, i = knn_cuda.KNN(k=2, transpose_mode=True)(ref, qry)
            brute = torch.cdist(qry, ref, compute_mode="donot_use_mm_for_euclid_dist").topk(2, dim=-1, largest=False)
            match = (i.long() == brute.indices).float().mean().item()
            ok &= check("KNN returns exact nearest neighbours", match > 0.999 and
                        torch.allclose(d.float(), brute.values, atol=1e-3),
                        f"index match {match * 100:.2f}%, dist {tuple(d.shape)}, idx {i.dtype}")
    except Exception as e:  # noqa: BLE001
        ok &= check("KNN test", False, repr(e) + " - run --step patch to add the PyTorch fallback")

    sub("env.5 Rasterizer smoke test: 3 Gaussians -> 128x128 image")
    try:
        import math
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        fov = math.radians(60)
        t = math.tan(fov / 2)
        view = torch.eye(4, device="cuda")                       # camera at origin looking down +z
        proj = torch.zeros(4, 4, device="cuda")                  # OpenGL-style projection (as in 3DGS)
        zn, zf = 0.01, 100.0
        proj[0, 0], proj[1, 1], proj[3, 2] = 1 / t, 1 / t, 1.0
        proj[2, 2], proj[2, 3] = zf / (zf - zn), -(zf * zn) / (zf - zn)
        full = view.unsqueeze(0).bmm(proj.transpose(0, 1).unsqueeze(0)).squeeze(0)
        settings = GaussianRasterizationSettings(
            image_height=128, image_width=128, tanfovx=t, tanfovy=t, bg=torch.zeros(3, device="cuda"),
            scale_modifier=1.0, viewmatrix=view, projmatrix=full, sh_degree=0,
            campos=torch.zeros(3, device="cuda"), prefiltered=False, debug=False)
        means = torch.tensor([[0, 0, 3], [0.6, 0, 3], [-0.6, 0.4, 3]], dtype=torch.float32, device="cuda")
        out = GaussianRasterizer(settings)(
            means3D=means, means2D=torch.zeros_like(means, requires_grad=True),
            opacities=torch.full((3, 1), 0.9, device="cuda"),
            colors_precomp=torch.eye(3, device="cuda"), scales=torch.full((3, 3), 0.15, device="cuda"),
            rotations=torch.tensor([[1.0, 0, 0, 0]] * 3, device="cuda"))
        img = out[0]
        show("rendered", f"shape {tuple(img.shape)}, max {img.max().item():.3f}, "
                         f"lit pixels {(img.sum(0) > 0.05).sum().item()}")
        ok &= check("rasterizer draws something", img.max().item() > 0.1)
    except Exception as e:  # noqa: BLE001
        ok &= check("rasterizer smoke test", False, repr(e))

    sub("env.6 Files GauHuman needs")
    ok &= check("GauHuman folder", os.path.isdir(cfg.paths["gauhuman"]), cfg.paths["gauhuman"])
    ok &= check("assets/SMPL_NEUTRAL.pkl", os.path.isfile(cfg.paths["smpl"]), cfg.paths["smpl"])
    rep["all_pass"] = bool(ok)
    save_json(rep, os.path.join(cfg.paths["results"], "env_report.json"))
    return finish("STEP env", ok, "go to --step inspect.")


# ======================================================================================= step: inspect
def step_inspect(cfg):
    banner("STEP inspect", f"Contents of {os.path.basename(cfg.archive)} (streamed, not unpacked)")
    from collections import defaultdict
    if not cfg.archive or not os.path.isfile(cfg.archive):
        return check("archive given with --archive", False, cfg.archive or "missing")
    show("archive", cfg.archive)
    show("size on disk", f"{os.path.getsize(cfg.archive) / 1e9:.2f} GB")
    counts, sizes, examples = defaultdict(int), defaultdict(int), {}
    required = ["annots.npy", "images", "mask", "smpl_params", "smpl_vertices"]
    found = {r: False for r in required}
    n = total = 0
    t0 = time.time()
    with tarfile.open(cfg.archive, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            for r in required:
                if r in parts:
                    found[r] = True
            key = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else ".")
            counts[key] += 1
            sizes[key] += m.size
            examples.setdefault(key, m.name)
            n, total = n + 1, total + m.size
            if n % 20000 == 0:
                print(f"   ... {n} files, {total / 1e9:.1f} GB, {time.time() - t0:.0f} s", flush=True)
    sub("inspect.1 Top-level folders (files, size, example)")
    for k in sorted(counts):
        print(f"   {k:<32} {counts[k]:>7} files {sizes[k] / 1e6:>10.1f} MB   e.g. {examples[k]}")
    show("total", f"{n} files, {total / 1e9:.2f} GB uncompressed, listed in {time.time() - t0:.0f} s")
    sub("inspect.2 Required content")
    ok = True
    for r in required:
        ok &= check(f"contains {r}", found[r])
    show("note", "GauHuman reads only these; other folders (normal/, lbs/, easymocap/, ...) are skipped by extract")
    save_json(dict(archive=cfg.archive, files=n, uncompressed_bytes=total,
                   folders={k: dict(files=counts[k], bytes=sizes[k], example=examples[k]) for k in counts}),
              os.path.join(cfg.paths["results"], "archive_manifest.json"))
    return finish("STEP inspect", ok, "go to --step extract.")


# ======================================================================================= step: extract
def step_extract(cfg):
    """One streamed pass over the archive, keeping only what GauHuman's ZJU-MoCap reader opens:
    annots.npy, smpl_params/<frame>.npy, smpl_vertices/<frame>.npy, and the images + masks of the
    train / test / novel-pose splits. Everything else (normal/, lbs/, smpl_lbs/, easymocap/, schp/, colmap/, ...)
    is skipped. Images met before annots.npy are written provisionally and pruned once the splits are known."""
    banner("STEP extract", f"Extract the GauHuman subset of {cfg.subject}")
    if not cfg.archive or not os.path.isfile(cfg.archive):
        return check("archive given with --archive", False, cfg.archive or "missing")
    from collections import defaultdict
    out = cfg.paths["data"]
    os.makedirs(out, exist_ok=True)
    show("archive", cfg.archive)
    show("output folder", out)
    show("kept", "annots.npy, smpl_params/, smpl_vertices/, split images + masks")

    sub("extract.1 Single pass over the archive")
    t0 = time.time()
    prefix, keep, annots = None, None, None
    provisional, skipped = [], defaultdict(int)
    written = scanned = 0

    def write(member, rel):
        member.name = rel
        if hasattr(tarfile, "data_filter"):
            tf.extract(member, out, filter="data")
        else:
            tf.extract(member, out)

    with tarfile.open(cfg.archive, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            scanned += 1
            if scanned % 20000 == 0:
                print(f"   ... {scanned} files scanned, {written} written, {time.time() - t0:.0f} s", flush=True)
            if prefix is None:                                   # e.g. 'my_377/' (top folder inside the archive)
                parts = m.name.split("/")
                prefix = parts[0] + "/" if len(parts) > 1 else ""
            rel = m.name[len(prefix):] if m.name.startswith(prefix) else m.name
            top = rel.split("/")[0]
            if rel == "annots.npy":
                write(m, rel)
                written += 1
                annots = np.load(os.path.join(out, "annots.npy"), allow_pickle=True).item()
                ims, train, test, novel = split_image_lists(annots)
                keep = {r for _, _, r in train + test + novel} | {mask_path_for(r) for _, _, r in train + test + novel}
                drop = [r for r in provisional if r not in keep]
                for r in drop:
                    os.remove(os.path.join(out, r))
                written -= len(drop)
                print(f"   found annots.npy after {scanned} files: {len(ims)} frames x {len(ims[0])} cameras; "
                      f"train/test/novel = {len(train)}/{len(test)}/{len(novel)}; pruned {len(drop)} early images",
                      flush=True)
            elif top in ("smpl_params", "smpl_vertices"):
                write(m, rel)
                written += 1
            elif top in ("images", "mask"):
                if keep is None:                                  # splits not known yet: keep for now
                    write(m, rel)
                    provisional.append(rel)
                    written += 1
                elif rel in keep:
                    write(m, rel)
                    written += 1
                else:
                    skipped[top] += 1
            else:
                skipped[top] += 1
    show("files scanned / written", f"{scanned} / {written}")
    show("skipped (not used by GauHuman)", ", ".join(f"{k}:{v}" for k, v in sorted(skipped.items())) or "none")
    show("time", f"{time.time() - t0:.0f} s")
    if annots is None:
        return check("annots.npy found in archive", False)

    sub("extract.2 Verify")
    ims, train, test, novel = split_image_lists(annots)
    ok = True
    for name, split in [("train", train), ("test", test), ("novel", novel)]:
        miss = [r for _, _, r in split if not os.path.isfile(os.path.join(out, r))]
        miss_m = [r for _, _, r in split if not os.path.isfile(os.path.join(out, mask_path_for(r)))]
        ok &= check(f"{name}: {len(split)} images present", not miss, f"missing e.g. {miss[:2]}" if miss else "")
        ok &= check(f"{name}: {len(split)} masks present", not miss_m, f"missing e.g. {miss_m[:2]}" if miss_m else "")
    frames = sorted({int(os.path.basename(r).split(".")[0]) for _, _, r in train + test + novel})
    for folder in ["smpl_params", "smpl_vertices"]:
        miss = [f for f in frames if not os.path.isfile(os.path.join(out, folder, f"{f}.npy"))]
        ok &= check(f"{folder}/<frame>.npy for {len(frames)} frames", not miss, f"missing e.g. {miss[:3]}" if miss else "")
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
    show("subset size on disk", f"{size / 1e9:.2f} GB")
    save_json(dict(archive=cfg.archive, out=out, prefix=prefix, frames=len(ims), cameras=len(ims[0]),
                   n_train=len(train), n_test=len(test), n_novel=len(novel), files_written=written,
                   skipped=dict(skipped), bytes=size, all_present=ok),
              os.path.join(cfg.paths["results"], "extraction_manifest.json"))
    return finish("STEP extract", ok, "go to --step data.")


# ======================================================================================= step: data
def step_data(cfg):
    banner("STEP data", f"Cameras, images, masks and SMPL fits of {cfg.subject}")
    import cv2
    import imageio.v2 as imageio
    plt = plt_module()
    d, res = cfg.paths["data"], cfg.paths["results"]
    annots = load_annots(cfg)
    cams = annots["cams"]
    ims, train, test, novel = split_image_lists(annots)
    n_cams = len(cams["K"])
    summary = dict(cameras=n_cams, frames=len(ims), n_train=len(train), n_test=len(test), n_novel=len(novel))

    sub("data.1 annots.npy")
    show("keys / camera keys", f"{list(annots.keys())} / {list(cams.keys())}")
    show("cameras x frames", f"{n_cams} x {len(ims)}")
    for k, unit in [("K", "pixels"), ("R", "world->camera"), ("T", "mm"), ("D", "distortion")]:
        show(f"{k}[{TRAIN_VIEW}] ({unit})", np.round(np.asarray(cams[k][TRAIN_VIEW], np.float64), 3).ravel().tolist())

    sub("data.2 Splits")
    show("train", f"{len(train)} images: camera {TRAIN_VIEW}, frames {train[0][0]}..{train[-1][0]} every 5th")
    show("test (novel views)", f"{len(test)} images: {n_cams - 1} cameras x {len(test) // (n_cams - 1)} frames")
    show("novel poses (Task 3)", f"{len(novel)} images (frames >= {NOVEL_POSE_START})")

    sub("data.3 One training image and its mask")
    f0, v0, rel = train[0]
    img = imageio.imread(os.path.join(d, rel))
    msk = imageio.imread(os.path.join(d, mask_path_for(rel)))
    msk = msk[..., 0] if msk.ndim == 3 else msk
    fg = msk != 0
    show("image", f"{rel}  shape {img.shape}  dtype {img.dtype}  range [{img.min()}, {img.max()}]")
    show("mask", f"shape {msk.shape}  values {np.unique(msk)[:6].tolist()}  foreground {fg.mean() * 100:.1f}%")
    ok = check("image and mask sizes match", img.shape[:2] == msk.shape[:2])
    summary.update(image_shape=list(img.shape), foreground_fraction=float(fg.mean()))

    sub("data.4 SMPL fit of that frame")
    sp = np.load(os.path.join(d, "smpl_params", f"{f0}.npy"), allow_pickle=True).item()
    verts = np.load(os.path.join(d, "smpl_vertices", f"{f0}.npy"))
    for k, v in sp.items():
        v = np.asarray(v, np.float64)
        show(f"smpl_params['{k}']", f"shape {v.shape}  first {np.round(v.ravel()[:4], 3).tolist()}")
    show("smpl_vertices", f"shape {verts.shape}  extent {np.round(np.ptp(verts, 0).astype(float), 2).tolist()} m")
    height = float(np.ptp(verts, axis=0).max())
    check("plausible body size (1.2-2.2 m; informational)", 1.2 < height < 2.2, f"{height:.2f} m")

    sub("data.5 Calibration: project SMPL vertices into the raw image")
    K, D = np.asarray(cams["K"][v0], np.float64), np.asarray(cams["D"][v0], np.float64).ravel()
    R, T = np.asarray(cams["R"][v0], np.float64), np.asarray(cams["T"][v0], np.float64).reshape(3, 1) / 1000.0
    px = cv2.projectPoints(verts.astype(np.float64), cv2.Rodrigues(R)[0], T, K, D)[0].reshape(-1, 2)
    H, W = msk.shape
    inside = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    pxi = px[inside].astype(int)
    on_mask = float(fg[pxi[:, 1], pxi[:, 0]].mean()) if len(pxi) else 0.0
    # outline vertices often land 1-2 px outside a tight mask, so also count vertices within a small margin
    tol = max(3, round(0.01 * max(H, W)))                                  # 1% of the image size (10 px at 1024)
    fg_tol = cv2.dilate(fg.astype(np.uint8), np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)) > 0
    on_tol = float(fg_tol[pxi[:, 1], pxi[:, 0]].mean()) if len(pxi) else 0.0
    show("vertices inside image / on mask", f"{inside.mean() * 100:.1f}% / {on_mask * 100:.1f}% "
                                            f"(within {tol} px: {on_tol * 100:.1f}%)")
    ok &= check(f"cameras and SMPL agree (>= 90% of vertices within {tol} px of the mask)", on_tol >= 0.90)
    summary["smpl_on_mask_fraction"] = on_mask
    summary["smpl_within_tol_fraction"] = on_tol

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.5))
    ax[0].imshow(img); ax[0].set_title(f"frame {f0}, camera {v0}")
    ax[1].imshow(fg, cmap="gray"); ax[1].set_title(f"mask ({fg.mean() * 100:.1f}% foreground)")
    ax[2].imshow(img); ax[2].scatter(px[::7, 0], px[::7, 1], s=0.3, c="lime")
    ax[2].set_xlim(0, W); ax[2].set_ylim(H, 0); ax[2].set_title(f"SMPL vertices projected ({on_mask * 100:.0f}% on mask)")
    [a.axis("off") for a in ax]
    fig.savefig(os.path.join(res, "fig_data_sample.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    show("saved", os.path.join(res, "fig_data_sample.png"))

    cols = 6
    rows = int(np.ceil(n_cams / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.4 * rows))
    for v, a in enumerate(axs.flat):
        a.axis("off")
        if v < n_cams and os.path.isfile(os.path.join(d, ims[0][v])):
            a.imshow(imageio.imread(os.path.join(d, ims[0][v]))[::4, ::4])
            a.set_title(f"cam {v}" + (" (TRAIN)" if v == TRAIN_VIEW else ""), fontsize=9,
                        color="red" if v == TRAIN_VIEW else "black")
    fig.savefig(os.path.join(res, "fig_all_cameras.png"), dpi=100, bbox_inches="tight"); plt.close(fig)
    show("saved", os.path.join(res, "fig_all_cameras.png"))
    save_json(summary, os.path.join(res, "dataset_summary.json"))
    return finish("STEP data", ok, "open fig_data_sample.png to confirm, then --step smpl.")


# ======================================================================================= step: smpl
JOINTS = ["pelvis", "L_hip", "R_hip", "spine1", "L_knee", "R_knee", "spine2", "L_ankle", "R_ankle", "spine3",
          "L_foot", "R_foot", "neck", "L_collar", "R_collar", "head", "L_shoulder", "R_shoulder", "L_elbow",
          "R_elbow", "L_wrist", "R_wrist", "L_hand", "R_hand"]


def step_smpl(cfg):
    banner("STEP smpl", "SMPL model check and canonical pose")
    plt = plt_module()
    res = cfg.paths["results"]
    result = {}

    sub("smpl.1 SMPL_NEUTRAL.pkl")
    raw = read_smpl_pickle(cfg.paths["smpl"])
    for k in ["v_template", "shapedirs", "posedirs", "J_regressor", "weights", "kintree_table", "f"]:
        shape = raw[k].shape if hasattr(raw[k], "shape") else len(raw[k])
        show(k, f"{type(raw[k]).__name__}  shape {shape}")
    w = np.asarray(raw["weights"])
    ok = check("6890 vertices x 24 joints", w.shape == (6890, 24))
    ok &= check("weights per vertex sum to 1", np.allclose(w.sum(1), 1, atol=1e-4))
    ok &= check("10 shape components", np.asarray(raw["shapedirs"]).shape[-1] == 10, "GauHuman's numpy SMPL assumes 10")

    sub("smpl.2 Rebuild frame 0 with our SMPL and compare with the dataset")
    smpl = smpl_numpy_model(cfg)
    sp = np.load(os.path.join(cfg.paths["data"], "smpl_params", "0.npy"), allow_pickle=True).item()
    v_local, _ = smpl(np.asarray(sp["poses"], np.float32).reshape(72), np.asarray(sp["shapes"], np.float32).reshape(10))
    v_world = v_local @ rodrigues(sp["Rh"]).T + np.asarray(sp["Th"]).reshape(1, 3)   # EasyMocap convention
    err = np.linalg.norm(v_world - np.load(os.path.join(cfg.paths["data"], "smpl_vertices", "0.npy")), axis=1) * 1000
    show("vertex error", f"mean {err.mean():.2f} mm, max {err.max():.2f} mm")
    ok &= check("SMPL model matches the dataset (mean < 10 mm)", err.mean() < 10,
                "" if err.mean() < 10 else "use the SMPLify neutral model basicModel_neutral_lbs_10_207_0_v1.0.0.pkl")
    result.update(vertex_error_mean_mm=float(err.mean()), vertex_error_max_mm=float(err.max()))

    sub("smpl.3 Canonical big pose (where the Gaussians live)")
    v_can, j_can = smpl(big_pose(), np.zeros(10, np.float32))
    dominant = w.argmax(1)
    counts = np.bincount(dominant, minlength=24)
    show("canonical vertices / joints", f"{v_can.shape} / {j_can.shape}, extent {np.round(np.ptp(v_can, 0), 2).tolist()} m")
    show("initial Gaussians", "one per canonical SMPL vertex = 6890")
    show("vertices per dominant bone (top 5)", ", ".join(f"{JOINTS[j]}:{counts[j]}" for j in np.argsort(-counts)[:5]))
    result["canonical_extent_m"] = np.ptp(v_can, 0).tolist()
    fig = plt.figure(figsize=(11, 5.5))
    for i, (title, a, b) in enumerate([("front (x-y)", 0, 1), ("side (z-y)", 2, 1)]):
        ax = fig.add_subplot(1, 2, i + 1)
        ax.scatter(v_can[:, a], v_can[:, b], c=dominant, cmap="tab20", s=0.6)
        ax.scatter(j_can[:, a], j_can[:, b], c="k", s=12)
        ax.set_title(f"canonical big pose, {title}\ncolour = bone with largest skinning weight")
        ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(os.path.join(res, "fig_smpl_canonical.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    show("saved", os.path.join(res, "fig_smpl_canonical.png"))
    save_json(result, os.path.join(res, "smpl_check.json"))
    return finish("STEP smpl", ok, "go to --step train.")


# ======================================================================================= step: train
class GpuMonitor(threading.Thread):
    """Polls nvidia-smi every 0.5 s.
    peak_mb       : peak GPU memory used by THIS process (--query-compute-apps, matched by PID) - what we report
    peak_total_mb : peak memory used on the whole GPU by all programs (other users included) - context only"""
    def __init__(self):
        super().__init__(daemon=True)
        self.pid = os.getpid()
        self.gpu = (os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0")
        self.peak_mb = self.peak_total_mb = self.samples = 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                mine = [int(m) for p_, m in (l.split(",") for l in apps.stdout.strip().splitlines() if "," in l)
                        if p_.strip().isdigit() and int(p_) == self.pid]
                if mine:
                    self.peak_mb = max(self.peak_mb, sum(mine))
                    self.samples += 1
                tot = subprocess.run(["nvidia-smi", "-i", self.gpu, "--query-gpu=memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                self.peak_total_mb = max(self.peak_total_mb, int(tot.stdout.split()[0]))
            except Exception:  # noqa: BLE001
                pass
            self._halt.wait(0.5)

    def stop(self):
        self._halt.set()


def densify_iterations(iterations, start=400, interval=100, until=1000):
    """Iterations at which GauHuman densifies/prunes (train.py with its default OptimizationParams)."""
    return [it for it in range(1, iterations + 1) if start < it < until and it % interval == 0]


def read_tensorboard_scalars(model_dir, tags):
    """Read scalar curves from the newest TensorBoard event file GauHuman wrote in model_dir."""
    files = sorted(glob.glob(os.path.join(model_dir, "events.out.tfevents.*")), key=os.path.getmtime)
    if not files:
        return {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        show("tensorboard", "not installed - loss curve skipped (pip install tensorboard)")
        return {}
    ea = EventAccumulator(files[-1], size_guidance={"scalars": 0})
    ea.Reload()
    have = set(ea.Tags().get("scalars", []))
    return {t: (np.array([e.step for e in ea.Scalars(t)]), np.array([e.value for e in ea.Scalars(t)]))
            for t in tags if t in have}


def plot_training_curves(cfg, log_text, n_final):
    """fig_training_curves.png: (a) loss per iteration, (b) number of Gaussians, (c) PSNR during training."""
    plt = plt_module()
    res = cfg.paths["results"]
    curves = read_tensorboard_scalars(cfg.paths["model"], ["train_loss_patches/total_loss", "train_loss_patches/l1_loss"])

    # number of Gaussians: initial count, then GauHuman's 'total points num: N prune num: P' at each densification
    init = [int(x) for x in re.findall(r"Number of points at initialisation\s*:\s*(\d+)", log_text)]
    after = [int(n) - int(p) for n, p in re.findall(r"total points num:\s*(\d+)\s+prune num:\s*(\d+)", log_text)]
    d_its = densify_iterations(cfg.iterations)[: len(after)]
    g_its = [0] + d_its + [cfg.iterations]
    g_num = [init[0] if init else 6890] + after[: len(d_its)] + [n_final]

    hist = parse_eval_history(log_text)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    if curves:
        for tag, label, colour in [("train_loss_patches/total_loss", "total loss", "#1f4e79"),
                                   ("train_loss_patches/l1_loss", "L1 (photometric)", "#d08c2f")]:
            if tag in curves:
                it, v = curves[tag]
                k = max(1, len(v) // 60)
                smooth = np.convolve(v, np.ones(k) / k, mode="valid")
                ax[0].plot(it, v, color=colour, alpha=0.15, lw=0.6)
                ax[0].plot(it[k - 1:], smooth, color=colour, lw=1.6, label=label)
        ax[0].set_yscale("log"); ax[0].legend()
    else:
        ax[0].text(0.5, 0.5, "no TensorBoard log found", ha="center", va="center", transform=ax[0].transAxes)
    ax[0].set_title("(a) training loss (faint: per iteration, bold: moving average)")
    ax[0].set_xlabel("iteration")
    ax[1].step(g_its, g_num, where="post", color="#1f4e79", marker="o", ms=3)
    for x in d_its:
        ax[1].axvline(x, color="grey", lw=0.5, ls=":")
    ax[1].set_title(f"(b) number of Gaussians (final {n_final:,}; limit {MAX_GAUSSIANS:,})")
    ax[1].set_xlabel("iteration (dotted: densify / prune steps)")
    for split, colour in [("test", "#c0392b"), ("train", "#1f4e79")]:
        pts = [(h["iteration"], h["psnr"]) for h in hist if h["split"] == split and h.get("psnr") is not None]
        if pts:
            ax[2].plot(*zip(*pts), marker="o", color=colour, label=f"{split} ({'22 unseen cameras' if split == 'test' else 'camera 4'})")
    ax[2].set_title("(c) PSNR during training"); ax[2].set_xlabel("iteration"); ax[2].set_ylabel("dB")
    if hist:
        ax[2].legend()
    fig.suptitle(f"{cfg.subject}: GauHuman training", y=1.02)
    out = os.path.join(res, "fig_training_curves.png")
    fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)
    show("saved", out)

    with open(os.path.join(res, "training_curves.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["kind", "iteration", "value"])
        for tag, (it, v) in curves.items():
            wr.writerows([(tag.split("/")[-1], int(i), float(x)) for i, x in zip(it, v)])
        wr.writerows([("num_gaussians", i, n) for i, n in zip(g_its, g_num)])
        wr.writerows([(f"{h['split']}_psnr", h["iteration"], h.get("psnr")) for h in hist])
    show("saved", os.path.join(res, "training_curves.csv"))
    return dict(num_gaussians_curve=list(zip(g_its, g_num)), eval_history=hist,
                loss_points=int(len(next(iter(curves.values()))[0])) if curves else 0)


def step_train(cfg):
    banner("STEP train", f"Train canonical 3DGS (GauHuman) on {cfg.subject}")
    P = cfg.paths
    test_its = sorted(set(range(cfg.eval_every, cfg.iterations, cfg.eval_every) if cfg.eval_every > 0 else [])
                      | {cfg.iterations})            # the last iteration is always evaluated (render.py needs it)
    argv = ["-s", P["data_rel"], "--eval", "--exp_name", P["exp"], "--motion_offset_flag",
            "--smpl_type", "smpl", "--actor_gender", "neutral", "--iterations", str(cfg.iterations),
            "--test_iterations", *map(str, test_its), "--save_iterations", str(cfg.iterations)]
    sub("train.1 Input")
    show("data", P["data"])
    show("model output", P["model"])
    show("command (from GauHuman/)", "python train.py " + " ".join(argv))
    show("evaluated at iterations", f"{test_its} (for the PSNR curve; evaluation is not training time)")
    if not check("data folder exists", os.path.isdir(P["data"])):
        return False

    sub("train.2 Training (GauHuman's progress bar; #pts = number of Gaussians)")
    import torch
    gpu = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()
    mon = GpuMonitor()
    mon.start()
    t0 = time.time()
    log_path = os.path.join(P["results"], "train_log.txt")
    try:
        log = run_gauhuman_script(cfg, "train.py", argv, log_path)
    finally:
        torch.cuda.synchronize()
        wall = time.time() - t0
        mon.stop()

    sub("train.3 Compute cost (rubric: peak VRAM, GPU-hours)")
    alloc, reserved = torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9
    timer = [first_number(l.split("[Elapsed time]:")[1]) for l in log.splitlines() if "[Elapsed time]:" in l]
    show("GPU", gpu)
    show("wall-clock time", f"{wall:.1f} s = {wall / 60:.2f} min (incl. data loading and {len(test_its)} evaluations)")
    show("pure training time (GauHuman timer)", f"{timer[-1]:.1f} s (optimisation only - compare with the paper)"
         if timer else "n/a")
    show("GPU-hours", f"{wall / 3600:.4f}")
    show("peak VRAM allocated / reserved", f"{alloc:.2f} / {reserved:.2f} GB (PyTorch)")
    show("peak VRAM of this process (nvidia-smi)", f"{mon.peak_mb / 1000:.2f} GB ({mon.samples} samples)"
         if mon.samples else "n/a (process not visible to nvidia-smi; PyTorch numbers above are used)")
    show("whole-GPU memory, all users (context)", f"{mon.peak_total_mb / 1000:.2f} GB on GPU {mon.gpu}")
    ok = check("within the 16 GB free-GPU budget", max(reserved, mon.peak_mb / 1000) < 16,
               "this process only; other programs on a shared GPU are not counted")

    sub("train.4 Output model")
    from plyfile import PlyData
    n = PlyData.read(P["ply"]).elements[0].count
    show("canonical model", P["ply"])
    show("number of Gaussians", f"{n:,}")
    ok &= check(f"at most {MAX_GAUSSIANS:,} Gaussians (Task 1)", n <= MAX_GAUSSIANS)

    sub("train.5 Metrics printed by GauHuman at the last iteration")
    metrics = parse_eval_lines(log)
    for split, m in metrics.items():
        show(f"{split} ({m['num_images']} images)", f"PSNR {m.get('psnr')}  SSIM {m.get('ssim')}  LPIPS {m.get('lpips')}")
    ok &= check("test metrics found", "test" in metrics)

    sub("train.6 Training curves")
    curves = plot_training_curves(cfg, log, n)
    show("loss points / densify steps / evaluations",
         f"{curves['loss_points']} / {len(curves['num_gaussians_curve']) - 2} / {len(curves['eval_history'])}")
    save_json(dict(subject=cfg.subject, iterations=cfg.iterations, gpu=gpu, wall_time_s=wall, eval_iterations=test_its,
                   train_compute_time_s=timer[-1] if timer else None, gpu_hours=wall / 3600,
                   peak_vram_allocated_GB=alloc, peak_vram_reserved_GB=reserved,
                   peak_vram_process_GB=mon.peak_mb / 1000 if mon.samples else None,
                   gpu_total_used_all_users_GB=mon.peak_total_mb / 1000, num_gaussians=n, under_200k=n <= MAX_GAUSSIANS,
                   metrics_at_last_iter=metrics, training_curves=curves, command="python train.py " + " ".join(argv),
                   torch=torch.__version__), os.path.join(P["results"], "train_stats.json"))
    return finish("STEP train", ok, "go to --step eval.")


# ======================================================================================= step: eval
def step_eval(cfg):
    banner("STEP eval", f"Held-out views of {cfg.subject}: quality and speed")
    import torch
    plt = plt_module()
    P, res = cfg.paths, cfg.paths["results"]

    sub("eval.1 GauHuman render.py (official protocol)")
    argv = ["-m", P["model_rel"], "--motion_offset_flag", "--smpl_type", "smpl", "--actor_gender", "neutral",
            "--iteration", str(cfg.iterations), "--skip_train"]
    show("command (from GauHuman/)", "python render.py " + " ".join(argv))
    log = run_gauhuman_script(cfg, "render.py", argv, os.path.join(res, "eval_log.txt"))
    official = parse_eval_lines(log).get("test", {})
    fps_lines = [l for l in log.splitlines() if "FPS:" in l]
    official_fps = first_number(fps_lines[-1].split("FPS:")[1]) if fps_lines else None
    show("PSNR / SSIM / LPIPS", f"{official.get('psnr')} / {official.get('ssim')} / {official.get('lpips')}")
    show("LPIPS* (x1000, as in papers)", f"{(official.get('lpips') or 0) * 1000:.2f}")
    show("FPS printed by render.py", f"{official_fps} (timed without GPU sync: optimistic)")

    sub("eval.2 Re-check from the saved PNGs (per image, per camera, person bounding box)")
    import imageio.v2 as imageio
    import lpips as lpips_lib
    enter_gauhuman(cfg)
    from utils.image_utils import psnr as gh_psnr
    from utils.loss_utils import ssim as gh_ssim
    lp = lpips_lib.LPIPS(net="vgg").cuda()
    run_dir = os.path.join(P["model"], "test", f"ours_{cfg.iterations}")
    renders = sorted(glob.glob(os.path.join(run_dir, "renders", "*.png")))
    gts = sorted(glob.glob(os.path.join(run_dir, "gt", "*.png")))
    show("renders / ground truth", f"{len(renders)} / {len(gts)}")
    load = lambda p: imageio.imread(p)[..., :3].astype(np.float32) / 255.0  # noqa: E731
    test_cams = [v for v in range(23) if v != TRAIN_VIEW]
    test_frames = frame_indices(10 ** 6, **TEST_FRAMES)
    rows = []
    with torch.no_grad():
        for i, (rp, gp) in enumerate(zip(renders, gts)):
            r, g = load(rp), load(gp)
            rt = torch.from_numpy(r).permute(2, 0, 1).cuda()          # (3,H,W) in [0,1], as render.py feeds
            gt = torch.from_numpy(g).permute(2, 0, 1).cuda()
            ys, xs = np.where(g.sum(-1) > 0)                          # GT background is black
            sl = (slice(None), slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            rows.append(dict(index=i, frame=test_frames[i // len(test_cams)], camera=test_cams[i % len(test_cams)],
                             psnr=gh_psnr(rt, gt).mean().item(), ssim=gh_ssim(rt, gt).item(),
                             lpips=lp(rt, gt).item(),                        # GauHuman's way ([0,1] input)
                             lpips_norm=lp(rt * 2 - 1, gt * 2 - 1).item(),   # lpips' documented [-1,1] input
                             psnr_bbox=gh_psnr(rt[sl], gt[sl]).mean().item(), ssim_bbox=gh_ssim(rt[sl], gt[sl]).item(),
                             lpips_bbox=lp(rt[sl], gt[sl]).item()))
    with open(os.path.join(res, "per_image_metrics.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("index", "frame", "camera")}
    show("full image  PSNR / SSIM / LPIPS", f"{mean['psnr']:.2f} / {mean['ssim']:.4f} / {mean['lpips']:.4f}")
    show("person bbox PSNR / SSIM / LPIPS", f"{mean['psnr_bbox']:.2f} / {mean['ssim_bbox']:.4f} / {mean['lpips_bbox']:.4f}")
    show("LPIPS with [-1,1] input", f"{mean['lpips_norm']:.4f} (report GauHuman's value; mention this one)")
    show("saved", os.path.join(res, "per_image_metrics.csv"))
    ok = check(f"all {len(test_cams) * len(test_frames)} test images scored", len(rows) == len(test_cams) * len(test_frames))
    ok &= check("re-check matches render.py within 0.3 dB",
                official.get("psnr") is None or abs(mean["psnr"] - official["psnr"]) < 0.3)

    per_cam = {c: float(np.mean([r["psnr"] for r in rows if r["camera"] == c])) for c in test_cams}
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.bar([str(c) for c in per_cam], list(per_cam.values()), color="#5B8DB8")
    ax.axhline(mean["psnr"], color="k", lw=0.8, ls="--", label=f"mean {mean['psnr']:.2f} dB")
    ax.set_ylim(min(per_cam.values()) - 1, max(per_cam.values()) + 1)
    ax.set_xlabel(f"test camera (training camera = {TRAIN_VIEW})"); ax.set_ylabel("PSNR (dB)"); ax.legend()
    ax.set_title(f"{cfg.subject}: novel-view PSNR per camera")
    fig.savefig(os.path.join(res, "fig_psnr_per_camera.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    picks = [rows[int(k)] for k in np.linspace(0, len(rows) - 1, 4)]
    fig, axs = plt.subplots(4, 3, figsize=(9, 12))
    for a, r in zip(axs, picks):
        g, re_ = load(gts[r["index"]]), load(renders[r["index"]])
        a[0].imshow(g); a[0].set_title(f"GT cam {r['camera']} frame {r['frame']}", fontsize=9)
        a[1].imshow(re_); a[1].set_title(f"render PSNR {r['psnr']:.1f}", fontsize=9)
        a[2].imshow(np.abs(g - re_).mean(-1), cmap="inferno", vmin=0, vmax=0.3); a[2].set_title("|error|", fontsize=9)
        [x.axis("off") for x in a]
    fig.savefig(os.path.join(res, "fig_test_views.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    show("saved", "fig_psnr_per_camera.png, fig_test_views.png")

    sub("eval.3 Rendering speed with GPU synchronisation")
    from gaussian_renderer import render
    with torch.no_grad():
        scene, gs, pipe = load_trained_scene(cfg)
        views, bg = scene.getTestCameras(), torch.zeros(3, device="cuda")
        with open(os.path.join(P["model"], "smpl_rot", f"iteration_{cfg.iterations}", "smpl_rot.pickle"), "rb") as f:
            cached = pickle.load(f)["test"]

        def fps(full):
            go = (lambda v: render(v, gs, pipe, bg)) if full else (lambda v: render(v, gs, pipe, bg, **cached[v.pose_id]))
            for v in views[:10]:
                go(v)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(cfg.fps_repeats):
                for v in views:
                    go(v)
            torch.cuda.synchronize()
            return cfg.fps_repeats * len(views) / (time.time() - t0)

        fps_raster, fps_full = fps(False), fps(True)
    show("resolution", f"{views[0].image_width} x {views[0].image_height}")
    show("FPS raster only (cached transforms)", f"{fps_raster:.1f}")
    show("FPS full (pose MLP + LBS + raster)", f"{fps_full:.1f}")
    check("real-time (>= 30 FPS, full pipeline)", fps_full >= 30)
    save_json(dict(subject=cfg.subject, iterations=cfg.iterations, official_render_py=official,
                   official_fps=official_fps, recheck_mean=mean, psnr_per_camera=per_cam, fps_raster=fps_raster,
                   fps_full=fps_full, n_test_images=len(rows)), os.path.join(res, "eval_stats.json"))
    return finish("STEP eval", ok, "go to --step canonical.")


# ======================================================================================= step: canonical
def read_3dgs_ply(path):
    from plyfile import PlyData
    v = PlyData.read(path).elements[0]
    names = [p.name for p in v.properties]
    cols = lambda prefix: np.stack([np.asarray(v[n]) for n in names if n.startswith(prefix)], 1)  # noqa: E731
    return dict(xyz=np.stack([np.asarray(v[c]) for c in "xyz"], 1), f_dc=cols("f_dc_"),
                n_rest=sum(n.startswith("f_rest_") for n in names), opacity_logit=np.asarray(v["opacity"]),
                log_scale=cols("scale_"), rot=cols("rot_"), names=names)


def render_turntable(cfg):
    """Spin the canonical Gaussians (big pose) about the body's vertical axis.
    Canonical space = SMPL local space; place it with frame 0's global rotation R_h and offset Th:
        x_world = R_h (R_y(t) (x - c) + c) + Th  ->  A = R_h R_y,  b = R_h (c - R_y c) + Th
    GauHuman's renderer applies A to the means and Sigma' = A Sigma A^T to the covariances."""
    import imageio.v2 as imageio
    import torch
    plt = plt_module()
    res = cfg.paths["results"]
    frames = []
    with torch.no_grad():
        scene, gs, pipe = load_trained_scene(cfg)
        from gaussian_renderer import render
        view = scene.getTestCameras()[0]
        R_h = view.smpl_param["R"].reshape(3, 3).float()
        Th = view.smpl_param["Th"].reshape(3).float()
        xyz = gs.get_xyz
        n, c = xyz.shape[0], xyz.mean(0)
        bg = torch.ones(3, device="cuda")
        for k in range(cfg.turntable_views):
            t = 2 * np.pi * k / cfg.turntable_views
            Ry = torch.tensor([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]],
                              dtype=torch.float32, device="cuda")
            A, b = R_h @ Ry, R_h @ (c - Ry @ c) + Th
            img = render(view, gs, pipe, bg, transforms=A.expand(1, n, 3, 3).contiguous(),
                         translation=b.expand(1, n, 3).contiguous())["render"]
            frames.append((img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    imageio.mimsave(os.path.join(res, "canonical_turntable.gif"), frames, duration=0.12)
    picks = frames[:: max(1, len(frames) // 6)][:6]
    fig, ax = plt.subplots(1, len(picks), figsize=(3 * len(picks), 4))
    for i, (a, f) in enumerate(zip(np.atleast_1d(ax), picks)):
        a.imshow(f); a.axis("off"); a.set_title(f"{i * 360 // len(picks)} deg")
    fig.suptitle(f"{cfg.subject}: canonical Gaussians (big pose)", y=1.02)
    fig.savefig(os.path.join(res, "fig_canonical_turntable.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    show("saved", "canonical_turntable.gif, fig_canonical_turntable.png")
    return len(frames)


def step_canonical(cfg):
    banner("STEP canonical", f"The learned canonical Gaussians of {cfg.subject}")
    plt = plt_module()
    res, ply = cfg.paths["results"], cfg.paths["ply"]

    sub("canonical.1 Load point_cloud.ply")
    g = read_3dgs_ply(ply)
    n = len(g["xyz"])
    sh = int(round(np.sqrt((g["n_rest"] + 3) / 3) - 1))
    show("file", f"{ply} ({os.path.getsize(ply) / 1e6:.2f} MB)")
    show("attributes per Gaussian", f"{len(g['names'])}: {', '.join(g['names'][:7])}, ...")
    show("number of Gaussians", f"{n:,}")
    show("SH degree", f"{sh} -> colour c_i has {3 * (sh + 1) ** 2} numbers")
    ok = check(f"at most {MAX_GAUSSIANS:,} Gaussians", n <= MAX_GAUSSIANS)

    sub("canonical.2 Parameters as the renderer uses them")
    alpha = 1 / (1 + np.exp(-g["opacity_logit"]))
    scales = np.exp(g["log_scale"])
    smax, aniso = scales.max(1), scales.max(1) / np.maximum(scales.min(1), 1e-9)
    rgb = np.clip(0.5 + SH_C0 * g["f_dc"], 0, 1)
    show("mu extent", f"{np.round(np.ptp(g['xyz'], 0).astype(float), 2).tolist()} m")
    show("alpha", f"median {np.median(alpha):.3f}; {np.mean(alpha < 0.05) * 100:.1f}% nearly transparent")
    show("largest axis of Sigma", f"median {np.median(smax) * 1000:.1f} mm, 95th pct {np.percentile(smax, 95) * 1000:.1f} mm")
    show("anisotropy (max/min axis)", f"median {np.median(aniso):.1f}, 95th pct {np.percentile(aniso, 95):.1f}")
    show("mean colour (SH DC -> RGB)", np.round(rgb.mean(0).astype(float), 3).tolist())

    sub("canonical.3 Distance from the canonical SMPL body")
    from scipy.spatial import cKDTree
    v_can, _ = smpl_numpy_model(cfg)(big_pose(), np.zeros(10, np.float32))
    dist = cKDTree(v_can).query(g["xyz"])[0]
    show("distance to nearest SMPL vertex", f"median {np.median(dist) * 100:.1f} cm, 95th pct {np.percentile(dist, 95) * 100:.1f} cm")
    show("Gaussians > 5 cm from the body", f"{np.mean(dist > 0.05) * 100:.1f}% (clothing, hair or floaters)")
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.4))
    for a, data, title in zip(ax, [alpha, np.log10(smax * 1000), np.log10(aniso), dist * 100],
                              ["opacity alpha", "log10 largest axis (mm)", "log10 anisotropy", "distance to SMPL (cm)"]):
        a.hist(data, bins=50, color="#5B8DB8"); a.set_title(title)
    fig.suptitle(f"{cfg.subject}: {n:,} canonical Gaussians", y=1.03)
    fig.savefig(os.path.join(res, "fig_canonical_stats.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    show("saved", os.path.join(res, "fig_canonical_stats.png"))

    sub("canonical.4 Exports")
    from plyfile import PlyData, PlyElement
    el = np.empty(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    el["x"], el["y"], el["z"] = g["xyz"].T
    el["red"], el["green"], el["blue"] = (rgb * 255).astype(np.uint8).T
    keep = alpha > 0.05
    PlyData([PlyElement.describe(el[keep], "vertex")]).write(os.path.join(res, "canonical_points_rgb.ply"))
    shutil.copyfile(ply, os.path.join(res, "canonical_gaussians_3dgs.ply"))
    show("canonical_points_rgb.ply", f"{keep.sum():,} coloured points (MeshLab / CloudCompare)")
    show("canonical_gaussians_3dgs.ply", "full model in standard 3DGS format (any 3DGS viewer)")

    stats = dict(subject=cfg.subject, num_gaussians=n, under_200k=n <= MAX_GAUSSIANS, sh_degree=sh,
                 opacity_median=float(np.median(alpha)), frac_transparent=float(np.mean(alpha < 0.05)),
                 scale_max_median_mm=float(np.median(smax) * 1000), anisotropy_median=float(np.median(aniso)),
                 anisotropy_p95=float(np.percentile(aniso, 95)), dist_to_smpl_median_cm=float(np.median(dist) * 100),
                 dist_to_smpl_p95_cm=float(np.percentile(dist, 95) * 100), frac_beyond_5cm=float(np.mean(dist > 0.05)))
    if not cfg.no_render:
        sub("canonical.5 360-degree turntable of the canonical model (GPU)")
        stats["turntable_views"] = render_turntable(cfg)
    save_json(stats, os.path.join(res, "canonical_stats.json"))
    return finish("STEP canonical", ok, "go to --step summary.")


# ======================================================================================= step: summary
def step_summary(cfg):
    banner("STEP summary", "Results over all finished subjects")
    root = os.path.abspath(cfg.results)
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "my_*"))):
        s = os.path.basename(d)
        if not (os.path.isfile(os.path.join(d, "train_stats.json")) and os.path.isfile(os.path.join(d, "eval_stats.json"))):
            print(f"   skipping {s}: train / eval not done")
            continue
        tr, ev = load_json(os.path.join(d, "train_stats.json")), load_json(os.path.join(d, "eval_stats.json"))
        cs = load_json(os.path.join(d, "canonical_stats.json")) if os.path.isfile(os.path.join(d, "canonical_stats.json")) else {}
        off, rc = ev.get("official_render_py") or {}, ev["recheck_mean"]
        rows.append(dict(subject=s, psnr=off.get("psnr", rc["psnr"]), ssim=off.get("ssim", rc["ssim"]),
                         lpips_x1000=1000 * off.get("lpips", rc["lpips"]), psnr_bbox=rc["psnr_bbox"],
                         num_gaussians=tr["num_gaussians"],
                         train_min=(tr.get("train_compute_time_s") or tr["wall_time_s"]) / 60, gpu_hours=tr["gpu_hours"],
                         peak_vram_GB=max(tr["peak_vram_reserved_GB"], tr.get("peak_vram_process_GB") or 0),
                         fps_full=ev["fps_full"], fps_raster=ev["fps_raster"],
                         dist_smpl_med_cm=cs.get("dist_to_smpl_median_cm", float("nan")), gpu=tr["gpu"]))
    if not rows:
        return check("at least one finished subject", False)
    keys = [k for k in rows[0] if k not in ("subject", "gpu")]
    mean = {"subject": f"mean ({len(rows)})", "gpu": rows[0]["gpu"], **{k: float(np.mean([r[k] for r in rows])) for k in keys}}
    mean["gpu_hours"] = float(np.sum([r["gpu_hours"] for r in rows]))   # total

    sub("summary.1 Per subject")
    print(f"   {'subject':<10} {'PSNR':>6} {'SSIM':>7} {'LPIPS*':>7} {'#Gauss':>8} {'min':>6} {'VRAM':>6} {'FPS':>6}")
    for r in rows + [mean]:
        print(f"   {r['subject']:<10} {r['psnr']:>6.2f} {r['ssim']:>7.4f} {r['lpips_x1000']:>7.2f} "
              f"{r['num_gaussians']:>8.0f} {r['train_min']:>6.2f} {r['peak_vram_GB']:>6.2f} {r['fps_full']:>6.1f}")

    sub("summary.2 Against the GauHuman paper (6-subject average)")
    done = sorted(r["subject"] for r in rows)
    comparable = done == ALL_SUBJECTS
    show("comparable with paper", "yes" if comparable else f"no - missing {sorted(set(ALL_SUBJECTS) - set(done))}")
    for k in ["psnr", "ssim", "lpips_x1000", "num_gaussians"]:
        show(k, f"ours {mean[k]:.4g}   paper {PAPER_GAUHUMAN[k]}   diff {mean[k] - PAPER_GAUHUMAN[k]:+.4g}")

    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows + [mean])
    md = ["## Task 1 - Canonical 3DGS (GauHuman baseline) on ZJU-MoCap", "",
          "Trained on camera 4 (100 frames); tested on 22 unseen cameras x 17 frames. LPIPS* = LPIPS(VGG) x 1000.", "",
          "| Subject | PSNR | SSIM | LPIPS* | PSNR (bbox) | #Gaussians | Train (min) | Peak VRAM (GB) | FPS (full) |",
          "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['subject']} | {r['psnr']:.2f} | {r['ssim']:.4f} | {r['lpips_x1000']:.2f} | {r['psnr_bbox']:.2f} | "
           f"{r['num_gaussians']:,.0f} | {r['train_min']:.2f} | {r['peak_vram_GB']:.2f} | {r['fps_full']:.1f} |"
           for r in rows + [mean]]
    p = PAPER_GAUHUMAN
    md += [f"| GauHuman paper (6 subj.) | {p['psnr']} | {p['ssim']} | {p['lpips_x1000']} | - | ~{p['num_gaussians']:,} | "
           f"~{p['train_minutes']} | - | {p['fps']} |", "",
           f"GPU: {rows[0]['gpu']}. Train (min) = optimisation time from GauHuman's timer. "
           f"Total GPU-hours (wall clock incl. data loading and periodic evaluation): {mean['gpu_hours']:.3f}.",
           "" if comparable else f"Only {len(rows)} of 6 subjects: not directly comparable with the paper average."]
    with open(os.path.join(root, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    show("saved", f"{root}/summary.csv, summary.md")
    return finish("STEP summary", True, "paste summary.md into the report's Baseline section.")


# ======================================================================================= command line
STEPS = {"patch": step_patch, "env": step_env, "inspect": step_inspect, "extract": step_extract,
         "data": step_data, "smpl": step_smpl, "train": step_train, "eval": step_eval,
         "canonical": step_canonical, "summary": step_summary}


def main():
    ap = argparse.ArgumentParser(description="Task 1: canonical 3DGS with GauHuman",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--step", required=True, choices=list(STEPS) + ["all"])
    ap.add_argument("--subject", default="my_377")
    ap.add_argument("--gauhuman", default=os.path.join(HERE, "GauHuman"))
    ap.add_argument("--results", default=os.path.join(HERE, "results", "task1"))
    ap.add_argument("--iterations", type=int, default=1200)
    ap.add_argument("--eval_every", type=int, default=200, help="train: PSNR curve resolution (0 = end only)")
    ap.add_argument("--archive", default="")
    ap.add_argument("--fps_repeats", type=int, default=3)
    ap.add_argument("--turntable_views", type=int, default=24)
    ap.add_argument("--no_render", action="store_true")
    a = ap.parse_args()
    cfg = Config(subject=a.subject, gauhuman=a.gauhuman, results=a.results, iterations=a.iterations,
                 eval_every=a.eval_every,
                 archive=os.path.abspath(a.archive) if a.archive else "", fps_repeats=a.fps_repeats,
                 turntable_views=a.turntable_views, no_render=a.no_render)
    order = list(STEPS) if a.step == "all" else [a.step]
    if a.step == "all" and not cfg.archive:
        order = [s for s in order if s not in ("inspect", "extract")]      # data already extracted
    for name in order:
        if not STEPS[name](cfg):
            sys.exit(f"\nStopped at step '{name}'.")


if __name__ == "__main__":
    main()