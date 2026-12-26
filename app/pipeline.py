"""Single-scan driver for the tumor pipeline.

Runs, for one T1w scan:
  1. preprocess_export.py logic (imported from the project's code/src, NOT run as a script,
     so the project's nyul_standard.json is only ever read, never written)
  2. align_canonical.process_folder on that one volume
  3. the compiled detect_tumor_cuda_v5 engine, inside a private workspace that mimics the
     new_code_v5/ folder layout the engine hard-codes (the project's own folders are untouched)
  4. a per-scan report (analysis.py, ported from visualize_results.py)

Every output goes into  <work_dir>/runs/<PID>_<timestamp>/.
"""
import csv
import datetime as _dt
import glob
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

import analysis
import gpu
import volume_io as vio

HERE = os.path.dirname(os.path.abspath(__file__))
# The installer puts the engine, the scripts, nyul_standard.json and the baseline in runtime/ next to the app.
# A plain source checkout has no runtime/ folder and keeps asking for these paths in Settings.
RUNTIME = os.path.join(HERE, "runtime")
BUNDLED = os.path.isfile(os.path.join(RUNTIME, "preprocess_export.py"))
BUNDLED_KEYS = ("src_dir", "engine_path", "baseline_dir")

if BUNDLED:
    CONFIG_PATH = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "HemiSight", "settings.json")
else:
    CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".tumor_gui_config.json")


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
def default_config():
    if BUNDLED:
        return {
            "src_dir": RUNTIME,
            "engine_path": os.path.join(RUNTIME, "detect_tumor_cuda_v5.exe"),
            "baseline_dir": os.path.join(RUNTIME, "baseline"),
            "demographics_csv": "",
            "work_dir": os.path.join(os.path.expanduser("~"), "HemiSight"),
            "use_n4": True,
        }
    here = HERE
    # Guess: the engine folder of this repository, else the original project next to or around the app.
    src_guess = ""
    for cand in (os.path.join(here, "..", "engine"),
                 os.path.join(here, "..", "CUDA-Accelerated-T1w-Brain-Tumor-Segmentation", "code", "src"),
                 os.path.join(here, "..", "code", "src")):
        if os.path.isfile(os.path.join(cand, "preprocess_export.py")):
            src_guess = os.path.abspath(cand)
            break
    exe = "detect_tumor_cuda_v5.exe" if os.name == "nt" else "detect_tumor_cuda_v5"
    return {
        "src_dir": src_guess,
        "engine_path": os.path.join(src_guess, exe) if src_guess else "",
        "baseline_dir": os.path.join(src_guess, "new_code_v5", "aligned_baseline_u16") if src_guess else "",
        "demographics_csv": os.path.join(src_guess, "dataset", "patient_demographics.csv") if src_guess else "",
        "work_dir": os.path.join(os.path.expanduser("~"), "TumorGUI_runs"),
        "use_n4": True,
    }


def load_config():
    cfg = default_config()
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except (OSError, ValueError):
            pass
    return cfg


def save_config(cfg):
    if BUNDLED:                                         # the installed parts are never a user setting
        cfg = {k: v for k, v in cfg.items() if k not in BUNDLED_KEYS}
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def check_config(cfg, need_engine=True):
    """Return a list of human-readable problems (empty = OK)."""
    probs = []
    if BUNDLED:
        missing = [p for p in (cfg["engine_path"], os.path.join(cfg["src_dir"], "align_canonical.py")) if not os.path.isfile(p)]
        if missing or not glob.glob(os.path.join(cfg["baseline_dir"], "*.bin")):
            probs.append("Some HemiSight files are missing. Install it again to repair it.")
        elif need_engine and cfg["engine_path"].lower().endswith(".exe"):
            probs += gpu.problems()
        return probs
    src = cfg.get("src_dir", "")
    for name in ("preprocess_export.py", "align_canonical.py"):
        if not os.path.isfile(os.path.join(src, name)):
            probs.append("code/src folder is not set or has no %s" % name)
            break
    if need_engine:
        if not os.path.isfile(cfg.get("engine_path", "")):
            probs.append("CUDA engine not found: %r (compile detect_tumor_cuda_v5.cu with nvcc first)" % cfg.get("engine_path", ""))
        b = cfg.get("baseline_dir", "")
        if not b or not glob.glob(os.path.join(b, "*.bin")):
            probs.append("Baseline folder has no .bin volumes: %r" % b)
    return probs


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def guess_pid(path):
    """The engine only picks up files named sub-RS*_T1w.bin, so the ID must start with RS."""
    m = re.search(r"RS\s*(\d+)", os.path.basename(path), re.IGNORECASE)
    return "RS%03d" % int(m.group(1)) if m else "RS999"


def valid_pid(pid):
    return bool(re.fullmatch(r"RS[A-Za-z0-9]+", pid or ""))


def input_kind(path):
    """'nifti' | 'preprocessed' (exported .bin) | 'aligned' (.bin with sibling _mask.bin)."""
    low = path.lower()
    if low.endswith(".nii") or low.endswith(".nii.gz"):
        return "nifti"
    if low.endswith(".bin"):
        if os.path.isfile(path[:-4] + "_mask.bin"):
            return "aligned"
        return "preprocessed"
    raise ValueError("Unsupported input: %s (expected .nii, .nii.gz or .bin)" % path)


def _import_from(src_dir, name):
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module(name)


def _link_or_copy(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _clear_baseline(folder):
    """The engine reads every volume in this folder, so nothing from an earlier baseline may stay behind."""
    for name in os.listdir(folder):
        if name.endswith(".bin") or name in (".source", "alignment_manifest.csv"):
            os.remove(os.path.join(folder, name))


def _fingerprint(bdir, vols):
    """Changes when the baseline folder or any volume in it changes."""
    rows = [bdir]
    for p in vols:
        st = os.stat(p)
        rows.append("%s %d %d" % (os.path.basename(p), st.st_size, st.st_mtime_ns))
    return "\n".join(rows)


class PipelineError(RuntimeError):
    pass


class PipelineCancelled(PipelineError):
    pass


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
class Pipeline:
    def __init__(self, cfg, log=print, stage=lambda key, state: None):
        self.cfg = cfg
        self.log = log
        self.stage = stage
        self.cancelled = False
        self.proc = None

    def cancel(self):
        """Stops the engine if it is running; Python stages stop at the next stage boundary."""
        self.cancelled = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def _check(self):
        if self.cancelled:
            raise PipelineCancelled("Cancelled by user")

    # ---- stage 1 ----------------------------------------------------------
    def preprocess(self, nifti_path, pid, run_dir):
        pe = _import_from(self.cfg["src_dir"], "preprocess_export")
        pe.log = self.log                                   # route its prints to the GUI
        grid, gmask, meta = pe.process_one(nifti_path, bool(self.cfg.get("use_n4", True)))
        L = pe.landmarks(grid[gmask])
        meta["landmarks"] = L.tolist()
        standard = None
        if os.path.isfile(pe.NYUL_JSON):
            with open(pe.NYUL_JSON, "r", encoding="utf-8") as f:
                sj = json.load(f)
            if sj.get("percentiles") == pe.NYUL_PERCENTILES:
                standard = np.array(sj["mu"], dtype=np.float64)
                self.log("  using project Nyul standard scale: %s" % pe.NYUL_JSON)
        if standard is None:
            # GUESS: with no cohort scale available, learn one from this scan alone (kept in memory).
            standard = pe.learn_standard([L])
            meta["nyul_note"] = "nyul_standard.json not found; scale learned from this scan only"
            self.log("  [warn] nyul_standard.json not found next to preprocess_export.py; "
                     "using a scale learned from this scan only (intensities may not match the baseline atlas)")
        out = pe.standardise(grid, gmask, L, standard)
        bp = os.path.join(run_dir, "preprocessed", "sub-%s_T1w.bin" % pid)
        os.makedirs(os.path.dirname(bp), exist_ok=True)
        pe.write_bin(bp, out, "uint16")                     # align_canonical expects uint16
        with open(bp[:-4] + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        self.log("  wrote %s" % bp)
        return bp

    # ---- stage 2 ----------------------------------------------------------
    def align(self, pre_bin, pid, run_dir):
        ac = _import_from(self.cfg["src_dir"], "align_canonical")
        out_dir = os.path.join(run_dir, "aligned")
        os.makedirs(out_dir, exist_ok=True)
        src = pre_bin
        want = os.path.join(os.path.dirname(pre_bin), "sub-%s_T1w.bin" % pid)
        if vio.bin_dtype(pre_bin) != "uint16" or os.path.abspath(pre_bin) != os.path.abspath(want):
            arr, sp = vio.read_bin_u16(pre_bin)
            src = os.path.join(run_dir, "preprocessed", "sub-%s_T1w.bin" % pid)
            os.makedirs(os.path.dirname(src), exist_ok=True)
            vio.write_bin_u16(src, arr, sp)
        rows = ac.process_folder([src], out_dir, os.path.join(out_dir, "alignment_manifest.csv"))
        r = rows[0]
        self.log("  scale zyx = (%s, %s, %s), brain %s mL -> %s mL" % (
            r["scale_z"], r["scale_y"], r["scale_x"], r["orig_brain_ml"], r["reconstructed_brain_ml"]))
        return os.path.join(out_dir, "sub-%s_T1w.bin" % pid)

    def use_aligned(self, aligned_bin, pid, run_dir):
        """Input is already aligned: copy it (and its mask) into the run under the engine's naming."""
        out_dir = os.path.join(run_dir, "aligned")
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, "sub-%s_T1w.bin" % pid)
        shutil.copy2(aligned_bin, dst)
        shutil.copy2(aligned_bin[:-4] + "_mask.bin", dst[:-4] + "_mask.bin")
        man = os.path.join(os.path.dirname(aligned_bin), "alignment_manifest.csv")
        stem_in = os.path.splitext(os.path.basename(aligned_bin))[0]
        if os.path.isfile(man):
            with open(man, encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r.get("stem") == stem_in]
            if rows:
                rows[0]["stem"] = "sub-%s_T1w" % pid
                with open(os.path.join(out_dir, "alignment_manifest.csv"), "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
        return dst

    # ---- stage 3 ----------------------------------------------------------
    def _prepare_workspace(self):
        ws = os.path.join(self.cfg["work_dir"], "engine_workspace")
        v5 = os.path.join(ws, "new_code_v5")
        base_out = os.path.join(v5, "aligned_baseline_u16")
        os.makedirs(base_out, exist_ok=True)
        bdir = self.cfg["baseline_dir"]
        vols = sorted(p for p in glob.glob(os.path.join(bdir, "*.bin")) if not p.endswith("_mask.bin"))
        if not vols:
            raise PipelineError("No baseline .bin volumes in %s" % bdir)
        have_masks = all(os.path.isfile(p[:-4] + "_mask.bin") for p in vols)
        if have_masks:
            # Placed fresh on every run: volumes of different baselines have the same names and sizes.
            in_place = os.path.samefile(bdir, base_out)
            if not in_place:
                _clear_baseline(base_out)
            for p in [] if in_place else vols:
                _link_or_copy(p, os.path.join(base_out, os.path.basename(p)))
                _link_or_copy(p[:-4] + "_mask.bin", os.path.join(base_out, os.path.basename(p)[:-4] + "_mask.bin"))
            self.log("  baseline atlas: %d aligned volumes from %s" % (len(vols), bdir))
        else:
            # Baselines are exported but not aligned yet (exp_baseline_u16): align once and cache.
            stamp = os.path.join(base_out, ".source")
            source = _fingerprint(bdir, vols)
            cached = os.path.isfile(stamp) and open(stamp, encoding="utf-8").read() == source
            if not cached:
                self.log("  aligning %d baseline volumes once (cached for later runs)..." % len(vols))
                _clear_baseline(base_out)
                ac = _import_from(self.cfg["src_dir"], "align_canonical")
                ac.process_folder(vols, base_out, os.path.join(base_out, "alignment_manifest.csv"))
                with open(stamp, "w", encoding="utf-8") as f:
                    f.write(source)
            self.log("  baseline atlas: %d volumes (aligned cache)" % len(vols))
        tum = os.path.join(v5, "aligned_tumor_u16")
        seg = os.path.join(v5, "cuda_segmented_out")
        for d in (tum, seg):
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
        demo = self.cfg.get("demographics_csv", "")
        ds = os.path.join(ws, "dataset")
        os.makedirs(ds, exist_ok=True)
        dst = os.path.join(ds, "patient_demographics.csv")
        if demo and os.path.isfile(demo):
            shutil.copy2(demo, dst)
        elif os.path.exists(dst):
            os.remove(dst)
        return ws

    def run_engine(self, aligned_bin, pid, run_dir):
        ws = self._prepare_workspace()
        v5 = os.path.join(ws, "new_code_v5")
        tum = os.path.join(v5, "aligned_tumor_u16")
        stem = "sub-%s_T1w" % pid
        shutil.copy2(aligned_bin, os.path.join(tum, stem + ".bin"))
        shutil.copy2(aligned_bin[:-4] + "_mask.bin", os.path.join(tum, stem + "_mask.bin"))
        man = os.path.join(os.path.dirname(aligned_bin), "alignment_manifest.csv")
        if os.path.isfile(man):
            shutil.copy2(man, os.path.join(tum, "alignment_manifest.csv"))

        exe = self.cfg["engine_path"]
        cmd = [sys.executable, exe] if exe.lower().endswith(".py") else [exe]
        self.log("  running %s (cwd=%s)" % (os.path.basename(exe), ws))
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000                # CREATE_NO_WINDOW
        proc = self.proc = subprocess.Popen(cmd, cwd=ws, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", **kw)
        for line in proc.stdout:
            self.log("  [engine] " + line.rstrip())
        rc = proc.wait()
        self._check()
        if rc != 0:
            raise PipelineError("CUDA engine exited with code %d" % rc)

        seg_dir = os.path.join(v5, "cuda_segmented_out")
        seg_bin = os.path.join(seg_dir, "subtracted_tumor_test_1.bin")
        if not os.path.isfile(seg_bin):
            raise PipelineError("Engine finished but wrote no %s" % seg_bin)
        out_dir = os.path.join(run_dir, "segmentation")
        os.makedirs(out_dir, exist_ok=True)
        shutil.copy2(seg_bin, os.path.join(out_dir, "tumor_segmentation.bin"))
        for name in ("segmentation_summary_v5.csv",):
            p = os.path.join(seg_dir, name)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(out_dir, name))
        inner = os.path.join(v5, "canonical_inner_mask.bin")
        if os.path.isfile(inner):
            shutil.copy2(inner, os.path.join(out_dir, "canonical_inner_mask.bin"))
        return os.path.join(out_dir, "tumor_segmentation.bin")

    # ---- driver -----------------------------------------------------------
    def run(self, input_path, pid):
        if not valid_pid(pid):
            raise PipelineError("Patient ID must look like RS012 (the engine only reads sub-RS*_T1w.bin)")
        probs = check_config(self.cfg)
        if probs:
            raise PipelineError("Cannot start:\n- " + "\n- ".join(probs))
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.cfg["work_dir"], "runs", "%s_%s" % (pid, stamp))
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "run_info.json"), "w", encoding="utf-8") as f:
            json.dump({"input": os.path.abspath(input_path), "pid": pid, "started": stamp,
                       "config": self.cfg}, f, indent=2)
        kind = input_kind(input_path)
        self.log("Input: %s (%s), patient ID %s" % (input_path, kind, pid))

        def step(key, fn, *args):
            self._check()
            self.stage(key, "running")
            t0 = time.time()
            out = fn(*args)
            self.log("  [%s finished in %.1f s]" % (key, time.time() - t0))
            self.stage(key, "done")
            return out

        if kind == "nifti":
            pre = step("preprocess", self.preprocess, input_path, pid, run_dir)
            aligned = step("align", self.align, pre, pid, run_dir)
        elif kind == "preprocessed":
            self.stage("preprocess", "skipped")
            aligned = step("align", self.align, input_path, pid, run_dir)
        else:
            self.stage("preprocess", "skipped")
            self.stage("align", "skipped")
            aligned = self.use_aligned(input_path, pid, run_dir)
        step("detect", self.run_engine, aligned, pid, run_dir)
        demo_csv = self.cfg.get("demographics_csv", "")
        step("report", analysis.write_run_report, run_dir, demo_csv if os.path.isfile(demo_csv or "") else None)
        self.log("Done. Results in %s" % run_dir)
        return run_dir
