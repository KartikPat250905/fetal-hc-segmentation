# Environment setup — and fixing the RTX 4070 GPU issue

## Why TensorFlow isn't seeing your GPU

Two very common causes, and you're most likely hitting the first one:

1. **You installed TensorFlow inside Windows Python, not WSL2.** Since
   TensorFlow 2.11, there is **no native Windows GPU build** — `pip install
   tensorflow` on Windows only ever gives you CPU. Google's official guidance
   is to run TensorFlow *inside WSL2* for GPU support on Windows. This is the
   #1 reason "TensorFlow works but ignores my GPU" on a Windows laptop.
2. **The CUDA/cuDNN versions inside WSL2 don't match what your TensorFlow
   build expects**, or the NVIDIA driver on the Windows side is too old to
   support WSL2 GPU passthrough (needs a fairly recent "CUDA on WSL" capable
   driver — the ordinary GeForce driver installer set this up automatically
   for RTX 40-series since late 2022, so this is rarely the blocker, but it's
   the first thing to rule out).

The good news: you don't need to hand-install CUDA/cuDNN yourself anymore.
Modern TensorFlow (2.15+) ships CUDA/cuDNN as pip packages, so `pip install
"tensorflow[and-cuda]"` inside WSL2 is normally all that's needed.

## Step-by-step fix

### 1. Confirm WSL2 (not WSL1)

In **Windows PowerShell**:

```powershell
wsl -l -v
```

You want `VERSION` = `2` next to your distro (e.g. Ubuntu). If it says 1:

```powershell
wsl --set-version Ubuntu 2
```

### 2. Confirm the GPU is visible *inside* WSL2, before touching Python

Open your WSL2 terminal and run:

```bash
nvidia-smi
```

You should see your RTX 4070 listed with a driver version and CUDA version.
**If this fails**, the problem is upstream of TensorFlow entirely — it means
either:
- You have an old NVIDIA driver on the **Windows** side. Fix: update the
  driver from NVIDIA's site on Windows (not inside WSL2 — you never install
  a separate Linux NVIDIA driver inside WSL2, that's a common mistake that
  breaks things).
- WSL2 GPU passthrough isn't enabled — usually fixed by `wsl --update` in
  PowerShell, then restarting WSL (`wsl --shutdown`, reopen).

If `nvidia-smi` works inside WSL2, the driver/passthrough layer is fine and
the issue is purely in the Python/TensorFlow install — go to step 3.

### 3. Create a clean venv inside WSL2 and install TensorFlow with CUDA bundled

```bash
cd ~   # or wherever you're keeping the project, but INSIDE the WSL filesystem,
       # not /mnt/c/... — /mnt/c is slow and occasionally causes weird issues
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install "tensorflow[and-cuda]==2.16.*"
```

### 4. Verify

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

You want output like `[PhysicalDevice(name='/physical_device:GPU:0', ...)]`.
An empty list `[]` means still not detected — go to Troubleshooting below.

Also run the included diagnostic script, which checks a few more things at
once:

```bash
python scripts/check_gpu.py
```

## Troubleshooting if step 4 still shows no GPU

- **Project lives under `/mnt/c/...`**: move it into the WSL2 native
  filesystem (`~/projects/fetal-hc18`) — cross-filesystem access can cause
  library loading issues, and it's also just much slower for training.
- **cuDNN version mismatch errors in the traceback**: pin to a TF version
  known to match — `tensorflow[and-cuda]==2.15.*` is a safe fallback if 2.16
  gives you trouble.
- **`Could not load dynamic library 'libcudart.so'`**: the `[and-cuda]` extra
  didn't install correctly — reinstall with `pip install --force-reinstall
  "tensorflow[and-cuda]"`.
- **Still nothing**: run `pip show nvidia-cudnn-cu12` and `pip show
  nvidia-cuda-runtime-cu12` inside the venv — if these packages aren't
  present, the `[and-cuda]` extra silently failed to resolve; try installing
  a specific version pin as above.

## Why not just use native Windows Python?

You technically can train on CPU there, but a U-Net on ~1000 images will be
painfully slow on CPU — WSL2 + GPU is worth the one-time setup cost.
