#!/usr/bin/env bash
# Install what Robot Studio can use, each part in its own environment, and point studio.toml at it:
#
#   driver   check the NVIDIA driver and say what is wrong (with --fix: fix it); also run before the other parts
#   cuda     the NVIDIA driver (only with --driver) and the CUDA toolkit (nvcc) from NVIDIA's apt repository
#   studio   the studio's venv (~/.venv-studio): the app, Pinocchio, python-fcl, EAIK; no simulator
#   mujoco   a MuJoCo venv (~/.venv-mujoco): mujoco (4 by default), mujoco-warp, mesh loaders, fastmq, PyTorch
#            for the driver's CUDA
#   isaac    an Isaac Sim venv (~/.venv-isaac-sim): Isaac Sim (with urdf-usd-converter), its PyTorch; needs an RTX
#            GPU (8 GB or more) and glibc 2.35+ (Ubuntu 22.04 or newer)
#
# Usage: tools/setup.sh [PART ...] [options]        no PART = all of them, in the order above
#   --mujoco-venv PATH     MuJoCo venv (default ~/.venv-mujoco); an existing one is reused, nothing is upgraded
#   --mujoco VER           MuJoCo: 4 (default: >=4.1, about 30 % faster on conveyor lines than 3.11), 3 (3.x), or an
#                          exact version (4.1.0). A venv with another major version is not changed: give a new
#                          --mujoco-venv (other projects may share the old one), or --upgrade-mujoco to change it
#   --upgrade-mujoco       allow changing the MuJoCo major version in an existing venv
#   --fastmq SRC           where fastmq comes from (default git+https://github.com/waxz/fastmq; or a local clone's
#                          path); installed into the studio and MuJoCo venvs when missing
#   --isaac-venv PATH      Isaac venv (default ~/.venv-isaac-sim); the same
#   --studio-venv PATH     studio venv (default ~/.venv-studio)
#   --python VER           Python of new venvs (default 3.12; Isaac Sim 5 needs 3.11, 6 needs 3.12)
#   --isaacsim VER         Isaac Sim version (default 6.2.0.0)
#   --isaac-torch VER      PyTorch for Isaac Sim (default 2.11.0: the one Isaac Sim 6.2 was tested with)
#   --torch VER            PyTorch for MuJoCo (default: the newest for the driver's CUDA)
#   --no-torch             MuJoCo without PyTorch
#   --driver [PKG]         install the recommended NVIDIA driver (or PKG) if none works; then reboot and re-run
#   --fix                  with the driver part: fix what it found (asks first; never reboots by itself)
#   --accept-eula          accept the NVIDIA Omniverse EULA in studio.toml (otherwise you are asked)
#   --no-config            do not change studio.toml
#   --dry-run              print the commands, change nothing
#   -y, --yes              do not ask before installing system packages
#
# Safe to re-run: what is installed is checked and kept. PyTorch and Isaac Sim bring their own CUDA runtime; the
# toolkit is only for building CUDA code (nvcc). Disk: studio ~1.5 GB, MuJoCo + PyTorch ~6 GB, Isaac Sim ~25 GB.
# Keep the venvs on a Linux filesystem (ext4), not NTFS. Afterwards: studio doctor --smoke
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STUDIO_VENV="$HOME/.venv-studio" MUJOCO_VENV="$HOME/.venv-mujoco" ISAAC_VENV="$HOME/.venv-isaac-sim"
PY_VER=3.12 ISAACSIM_VER=6.2.0.0 ISAAC_TORCH=2.11.0 TORCH_VER=""
WITH_TORCH=1 DRIVER=0 DRIVER_PKG="" EULA=ask CONFIG=1 DRY=0 YES=0 FIX=0
MUJOCO_VER=4 UPGRADE_MUJOCO=0 FASTMQ_SRC="git+https://github.com/waxz/fastmq"
PARTS=()

while [ $# -gt 0 ]; do
  case "$1" in
    driver|cuda|studio|mujoco|isaac) PARTS+=("$1") ;;
    all) PARTS+=(cuda studio mujoco isaac) ;;
    --mujoco) MUJOCO_VER="$2"; shift ;;
    --upgrade-mujoco) UPGRADE_MUJOCO=1 ;;
    --fastmq) FASTMQ_SRC="$2"; shift ;;
    --fix) FIX=1 ;;
    --mujoco-venv) MUJOCO_VENV="$2"; shift ;;
    --isaac-venv) ISAAC_VENV="$2"; shift ;;
    --studio-venv) STUDIO_VENV="$2"; shift ;;
    --python) PY_VER="$2"; shift ;;
    --isaacsim) ISAACSIM_VER="$2"; shift ;;
    --isaac-torch) ISAAC_TORCH="$2"; shift ;;
    --torch) TORCH_VER="$2"; shift ;;
    --no-torch) WITH_TORCH=0 ;;
    --driver) DRIVER=1; if [ $# -gt 1 ] && [[ "$2" != -* ]] && [[ ! " driver cuda studio mujoco isaac all " =~ " $2 " ]]; then DRIVER_PKG="$2"; shift; fi ;;
    --accept-eula) EULA=yes ;;
    --no-config) CONFIG=0 ;;
    --dry-run) DRY=1 ;;
    -y|--yes) YES=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
[ ${#PARTS[@]} -gt 0 ] || PARTS=(cuda studio mujoco isaac)
want() { [[ " ${PARTS[*]} " == *" $1 "* ]]; }

info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
run()  { if [ "$DRY" = 1 ]; then printf '   $ %s\n' "$*"; else "$@"; fi; }
ask()  { [ "$YES" = 1 ] && return 0; read -r -p "$1 [Y/n] " a; [[ -z "$a" || "$a" =~ ^[Yy] ]]; }

[ "$(id -u)" -ne 0 ] || die "run as your own user, not root (sudo is used where needed)"
[ "$(uname -s)" = Linux ] || die "Linux only"
. /etc/os-release
[ "${ID:-}" = ubuntu ] || warn "tested on Ubuntu; this is ${PRETTY_NAME:-unknown}"

# ---- uv -------------------------------------------------------------------------------------------------------------
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  info "installing uv"
  if [ "$DRY" = 1 ]; then run "curl -LsSf https://astral.sh/uv/install.sh | sh"; else curl -LsSf https://astral.sh/uv/install.sh | sh; fi
fi
UV=(uv pip install)

# ---- the GPU, the driver's state and the CUDA version it supports ---------------------------------------------------
driver_ok() { command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; }
NVIDIA=0
lspci 2>/dev/null | grep -Ei 'vga|3d|display' | grep -qi nvidia && NVIDIA=1

# What is wrong with the driver, from three versions that must agree: the kernel module loaded now, the module on disk
# for the running kernel (what a reboot loads), and the user-space libraries (NVML: nvidia-smi; libcuda).
# DIAG: ok | no-gpu | no-driver | upgraded (packages updated since boot: reboot) | no-module (no module built for this
# kernel) | not-loaded | mismatch (other) | unknown
nvidia_versions() {
  LOADED="$(grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' /proc/driver/nvidia/version 2>/dev/null | head -1 || true)"
  ONDISK="$(modinfo -F version nvidia 2>/dev/null || true)"
  local lib; lib="$(ldconfig -p 2>/dev/null | awk '/libnvidia-ml\.so\.1 / {print $NF; exit}' || true)"
  USERSPACE=""; [ -n "$lib" ] && USERSPACE="$(readlink -f "$lib" | sed -n 's/.*libnvidia-ml\.so\.//p')"
  DRIVER_PKGS="$(dpkg-query -W -f='${Status} ${Package} ${Version}\n' 'nvidia-driver-*' 2>/dev/null | awk '/^install ok installed/ {print $4"="$5}' | tr '\n' ' ' || true)"
}
nvidia_diagnose() {
  nvidia_versions
  DIAG=unknown DIAG_WHY="" DIAG_FIX=""
  if [ "$NVIDIA" = 0 ]; then DIAG=no-gpu; return; fi
  if driver_ok; then DIAG=ok; return; fi
  if [ -z "$DRIVER_PKGS" ] && [ -z "$LOADED" ]; then
    DIAG=no-driver DIAG_WHY="no NVIDIA driver package is installed" DIAG_FIX="tools/setup.sh cuda --driver"; return
  fi
  if lsmod 2>/dev/null | grep -q '^nouveau '; then
    DIAG=not-loaded DIAG_WHY="the open-source nouveau driver has the GPU" DIAG_FIX="blacklist nouveau, rebuild the initramfs, reboot"; return
  fi
  if [ -n "$LOADED" ] && [ -n "$USERSPACE" ] && [ "$LOADED" != "$USERSPACE" ]; then
    if [ "$ONDISK" = "$USERSPACE" ]; then
      local when; when="$(zgrep -h -B4 'nvidia-driver-[0-9]*.*'"${USERSPACE//./\\.}" /var/log/apt/history.log* 2>/dev/null | sed -n 's/^Start-Date: //p' | tail -1 || true)"
      local by; by="$(zgrep -h -B4 'nvidia-driver-[0-9]*.*'"${USERSPACE//./\\.}" /var/log/apt/history.log* 2>/dev/null | sed -n 's/^Commandline: //p' | tail -1 || true)"
      DIAG=upgraded
      DIAG_WHY="the driver was upgraded to $USERSPACE${when:+ on $when}${by:+ (by ${by##*/})} while $LOADED is still loaded (booted $(uptime -s 2>/dev/null))"
      DIAG_FIX="reboot (or reload the modules when no display uses the GPU); then keep unattended-upgrades off the driver"
    else
      DIAG=no-module DIAG_WHY="loaded $LOADED, libraries $USERSPACE, but the module on disk for $(uname -r) is ${ONDISK:-missing}"
      DIAG_FIX="rebuild the module for this kernel (dkms autoinstall), then reboot"
    fi
    return
  fi
  if [ -z "$LOADED" ]; then
    if [ -z "$ONDISK" ]; then
      DIAG=no-module DIAG_WHY="no nvidia module for the running kernel $(uname -r) (a new kernel the driver was not built for?)"
      DIAG_FIX="rebuild the module for this kernel (dkms autoinstall), then load it"
    else
      DIAG=not-loaded DIAG_WHY="the nvidia module $ONDISK is on disk but not loaded"
      if mokutil --sb-state 2>/dev/null | grep -q enabled; then
        DIAG_WHY="$DIAG_WHY; Secure Boot is on: an unsigned or unenrolled module is refused (enroll the MOK at boot)"
      fi
      DIAG_FIX="load it (modprobe nvidia); if refused, see the kernel log"
    fi
    return
  fi
  DIAG=mismatch DIAG_WHY="nvidia-smi fails: $(nvidia-smi 2>&1 | head -1 || true)"
  DIAG_FIX="reboot; if it stays, reinstall the driver package"
}
nvidia_report() {
  case "$DIAG" in
    ok) info "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1); driver CUDA $DRIVER_CUDA" ;;
    no-gpu) warn "no NVIDIA GPU: PyTorch will be CPU only; Isaac Sim needs an NVIDIA RTX GPU" ;;
    *) warn "NVIDIA driver: $DIAG_WHY"
       printf '   loaded module %s, module on disk %s, libraries %s, packages %s\n' "${LOADED:--}" "${ONDISK:--}" "${USERSPACE:--}" "${DRIVER_PKGS:--}"
       printf '   fix: %s  (tools/setup.sh driver --fix)\n' "$DIAG_FIX" ;;
  esac
}
DRIVER_CUDA=""
driver_cuda() { driver_ok && nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p' | head -1 || true; }
DRIVER_CUDA="$(driver_cuda)"
nvidia_diagnose
nvidia_report
# a driver that is there but broken (not missing): the GPU parts would quietly install CPU-only builds
if [[ " upgraded no-module not-loaded mismatch " == *" $DIAG "* ]] && ! want driver && [ "$DRY" = 0 ]; then
  for part in cuda mujoco isaac; do
    want "$part" && die "fix the driver first (tools/setup.sh driver --fix), or install only parts without the GPU (studio)"
  done
fi

# ---- driver: diagnose; --fix fixes ------------------------------------------------------------------------------------
UA_HOLD=/etc/apt/apt.conf.d/51robot-studio-nvidia
hold_driver() {  # unattended-upgrades leaves the driver alone (an upgrade replaces the libraries under a running module)
  [ -f "$UA_HOLD" ] && { info "unattended-upgrades already leaves the driver alone ($UA_HOLD)"; return; }
  ask "keep unattended-upgrades off the NVIDIA driver (you upgrade it yourself, then reboot)?" || return 0
  local conf=$'// robot_studio tools/setup.sh: a driver upgrade replaces the libraries under the running kernel module, and\n// nvidia-smi and CUDA fail until a reboot. Upgrade the driver by hand (apt upgrade), then reboot.\nUnattended-Upgrade::Package-Blacklist {\n    "nvidia-";\n    "libnvidia-";\n    "xserver-xorg-video-nvidia";\n};'
  if [ "$DRY" = 1 ]; then run "sudo tee $UA_HOLD  # Unattended-Upgrade::Package-Blacklist: nvidia-, libnvidia-"
  else echo "$conf" | sudo tee "$UA_HOLD" >/dev/null; info "wrote $UA_HOLD"; fi
}
reload_modules() {  # only when nothing uses them (a display on the GPU holds nvidia_drm)
  local users; users="$(lsmod | awk '$1 == "nvidia_drm" || $1 == "nvidia_modeset" || $1 == "nvidia_uvm" {s += $3} END {print s + 0}')"
  if [ "$users" -gt 0 ]; then
    warn "the modules are in use ($users users: the display runs on the GPU), so they cannot be reloaded: reboot (sudo reboot)"
    return 1
  fi
  ask "reload the nvidia kernel modules now?" || return 1
  run sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia && run sudo modprobe nvidia && run sudo modprobe nvidia_uvm
}
if want driver; then
  info "[driver] $DIAG"
  if [ "$FIX" = 1 ]; then
    case "$DIAG" in
      ok) info "nothing to fix"; hold_driver ;;
      no-gpu) ;;
      no-driver) warn "no driver to fix: install one with tools/setup.sh cuda --driver" ;;
      upgraded) reload_modules || info "after the reboot the new driver $USERSPACE is loaded"; hold_driver ;;
      no-module)
        ask "rebuild the nvidia module for $(uname -r) (sudo dkms autoinstall)?" && run sudo dkms autoinstall
        info "then: sudo modprobe nvidia, or reboot" ;;
      not-loaded)
        if lsmod | grep -q '^nouveau '; then
          ask "blacklist nouveau and rebuild the initramfs?" && {
            if [ "$DRY" = 1 ]; then run "sudo tee /etc/modprobe.d/blacklist-nouveau.conf"
            else printf 'blacklist nouveau\noptions nouveau modeset=0\n' | sudo tee /etc/modprobe.d/blacklist-nouveau.conf >/dev/null; fi
            run sudo update-initramfs -u; info "now reboot (sudo reboot)"; }
        else
          ask "load the nvidia module (sudo modprobe nvidia)?" && { run sudo modprobe nvidia || warn "refused: sudo dmesg | grep -i nvidia (Secure Boot: enroll the MOK)"; }
        fi ;;
      *) warn "no automatic fix for this: $DIAG_FIX" ;;
    esac
    [ "$DRY" = 1 ] || { nvidia_diagnose; info "now: $DIAG"; }
  fi
fi

# PyTorch wheel index for the driver: the newest CUDA build the driver can run (minor-version compatibility).
torch_index() {
  [ -n "$DRIVER_CUDA" ] || { echo cpu; return; }
  local n=$(( ${DRIVER_CUDA%%.*} * 100 + ${DRIVER_CUDA#*.} ))
  if [ $n -ge 1300 ]; then echo cu130; elif [ $n -ge 1208 ]; then echo cu128; elif [ $n -ge 1206 ]; then echo cu126
  elif [ $n -ge 1108 ]; then echo cu118; else echo cpu; fi
}

# ---- cuda: driver (opt-in) and toolkit ------------------------------------------------------------------------------
if want cuda; then
  info "[cuda]"
  if [ "$NVIDIA" = 1 ] && ! driver_ok; then
    if [ "$DRIVER" = 0 ]; then
      warn "no working NVIDIA driver; re-run with --driver to install Ubuntu's recommended one"
    elif dpkg -l 'nvidia-driver-*' 2>/dev/null | grep -q '^ii'; then
      die "an NVIDIA driver is installed but not loaded: reboot, then run this again"
    else
      command -v ubuntu-drivers >/dev/null || { run sudo apt-get update; run sudo apt-get install -y ubuntu-drivers-common; }
      [ -n "$DRIVER_PKG" ] || DRIVER_PKG="$(ubuntu-drivers devices 2>/dev/null | awk '/recommended/ {print $3; exit}')"
      [ -n "$DRIVER_PKG" ] || die "ubuntu-drivers recommends no driver; pass --driver PKG"
      mokutil --sb-state 2>/dev/null | grep -q enabled && warn "Secure Boot is on: you will set a MOK password and enroll it at the next boot"
      ask "install $DRIVER_PKG?" || die "stopped"
      run sudo apt-get update
      run sudo apt-get install -y "$DRIVER_PKG"
      info "driver installed: reboot (sudo reboot), then run $0 again to finish"
      [ "$DRY" = 1 ] || exit 0
    fi
  fi
  if [ -x /usr/local/cuda/bin/nvcc ]; then
    info "CUDA toolkit already installed: nvcc $(/usr/local/cuda/bin/nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
  elif [ -z "$DRIVER_CUDA" ]; then
    warn "no driver, so no CUDA toolkit"
  else
    [ "$(uname -m)" = x86_64 ] || die "the CUDA step supports x86_64 only"
    REPO="ubuntu${VERSION_ID//./}"
    BASE="https://developer.download.nvidia.com/compute/cuda/repos/$REPO/x86_64"
    curl -sfI "$BASE/cuda-keyring_1.1-1_all.deb" >/dev/null || die "NVIDIA has no CUDA repository for $REPO yet"
    if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
      tmp="$(mktemp -d)"
      run curl -sfL -o "$tmp/cuda-keyring.deb" "$BASE/cuda-keyring_1.1-1_all.deb"
      run sudo dpkg -i "$tmp/cuda-keyring.deb"
      rm -rf "$tmp"
    fi
    # keep NVIDIA's repository from replacing Ubuntu's driver packages
    PIN=$'Package: nvidia-* libnvidia-* *nvidia-driver* xserver-xorg-video-nvidia*\nPin: origin developer.download.nvidia.com\nPin-Priority: -1'
    if [ "$DRY" = 1 ]; then run "sudo tee /etc/apt/preferences.d/cuda-repo-no-driver  # pin: keep Ubuntu's driver"
    else echo "$PIN" | sudo tee /etc/apt/preferences.d/cuda-repo-no-driver >/dev/null; fi
    run sudo apt-get update
    # the toolkit of the driver's CUDA version, else the oldest of the same major version
    TOOLKIT="cuda-toolkit-${DRIVER_CUDA/./-}"
    if ! apt-cache show "$TOOLKIT" >/dev/null 2>&1; then
      major="${DRIVER_CUDA%%.*}"
      TOOLKIT="$(apt-cache pkgnames "cuda-toolkit-$major-" | grep -E "^cuda-toolkit-$major-[0-9]+$" | sort -t- -k4 -n | head -1)"
      [ -n "$TOOLKIT" ] || die "no cuda-toolkit-$major-* in NVIDIA's repository"
    fi
    ask "install $TOOLKIT?" || die "stopped"
    run sudo apt-get install -y "$TOOLKIT"
    PROFILE=$'case ":$PATH:" in *:/usr/local/cuda/bin:*) ;; *) export PATH="/usr/local/cuda/bin:$PATH" ;; esac'
    if [ "$DRY" = 1 ]; then run "sudo tee /etc/profile.d/cuda.sh  # /usr/local/cuda/bin on PATH"
    else echo "$PROFILE" | sudo tee /etc/profile.d/cuda.sh >/dev/null; fi
    info "CUDA toolkit in /usr/local/cuda (on PATH in new login shells)"
  fi
fi

venv() {  # path: create it unless it exists
  if [ -x "$1/bin/python" ]; then info "using $1 ($("$1/bin/python" --version))"
  else
    case "$(df -T "$(dirname "$1")" 2>/dev/null | awk 'NR==2 {print $2}')" in
      ntfs*|fuseblk|vfat|exfat) warn "$(dirname "$1") is not a Linux filesystem: venvs there are slow and break" ;;
    esac
    run uv venv --seed --python "$PY_VER" "$1"
  fi
}
has() { [ -x "$1/bin/python" ] && "$1/bin/python" -c "import importlib.metadata as m, sys; m.version(sys.argv[1])" "$2" 2>/dev/null; }
installed() { "$1/bin/python" -c "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))" "$2" 2>/dev/null || echo "-"; }

# ---- studio ---------------------------------------------------------------------------------------------------------
if want studio; then
  info "[studio] $STUDIO_VENV"
  venv "$STUDIO_VENV"
  run "${UV[@]}" --python "$STUDIO_VENV/bin/python" -e "$ROOT[dev,visual]"
  has "$STUDIO_VENV" fastmq || run "${UV[@]}" --python "$STUDIO_VENV/bin/python" "$FASTMQ_SRC"  # external controllers
  if [ "$DRY" = 1 ] || ! ls "$HOME"/.cache/ms-playwright/chromium-* >/dev/null 2>&1; then
    run "$STUDIO_VENV/bin/python" -m playwright install chromium || warn "playwright's chromium (screenshots only) not installed"
  fi
fi

torch_into() {  # venv, version (empty: newest): PyTorch for the driver, kept when it already has a GPU build
  local index; index="$(torch_index)"
  if has "$1" torch; then
    info "torch $(installed "$1" torch) already in $1: kept"
    return
  fi
  info "torch ${2:-(newest)} from the $index wheels"
  run "${UV[@]}" --python "$1/bin/python" "torch${2:+==$2}" torchvision --index-url "https://download.pytorch.org/whl/$index"
}

# ---- mujoco ---------------------------------------------------------------------------------------------------------
if want mujoco; then
  info "[mujoco] $MUJOCO_VENV"
  venv "$MUJOCO_VENV"
  [ "$WITH_TORCH" = 0 ] || torch_into "$MUJOCO_VENV" "$TORCH_VER"
  case "$MUJOCO_VER" in
    4) MJ="mujoco>=4.1,<5" MJ_MAJOR=4 ;;
    3) MJ="mujoco>=3.2,<4" MJ_MAJOR=3 ;;
    [0-9]*.[0-9]*) MJ="mujoco==$MUJOCO_VER" MJ_MAJOR="${MUJOCO_VER%%.*}" ;;
    *) die "--mujoco: 4, 3 or a version such as 4.1.0 (got $MUJOCO_VER)" ;;
  esac
  cur="$(installed "$MUJOCO_VENV" mujoco)"
  if [ "$cur" != "-" ] && [ "${cur%%.*}" != "$MJ_MAJOR" ] && [ "$UPGRADE_MUJOCO" = 0 ]; then
    die "$MUJOCO_VENV has mujoco $cur; MuJoCo $MJ_MAJOR goes in a venv of its own (--mujoco-venv ~/.venv-mujoco$MJ_MAJOR: other projects may use this one), or pass --upgrade-mujoco to change it"
  fi
  PKGS=("$MJ" numpy trimesh pillow pycollada mjviser)  # the worker runs studio's URDF and mesh code
  [ -n "$DRIVER_CUDA" ] && PKGS+=("mujoco-warp>=$MJ_MAJOR,<$((MJ_MAJOR + 1))")  # GPU MuJoCo (Warp), the same major version
  run "${UV[@]}" --python "$MUJOCO_VENV/bin/python" "${PKGS[@]}"
  has "$MUJOCO_VENV" fastmq || run "${UV[@]}" --python "$MUJOCO_VENV/bin/python" "$FASTMQ_SRC"  # robots' links, the line's I/O
fi

# ---- isaac ----------------------------------------------------------------------------------------------------------
if want isaac; then
  info "[isaac] $ISAAC_VENV"
  if [ -z "$DRIVER_CUDA" ]; then
    warn "Isaac Sim needs a working NVIDIA driver: skipped"
  else
    vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    [ "${vram:-0}" -ge 8000 ] || warn "Isaac Sim needs 8 GB of GPU memory or more (this GPU: ${vram} MiB)"
    glibc=$(ldd --version | head -1 | awk '{print $NF}')
    [ "$(printf '%s\n2.35\n' "$glibc" | sort -V | head -1)" = 2.35 ] ||
      die "Isaac Sim's wheels need glibc 2.35 or newer (Ubuntu 22.04+); this system has $glibc"
    venv "$ISAAC_VENV"
    if has "$ISAAC_VENV" isaacsim; then
      info "isaacsim $(installed "$ISAAC_VENV" isaacsim) already in $ISAAC_VENV: kept"
      run "${UV[@]}" --python "$ISAAC_VENV/bin/python" trimesh pillow  # the worker's 3D-view meshes
    else
      # One resolve for Isaac Sim, its PyTorch (CUDA build) and the worker's mesh loaders. urllib3: isaacsim-kernel
      # 6.2 pins a release with a security advisory (GHSA-vxq7-64xx-v4gw); Isaac Lab overrides it the same way.
      info "Isaac Sim $ISAACSIM_VER, torch $ISAAC_TORCH ($(torch_index)) (about 20 GB to download)"
      ovr="$(mktemp)"; echo "urllib3>=2.8.0" > "$ovr"
      run "${UV[@]}" --python "$ISAAC_VENV/bin/python" "isaacsim[all,extscache]==$ISAACSIM_VER" \
        "torch==$ISAAC_TORCH" torchvision trimesh pillow --overrides "$ovr" \
        --extra-index-url https://pypi.nvidia.com --extra-index-url "https://download.pytorch.org/whl/$(torch_index)" \
        --index-strategy unsafe-best-match
      rm -f "$ovr"
    fi
  fi
fi

[ "${PARTS[*]}" = driver ] && exit 0

# ---- studio.toml ----------------------------------------------------------------------------------------------------
if [ "$CONFIG" = 1 ] && { want mujoco || want isaac; }; then
  if [ "$EULA" = ask ] && want isaac && [ -n "$DRIVER_CUDA" ]; then
    echo "Isaac Sim needs the NVIDIA Omniverse License Agreement: https://docs.omniverse.nvidia.com/eula"
    if [ "$YES" = 0 ] && read -r -p "accept it for the studio's Isaac worker? [y/N] " a && [[ "$a" =~ ^[Yy] ]]; then EULA=yes; else EULA=no; fi
  fi
  SETS=()
  want mujoco && SETS+=("mujoco.python=$MUJOCO_VENV/bin/python")
  want isaac && [ -n "$DRIVER_CUDA" ] && SETS+=("isaac.python=$ISAAC_VENV/bin/python")
  [ "$EULA" = yes ] && SETS+=("isaac.accept_eula=true")
  CFG="${XDG_CONFIG_HOME:-$HOME/.config}/robot_studio/studio.toml"
  info "studio.toml: ${SETS[*]}"
  STUDIO_PY="$STUDIO_VENV/bin/python"; [ -x "$STUDIO_PY" ] || STUDIO_PY=python3
  [ "$DRY" = 1 ] || "$STUDIO_PY" - "$CFG" "$ROOT" "${SETS[@]}" <<'PY'
import re, sys, tomllib
from pathlib import Path

cfg, root, sets = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
if not cfg.exists():
    sys.path.insert(0, root)
    from studio.config import write_template
    write_template(cfg)
text = cfg.read_text()
for item in sets:
    key, value = item.split("=", 1)
    sim, name = key.split(".")
    value = "true" if value == "true" else f'"{value}"'
    head = f"[simulators.{sim}]"
    if head not in text:
        text = text.rstrip() + f"\n\n{head}\n"
    start = text.index(head) + len(head)
    nxt = re.search(r"^\[", text[start:], re.M)
    end = start + nxt.start() if nxt else len(text)
    section = text[start:end]
    line = re.compile(rf"^#?\s*{name}\s*=.*$", re.M)
    new = f"{name} = {value}"
    section = line.sub(new, section, count=1) if line.search(section) else section.rstrip("\n") + f"\n{new}\n\n"
    text = text[:start] + section + text[end:]
tomllib.loads(text)  # still valid
cfg.write_text(text)
print(f"   {cfg}")
PY
fi

# ---- check ----------------------------------------------------------------------------------------------------------
[ "$DRY" = 1 ] && exit 0
info "installed"
want studio && printf '   studio  %s  pin %s, EAIK %s\n' "$STUDIO_VENV" "$(installed "$STUDIO_VENV" pin)" "$(installed "$STUDIO_VENV" EAIK)"
check_torch() {
  "$1/bin/python" -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU', torch.cuda.is_available())" 2>/dev/null || echo "torch: -"
}
if want mujoco && [ -x "$MUJOCO_VENV/bin/python" ]; then
  printf '   mujoco  %s  mujoco %s, mujoco-warp %s, ' "$MUJOCO_VENV" "$(installed "$MUJOCO_VENV" mujoco)" "$(installed "$MUJOCO_VENV" mujoco-warp)"
  check_torch "$MUJOCO_VENV"
fi
if want isaac && [ -x "$ISAAC_VENV/bin/python" ]; then
  printf '   isaac   %s  isaacsim %s, urdf-usd-converter %s, ' "$ISAAC_VENV" "$(installed "$ISAAC_VENV" isaacsim)" "$(installed "$ISAAC_VENV" urdf-usd-converter)"
  check_torch "$ISAAC_VENV"
fi
if [ -x "$STUDIO_VENV/bin/studio" ]; then
  info "studio doctor"
  "$STUDIO_VENV/bin/studio" doctor || true
  echo "a full check (starts each simulator once; Isaac's first start takes minutes): $STUDIO_VENV/bin/studio doctor --smoke"
fi
