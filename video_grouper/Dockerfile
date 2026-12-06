# syntax=docker/dockerfile:1
# Multi-stage image in two variants, chosen with --build-arg VARIANT:
#
#   cpu  (default; tags latest, <version>)  ONNX Runtime's CPU build on plain
#        Ubuntu. Runs anywhere; models run on the CPU.
#   cuda (tags *-cuda)  onnxruntime-gpu plus the CUDA libraries its CUDA
#        provider links, on the `:base` CUDA image. For hosts with an NVIDIA
#        GPU: pass `--gpus all` (docker run) or set
#        deploy.resources.reservations.devices (docker compose). Without a GPU
#        it falls back to the CPU and reports it.
#
# The variants differ only in the ONNX Runtime build and the CUDA libraries;
# CI builds both, caps each one's size and load-checks the CUDA provider.

ARG VARIANT=cpu
ARG UBUNTU_BASE=ubuntu:22.04
ARG CUDA_BASE=nvidia/cuda:12.6.3-base-ubuntu22.04
ARG PYTHON_VERSION=3.13

# ─── Builder ──────────────────────────────────────────────────────────
FROM ${UBUNTU_BASE} AS builder

ARG PYTHON_VERSION
ARG VARIANT
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        software-properties-common gpg-agent ca-certificates curl && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} python${PYTHON_VERSION}-venv && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python

# uv standalone installer (no pip bootstrap)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    ln -sf /root/.local/bin/uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY video_grouper/ ./video_grouper/

# Build a self-contained .venv with only runtime deps (no dev/tray/service extras).
# --frozen requires uv.lock to match pyproject.toml. The default `ort` group
# is ONNX Runtime's CPU build on Linux; the cuda variant swaps it for the `cuda` extra.
RUN if [ "$VARIANT" = cuda ]; then \
        uv sync --frozen --no-default-groups --extra cuda; \
    elif [ "$VARIANT" = cpu ]; then \
        uv sync --frozen --no-dev; \
    else \
        echo "VARIANT must be cpu or cuda, not '$VARIANT'"; exit 1; \
    fi

# Strip debug symbols from compiled extensions (~100-200 MB savings on
# onnxruntime, opencv, av, numpy, pillow).
RUN find /app/.venv -name "*.so*" -type f -exec strip --strip-unneeded {} + 2>/dev/null || true

# ─── Native model loader ──────────────────────────────────────────────
# Compiles the model loader's native module (licence and encrypted-model
# checks; without it the service runs the pure-Python fallback). Its own stage
# so the compiler toolchain stays out of the builder: with binutils present the
# builder's strip step above really runs, and it breaks numpy's bundled
# OpenBLAS ("ELF load command address/offset not page-aligned"). Build tools are
# pinned to the uv.lock versions; only the .so reaches the runtime stage.
FROM ${UBUNTU_BASE} AS native

ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        software-properties-common gpg-agent ca-certificates curl && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} python${PYTHON_VERSION}-venv \
        python${PYTHON_VERSION}-dev build-essential && \
    rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    ln -sf /root/.local/bin/uv /usr/local/bin/uv

WORKDIR /app
COPY build_native_loader.py ./
COPY video_grouper/ball_tracking/_secure_loader_native.pyx ./video_grouper/ball_tracking/
RUN uv venv /tmp/native-build --python /usr/bin/python${PYTHON_VERSION} && \
    uv pip install --python /tmp/native-build "cython==3.2.4" "setuptools==80.9.0" && \
    /tmp/native-build/bin/python build_native_loader.py build_ext --inplace && \
    ls video_grouper/ball_tracking/_secure_loader_native*.so

# ─── CUDA provider libraries (cuda variant) ───────────────────────────
# onnxruntime-gpu's CUDA provider (libonnxruntime_providers_cuda.so) links
# libcudnn.so.9, libcufft.so.11 and libcurand.so.10 (the wheel bundles none of
# them); without any one of them the provider does not load and every model
# runs on the CPU. This stage installs them and copies only the shared
# libraries into the runtime image (no package metadata, no cuFFTW):
#   - One CUDA 12.6 set, matching the base image's own CUDA runtime, so the
#     loader finds exactly one copy of each library, and the container starts
#     on drivers from the CUDA 12.6 era on. cuDNN 9.5.1 is the version verified
#     on a Pascal GPU (GTX 10-series; training/docs/DECISIONS.md, 2026-12-04,
#     where it ran with CUDA 12.9); this 12.6 pairing is proven by the run on
#     an NVIDIA host the image is accepted with.
#   - cuDNN: the libcudnn.so.9 shim and every sub-library it opens by name,
#     and NVRTC, which its runtime-compiled engines open. When an engine's
#     library is missing, the model's first run fails and ONNX Runtime retries
#     the whole session on the CPU (reported, but slow), so nothing is left out
#     until a run on an NVIDIA GPU with every shipped model shows what is unused.
#   - libcufft.so.11 and libcurand.so.10 (linked by the provider).
# Every CUDA package is pinned, here and in runtime-cuda, so a rebuild gets
# the set the load check below passed with. Each library is copied from the
# path its package installed (exactly one match required), under its soname.
FROM ${CUDA_BASE} AS cudalibs
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libcudnn9-cuda-12=9.5.1.17-1 \
        libcufft-12-6=11.3.0.4-1 \
        libcurand-12-6=10.3.7.77-1 \
        cuda-nvrtc-12-6=12.6.85-1 && \
    mkdir /ort-cuda && \
    for entry in \
        libcudnn9-cuda-12:libcudnn.so.9 libcudnn9-cuda-12:libcudnn_graph.so.9 \
        libcudnn9-cuda-12:libcudnn_ops.so.9 libcudnn9-cuda-12:libcudnn_cnn.so.9 \
        libcudnn9-cuda-12:libcudnn_adv.so.9 libcudnn9-cuda-12:libcudnn_heuristic.so.9 \
        libcudnn9-cuda-12:libcudnn_engines_precompiled.so.9 \
        libcudnn9-cuda-12:libcudnn_engines_runtime_compiled.so.9 \
        libcufft-12-6:libcufft.so.11 libcurand-12-6:libcurand.so.10 \
        cuda-nvrtc-12-6:libnvrtc.so.12 cuda-nvrtc-12-6:libnvrtc-builtins.so.12.6; do \
        pkg=${entry%%:*}; lib=${entry#*:}; \
        src=$(dpkg -L "$pkg" | grep "/$lib\$"); \
        [ "$(printf '%s\n' "$src" | grep -c .)" = 1 ] || { echo "$pkg: expected one $lib, got: $src"; exit 1; }; \
        cp -L "$src" "/ort-cuda/$lib" || exit 1; \
    done && \
    ls -la /ort-cuda

# ─── Runtime bases ────────────────────────────────────────────────────
# Install only what's needed at runtime: the python interpreter (deadsnakes;
# software-properties-common is purged after we're done with the PPA). PyAV
# bundles libavcodec/libavformat, so no system ffmpeg is needed.
FROM ${UBUNTU_BASE} AS runtime-cpu
ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        software-properties-common gpg-agent ca-certificates && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends python${PYTHON_VERSION} && \
    apt-get purge -y software-properties-common gpg-agent && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/* && \
    ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python

# The cuda variant adds the CUDA runtime and cuBLAS/cuBLASLt from apt, and
# cuDNN, cuFFT and cuRAND from the cudalibs stage.
FROM ${CUDA_BASE} AS runtime-cuda
ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        software-properties-common gpg-agent ca-certificates && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} \
        cuda-cudart-12-6=12.6.77-1 \
        libcublas-12-6=12.6.4.1-1 && \
    apt-get purge -y software-properties-common gpg-agent && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/* && \
    ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python
COPY --from=cudalibs /ort-cuda/ /usr/local/lib/ort-cuda/
RUN echo /usr/local/lib/ort-cuda > /etc/ld.so.conf.d/ort-cuda.conf && ldconfig

# ─── Runtime ──────────────────────────────────────────────────────────
FROM runtime-${VARIANT} AS runtime

ARG VERSION=0.0.0
ARG BUILD_NUMBER=0
ARG VARIANT

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY video_grouper/ /app/video_grouper/
COPY --from=native /app/video_grouper/ball_tracking/_secure_loader_native*.so /app/video_grouper/ball_tracking/

ENV PATH="/app/.venv/bin:${PATH}"

# Fail the image build if its ONNX Runtime is not the variant's.
#   cpu: the CPU build, with no CUDA provider in it.
#   cuda: in this fresh process, load the CUDA provider first, then every
#   library it and cuDNN open by name, each by soname (so through the same
#   ld.so.cache lookup ONNX Runtime uses) and with every symbol bound at once
#   (RTLD_NOW): a missing library or a symbol the installed CUDA, cuBLAS or
#   cuDNN lacks fails here. libcuda.so.1, the driver, comes from the host at run
#   time, so this needs no GPU. It shows the libraries load, not that kernels
#   run on a given GPU; that is checked on an NVIDIA host (docs/docker/README.md,
#   "Verify it actually loaded the model and picked the right execution provider").
RUN VARIANT="$VARIANT" python - <<'EOF'
import ctypes, os, pathlib
import onnxruntime
from video_grouper.inference import providers as p
capi = pathlib.Path(onnxruntime.__file__).parent / "capi"
cuda_ep = capi / "libonnxruntime_providers_cuda.so"
# Exactly the variant's build, checked the way the service checks before its
# first session (it refuses an environment holding two builds).
want = {"cpu": ["onnxruntime"], "cuda": ["onnxruntime-gpu"]}[os.environ["VARIANT"]]
assert p.installed_onnxruntime_builds() == want, p.installed_onnxruntime_builds()
p.check_one_onnxruntime_build()
print("onnxruntime build:", want[0])
if os.environ["VARIANT"] == "cpu":
    providers = onnxruntime.get_available_providers()
    assert "CUDAExecutionProvider" not in providers and not cuda_ep.exists(), providers
    print("cpu build:", providers)
else:
    now = os.RTLD_NOW | os.RTLD_GLOBAL
    ctypes.CDLL(str(capi / "libonnxruntime_providers_shared.so"), mode=now)
    ctypes.CDLL(str(cuda_ep), mode=now)
    print("loaded", cuda_ep.name)
    for soname in (
        "libcudnn_graph.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9",
        "libcudnn_adv.so.9", "libcudnn_heuristic.so.9",
        "libcudnn_engines_precompiled.so.9", "libcudnn_engines_runtime_compiled.so.9",
        "libnvrtc.so.12", "libnvrtc-builtins.so.12.6",
    ):
        ctypes.CDLL(soname, mode=os.RTLD_NOW)
        print("loaded", soname)
EOF

# The CPU image carries no CUDA or NVIDIA software (a stray piece means the CUDA
# runtime, a driver library or a CUDA wheel leaked in, and the image is no longer
# the small one). Checked at the sources first, which a list of library names
# would always lag behind: no Python distribution and no Debian package from
# the CUDA or NVIDIA families. Then every file system path, by broad library
# families (libcu* except libcurl, libnv*, libnpp*, libnccl*, the ONNX Runtime
# CUDA and TensorRT providers). Each matcher is first proven on known names (and
# must not match libcurl, numpy or the CPU onnxruntime), so a matcher dropped or
# narrowed fails the build; a check that errors fails it too.
RUN VARIANT="$VARIANT" bash <<'EOF'
set -euo pipefail
[ "$VARIANT" = cpu ] || exit 0

# Python distributions installed in the image's environment.
python - <<'PY'
import importlib.metadata as md
import re

CUDA_DIST = re.compile(r"^(nvidia[-_].*|.*cuda.*|onnxruntime[-_]gpu|tensorrt.*|cupy.*)$")
must_match = ["nvidia-cudnn-cu12", "nvidia-cublas-cu12", "nvidia_nvjitlink_cu12",
              "onnxruntime-gpu", "cuda-python", "tensorrt", "cupy-cuda12x"]
must_not = ["onnxruntime", "numpy", "opencv-python-headless", "av"]
bad = [n for n in must_match if not CUDA_DIST.match(n)] + [n for n in must_not if CUDA_DIST.match(n)]
assert not bad, f"the CUDA distribution check is wrong for {bad}"
names = sorted({(d.metadata["Name"] or "").lower() for d in md.distributions()})
assert names, "no Python distributions found: the check would pass on nothing"
found = [n for n in names if CUDA_DIST.match(n)]
assert not found, f"CUDA Python distributions in the CPU image: {found}"
print(f"cpu image: no CUDA Python distributions ({len(names)} checked)")
PY

# Debian packages.
cuda_pkg() { grep -E '^(cuda|nvidia|libnvidia|libcuda|libcudnn|libcublas|libcufft|libcurand|libcusparse|libcusolver|libcupti|libcufile|libnv|libnpp|libnccl|tensorrt)' || true; }
printf '%s\n' cuda-cudart-12-6 libcudnn9-cuda-12 libcublas-12-6 libcufft-12-6 \
    libcurand-12-6 libcusparse-12-6 libcusolver-12-6 libnvjitlink-12-6 \
    libnvinfer10 libnccl2 nvidia-container-toolkit libnvidia-compute-550 \
    libnpp-12-6 cuda-nvrtc-12-6 libcufile-12-6 > /tmp/known-pkgs
printf '%s\n' libcurl4 curl libcups2 > /tmp/other-pkgs
if [ "$(cuda_pkg < /tmp/known-pkgs | wc -l)" -ne "$(wc -l < /tmp/known-pkgs)" ] \
    || [ -n "$(cuda_pkg < /tmp/other-pkgs)" ]; then
    echo "the CUDA package check is wrong"; exit 1
fi
dpkg-query -W -f '${Package}\n' > /tmp/pkgs
[ -s /tmp/pkgs ] || { echo "dpkg-query listed no packages"; exit 1; }
cuda_pkg < /tmp/pkgs > /tmp/cuda-pkgs
if [ -s /tmp/cuda-pkgs ]; then echo "CUDA packages in the CPU image:"; cat /tmp/cuda-pkgs; exit 1; fi
echo "cpu image: no CUDA packages ($(wc -l < /tmp/pkgs) checked)"
rm /tmp/known-pkgs /tmp/other-pkgs /tmp/pkgs /tmp/cuda-pkgs

# Library files anywhere on the image's file system.
scan() {
    find "$1" -xdev \( \( -name 'libcu*.so*' ! -name 'libcurl*' \) \
        -o -name 'libnv*.so*' -o -name 'libnpp*.so*' -o -name 'libnccl*.so*' \
        -o -name 'libonnxruntime_providers_cuda*' \
        -o -name 'libonnxruntime_providers_tensorrt*' \) -print
}
must_find=(
    libcuda.so.1 libcudart.so.12 libcudnn.so.9 libcudnn_ops.so.9 libcublas.so.12
    libcublasLt.so.12 libcufft.so.11 libcurand.so.10 libcusparse.so.12
    libcusolver.so.11 libcupti.so.12 libcufile.so.0 libnvrtc.so.12
    libnvrtc-builtins.so.12.6 libnvJitLink.so.12 libnvfatbin.so.12 libnvjpeg.so.12
    libnppc.so.12 libnccl.so.2 libnvinfer.so.10 libnvidia-ml.so.1
    libonnxruntime_providers_cuda.so libonnxruntime_providers_tensorrt.so
)
check=$(mktemp -d)
for f in "${must_find[@]}"; do touch "$check/$f"; done
touch "$check/libcurl.so.4" "$check/libcurl-gnutls.so.4"
scan "$check" > "$check.found"
found=$(wc -l < "$check.found")
if [ "$found" -ne "${#must_find[@]}" ] || grep -q libcurl "$check.found"; then
    echo "the CUDA library scan is wrong: $found of ${#must_find[@]} known CUDA libraries found"
    cat "$check.found"
    exit 1
fi
rm -r "$check" "$check.found"
scan / > /tmp/cuda-libs
if [ -s /tmp/cuda-libs ]; then echo "CUDA libraries in the CPU image:"; cat /tmp/cuda-libs; exit 1; fi
rm /tmp/cuda-libs
echo "cpu image: no CUDA libraries (scan checked on ${#must_find[@]} known names)"
EOF

# Fail the image build if the service would fall back to the Python loader.
RUN python -c "from video_grouper.ball_tracking import secure_loader as s; assert s._NATIVE_AVAILABLE, 'compiled model loader missing from the image'; print('native loader:', s._native.__file__)"

# Stamp the build's version into the checked-in module, keeping everything else
# it defines (the app imports its functions). The import fails the image build
# if either line was not replaced.
RUN sed -i \
        -e "s/^VERSION = .*/VERSION = \"${VERSION}\"/" \
        -e "s/^BUILD_NUMBER = .*/BUILD_NUMBER = \"${BUILD_NUMBER}\"/" \
        /app/video_grouper/version.py && \
    python -c "import sys; from video_grouper import version as v; assert v.get_full_version() == '+'.join(sys.argv[1:]), v.get_full_version()" \
        "${VERSION}" "${BUILD_NUMBER}"

ENV VERSION=${VERSION}
ENV BUILD_NUMBER=${BUILD_NUMBER}

CMD ["python", "-m", "video_grouper"]
