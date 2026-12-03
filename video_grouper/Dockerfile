# Multi-stage GPU-capable image. Single tag works on hosts with or
# without an NVIDIA GPU — onnxruntime falls back to CPUExecutionProvider
# when CUDA isn't available. To actually use the GPU on a capable host,
# pass `--gpus all` (docker run) or set deploy.resources.reservations.devices
# (docker compose).
#
# Sized down by basing on the `:base` CUDA image (driver stub + apt repo
# config only, no actual CUDA libs) and apt-installing only the specific
# runtime libraries onnxruntime-gpu needs: cudart and cublas. cuDNN is
# bundled inside the ORT wheel itself.

ARG CUDA_BASE=nvidia/cuda:12.6.3-base-ubuntu22.04
ARG PYTHON_VERSION=3.13

# ─── Builder ──────────────────────────────────────────────────────────
FROM ${CUDA_BASE} AS builder

ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl && \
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
# --frozen requires uv.lock to match pyproject.toml.
RUN uv sync --frozen --no-dev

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
FROM ${CUDA_BASE} AS native

ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl && \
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

# ─── Runtime ──────────────────────────────────────────────────────────
FROM ${CUDA_BASE} AS runtime

ARG VERSION=0.0.0
ARG BUILD_NUMBER=0
ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive

# Install only what's needed at runtime:
#   - python interpreter (deadsnakes)
#   - cuda-cudart-12-6 (CUDA runtime API — required by onnxruntime-gpu)
#   - libcublas-12-6 (BLAS for matmul; cuDNN is bundled in the ORT wheel)
# software-properties-common is purged after we're done with the PPA.
# PyAV bundles libavcodec/libavformat — no system ffmpeg needed.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} \
        cuda-cudart-12-6 \
        libcublas-12-6 && \
    apt-get purge -y software-properties-common && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/* && \
    ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY video_grouper/ /app/video_grouper/
COPY --from=native /app/video_grouper/ball_tracking/_secure_loader_native*.so /app/video_grouper/ball_tracking/

# The seam-calibration page (/stitch) loads its toolkit by path from
# /app/reolink-firmware-patching (web/stitch_calibration.py). Only the modules it
# imports go in, matching video_grouper/installer/SoccerCam.spec.
COPY reolink-firmware-patching/vpe/lut2d.py \
     reolink-firmware-patching/vpe/seam_echo.py \
     reolink-firmware-patching/vpe/seam_layers.py \
     reolink-firmware-patching/vpe/seam_metric.py \
     reolink-firmware-patching/vpe/seam_vertical.py \
     reolink-firmware-patching/vpe/stitch_apply.py \
     /app/reolink-firmware-patching/vpe/
COPY reolink-firmware-patching/runtime/camsh.py /app/reolink-firmware-patching/runtime/

ENV PATH="/app/.venv/bin:${PATH}"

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
