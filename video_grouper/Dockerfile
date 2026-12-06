# Multi-stage GPU-capable image. Single tag works on hosts with or
# without an NVIDIA GPU — onnxruntime falls back to CPUExecutionProvider
# when CUDA isn't available. To actually use the GPU on a capable host,
# pass `--gpus all` (docker run) or set deploy.resources.reservations.devices
# (docker compose).
#
# Sized down by basing on the `:base` CUDA image (driver stub + apt repo
# config only, no actual CUDA libs) and apt-installing only the specific
# runtime libraries onnxruntime-gpu needs: cudart and cublas from apt, and
# cuDNN, cuFFT and cuRAND copied file by file from the `cudalibs` stage below
# (the ORT wheel bundles none of them; its CUDA provider links all of them).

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

# ─── CUDA provider libraries ──────────────────────────────────────────
# onnxruntime-gpu's CUDA provider (libonnxruntime_providers_cuda.so) links
# libcudnn.so.9, libcufft.so.11 and libcurand.so.10; without any one of them
# the provider does not load and every model runs on the CPU. The apt
# packages hold ~1.2 GB, so this stage installs them and keeps only the files
# the provider uses:
#   - cuDNN 9.5.1, the last 9.x line that supports Pascal GPUs (GTX 10-series;
#     training/docs/DECISIONS.md, 2026-12-04). libcudnn.so.9 is a small shim
#     that opens its sub-libraries by name. libcudnn_adv (234 MB: RNN and
#     attention, which our convolutional models do not use) is left out, and
#     libnvrtc is not installed, so cuDNN uses its precompiled engines.
#   - libcufft.so.11 and libcurand.so.10 (linked by the provider, ~360 MB).
# `cp -L` stores each library under its soname as a real file.
FROM ${CUDA_BASE} AS cudalibs
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libcudnn9-cuda-12=9.5.1.17-1 \
        libcufft-12-6=11.3.0.4-1 \
        libcurand-12-6=10.3.7.77-1 && \
    mkdir /ort-cuda && \
    for lib in libcudnn.so.9 libcudnn_graph.so.9 libcudnn_ops.so.9 \
               libcudnn_cnn.so.9 libcudnn_heuristic.so.9 \
               libcudnn_engines_precompiled.so.9 \
               libcudnn_engines_runtime_compiled.so.9 \
               libcufft.so.11 libcurand.so.10; do \
        src=$(find / -xdev -name "$lib" 2>/dev/null | head -n 1); \
        [ -n "$src" ] || { echo "missing $lib"; exit 1; }; \
        cp -L "$src" /ort-cuda/ || exit 1; \
    done && \
    ls -la /ort-cuda

# ─── Runtime ──────────────────────────────────────────────────────────
FROM ${CUDA_BASE} AS runtime

ARG VERSION=0.0.0
ARG BUILD_NUMBER=0
ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive

# Install only what's needed at runtime:
#   - python interpreter (deadsnakes)
#   - cuda-cudart-12-6 (CUDA runtime API — required by onnxruntime-gpu)
#   - libcublas-12-6 (cuBLAS and cuBLASLt; cuDNN, cuFFT and cuRAND come from
#     the cudalibs stage)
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

ENV PATH="/app/.venv/bin:${PATH}"

COPY --from=cudalibs /ort-cuda/ /usr/local/lib/ort-cuda/
RUN echo /usr/local/lib/ort-cuda > /etc/ld.so.conf.d/ort-cuda.conf && ldconfig

# Fail the image build if the CUDA provider could not load. Every library it
# links must resolve (libcuda.so.1, the driver, is not linked: it is opened at
# run time from the host), and the cuDNN sub-libraries its shim opens by name
# must be present. This needs no GPU; whether a model then runs on CUDA is
# checked on an NVIDIA host (docs/docker/README.md, "Verify it actually
# loaded the model and picked the right execution provider").
RUN cuda_ep=$(python -c "import onnxruntime, pathlib; print(pathlib.Path(onnxruntime.__file__).parent / 'capi' / 'libonnxruntime_providers_cuda.so')") && \
    ldd "$cuda_ep" && \
    if ldd "$cuda_ep" | grep -q "not found"; then echo "CUDA provider has unresolved libraries"; exit 1; fi && \
    for lib in libcudnn_graph.so.9 libcudnn_ops.so.9 libcudnn_cnn.so.9 \
               libcudnn_heuristic.so.9 libcudnn_engines_precompiled.so.9; do \
        ldconfig -p | grep -q "$lib" || { echo "cuDNN sub-library $lib missing"; exit 1; }; \
    done && \
    for lib in /usr/local/lib/ort-cuda/*; do \
        if ldd "$lib" | grep -q "not found"; then ldd "$lib"; exit 1; fi; \
    done && \
    python -c "import onnxruntime as o; p = o.get_available_providers(); assert 'CUDAExecutionProvider' in p, p; print('providers:', p)"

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
