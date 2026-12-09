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

# ─── apt sources ──────────────────────────────────────────────────────
# The deadsnakes PPA (for the Python interpreter) added directly: its signing
# key and source line, instead of software-properties-common's
# add-apt-repository. That package pulls in dbus, Python 3.10 and more just to
# add the PPA, and a security.ubuntu.com mirror whose index listed a newer dbus
# than its pool held failed the build with a 404. apt also retries failed
# downloads, so one out-of-step mirror is not a failed build.
FROM ${CUDA_BASE} AS apt_sources

ENV DEBIAN_FRONTEND=noninteractive

ADD --chmod=644 https://keyserver.ubuntu.com/pks/lookup?op=get&search=0xF23C5A6CF475977595C89F51BA6932366A755776 /etc/apt/keyrings/deadsnakes.asc
RUN . /etc/os-release && \
    echo "deb [signed-by=/etc/apt/keyrings/deadsnakes.asc] https://ppa.launchpadcontent.net/deadsnakes/ppa/ubuntu ${VERSION_CODENAME} main" \
        > /etc/apt/sources.list.d/deadsnakes.list && \
    printf 'Acquire::Retries "3";\n' > /etc/apt/apt.conf.d/80-retries

# ─── Builder ──────────────────────────────────────────────────────────
FROM apt_sources AS builder

ARG PYTHON_VERSION

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        curl python${PYTHON_VERSION} python${PYTHON_VERSION}-venv && \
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
FROM apt_sources AS native

ARG PYTHON_VERSION

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        curl python${PYTHON_VERSION} python${PYTHON_VERSION}-venv \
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
FROM apt_sources AS runtime

ARG VERSION=0.0.0
ARG BUILD_NUMBER=0
ARG PYTHON_VERSION

# Install only what's needed at runtime:
#   - python interpreter (deadsnakes)
#   - cuda-cudart-12-6 (CUDA runtime API — required by onnxruntime-gpu)
#   - libcublas-12-6 (BLAS for matmul; cuDNN is bundled in the ORT wheel)
# PyAV bundles libavcodec/libavformat — no system ffmpeg needed.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} \
        cuda-cudart-12-6 \
        libcublas-12-6 && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/* && \
    ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY video_grouper/ /app/video_grouper/
COPY --from=native /app/video_grouper/ball_tracking/_secure_loader_native*.so /app/video_grouper/ball_tracking/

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
