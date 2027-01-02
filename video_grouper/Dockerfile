# One Dockerfile, one image per kind of hardware (build-arg VARIANT), so nobody
# downloads another vendor's GPU libraries:
#
#   cpu       linux/amd64 and linux/arm64. The default.
#   cuda      linux/amd64. NVIDIA GPUs.
#   openvino  linux/amd64. Intel GPUs.
#   rocm      linux/amd64. AMD GPUs.
#
# Every image runs on the CPU when its GPU is not there. The GPU runs the models
# only: video is decoded and encoded on the CPU on Linux (PyAV brings its own
# FFmpeg, so no system ffmpeg or video drivers are installed).

ARG VARIANT=cpu
ARG PYTHON_IMAGE=python:3.13-slim-trixie
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.7.13
ARG ROCM_VERSION=7.2.2

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS python-base
ENV DEBIAN_FRONTEND=noninteractive

# ─── System libraries, per variant ────────────────────────────────────
FROM python-base AS runtime-cpu

# Intel's compute runtime (the OpenCL driver OpenVINO's GPU plugin loads), from
# Intel's own releases: Debian 13 does not package it. It supports 11th-generation
# Core (Tiger Lake) and newer, and Arc.
FROM scratch AS intel-debs
ADD --checksum=sha256:9d54a23957cb695a9602d389e70d124b3734331a732e7e20074bb6894e221d22 \
    https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/intel-opencl-icd_26.44.40734.8-0_amd64.deb /opencl-icd.deb
ADD --checksum=sha256:053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d \
    https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/libigdgmm12_22.10.2_amd64.deb /gmmlib.deb
ADD --checksum=sha256:552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f \
    https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-core-2_2.43.9%2B23453_amd64.deb /igc-core.deb
ADD --checksum=sha256:aec09bf2e1f30f6bfb79597a42b3f7d9935c5835c5cfbf863f28ceff48fc88d6 \
    https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-opencl-2_2.43.9%2B23453_amd64.deb /igc-opencl.deb

FROM python-base AS runtime-openvino
RUN --mount=type=bind,from=intel-debs,target=/debs \
    apt-get update && \
    apt-get install -y --no-install-recommends ocl-icd-libopencl1 /debs/*.deb && \
    rm -rf /var/lib/apt/lists/*

FROM python-base AS nvidia-libs
COPY --from=uv /uv /usr/local/bin/uv
COPY video_grouper/docker/nvidia-libs.txt /tmp/
RUN uv pip install --system --no-cache --target /opt/nvidia --no-deps --require-hashes \
        -r /tmp/nvidia-libs.txt

FROM python-base AS runtime-cuda
COPY --from=nvidia-libs /opt/nvidia /opt/nvidia
RUN printf '%s\n' /opt/nvidia/nvidia/*/lib > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig
# What the NVIDIA Container Toolkit reads to hand a GPU and nvidia-smi in.
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# ROCm's MIGraphX and its runtime, from AMD's repository (AMD publishes the
# Ubuntu 24.04 packages for Debian 13 too).
FROM python-base AS runtime-rocm
ARG ROCM_VERSION
ADD --chmod=644 https://repo.radeon.com/rocm/rocm.gpg.key /etc/apt/keyrings/rocm.asc
RUN echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/rocm/apt/${ROCM_VERSION} noble main" \
        > /etc/apt/sources.list.d/rocm.list && \
    printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' \
        > /etc/apt/preferences.d/rocm && \
    apt-get update && \
    apt-get install -y --no-install-recommends migraphx hip-runtime-amd && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/*

# ─── Python packages ──────────────────────────────────────────────────
FROM python-base AS builder
ARG VARIANT
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
# The locked runtime dependencies, without three of them: ONNX Runtime comes from
# this variant's own file, and sympy (with mpmath) serves only its model
# conversion tools.
RUN uv sync --frozen --no-dev --no-cache --no-install-project \
        --no-install-package onnxruntime-gpu \
        --no-install-package sympy \
        --no-install-package mpmath
COPY video_grouper/docker/ort-${VARIANT}.txt /tmp/ort.txt
RUN uv pip install --python /app/.venv --no-cache --no-deps --require-hashes -r /tmp/ort.txt
# The MIGraphX wheel's libraries ask for an executable stack, which Debian 13's
# loader refuses ("cannot enable executable stack"). None of them needs one.
RUN if [ "${VARIANT}" = rocm ]; then \
        apt-get update && apt-get install -y --no-install-recommends patchelf && \
        patchelf --clear-execstack /app/.venv/lib/python3.13/site-packages/onnxruntime/capi/*.so* ; \
    fi
# google-api-python-client describes every Google API (about 90 MB); the app
# calls YouTube and Drive.
RUN find /app/.venv/lib/python3.13/site-packages/googleapiclient/discovery_cache/documents \
        -type f ! -name youtube.v3.json ! -name drive.v3.json -delete

# ─── Native model loader ──────────────────────────────────────────────
# Compiles the model loader's native module (licence and encrypted-model
# checks; without it the service runs the pure-Python fallback). Its own stage
# so the compiler toolchain stays out of the image. Build tools are pinned to the
# uv.lock versions; only the .so reaches the runtime stage.
FROM python-base AS native
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY build_native_loader.py ./
COPY video_grouper/ball_tracking/_secure_loader_native.pyx ./video_grouper/ball_tracking/
RUN uv venv /tmp/native-build --python /usr/local/bin/python && \
    uv pip install --python /tmp/native-build --no-cache "cython==3.2.4" "setuptools==80.9.0" && \
    /tmp/native-build/bin/python build_native_loader.py build_ext --inplace && \
    ls video_grouper/ball_tracking/_secure_loader_native*.so

# ─── Runtime ──────────────────────────────────────────────────────────
FROM runtime-${VARIANT} AS runtime

ARG VARIANT
ARG VERSION=0.0.0
ARG BUILD_NUMBER=0

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY video_grouper/ /app/video_grouper/
COPY --from=native /app/video_grouper/ball_tracking/_secure_loader_native*.so /app/video_grouper/ball_tracking/

ENV PATH="/app/.venv/bin:${PATH}"
ENV PYTHONPATH=/app

# Fail the image build if the service would fall back to the Python loader.
RUN python -c "from video_grouper.ball_tracking import secure_loader as s; assert s._NATIVE_AVAILABLE, 'compiled model loader missing from the image'; print('native loader:', s._native.__file__)"

# Fail the image build if this variant's GPU libraries do not load. No GPU is
# needed for that.
RUN python -m video_grouper.inference.image_check ${VARIANT}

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
