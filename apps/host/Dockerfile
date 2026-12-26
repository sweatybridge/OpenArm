# Host image: the capture server and every one-shot CV tool.
#
# One image, three entry points: `gateway/capture_server.py` (the long-running
# service), the CLIs in `cli/` (calibrate_intrinsics, calibrate_extrinsics,
# identify_cad, make_cert) and `tests/selftest.py`. compose.yaml runs it as
# `capture`, `activities`, and `tools`.
#
# opencv-contrib is required for cv2.aruco; the headless build keeps X11 out.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/lib:/app/gateway:/app/substrate

# The headless OpenCV wheel still links glib at import time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Mirrors the host layout: /app is the project root, shared libraries in
# /app/lib, servers in /app/gateway, CLIs in /app/cli, pages in /app/web,
# durable deploy files in /app/config, scratch in /app/work.
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Pre-fetch pinned B601-RS + SO-101 CAD visual meshes outside /app/lib so
# compose's ./lib:/app/lib:ro bind mount never shadows them on a fresh clone.
ENV REBOT_CAD_MESH_DIR=/opt/rebot-cad/meshes
COPY lib/cad/fetch.py lib/cad/ReBot_Arm_RS.urdf lib/cad/SO101_Arm.urdf ./lib/cad/
RUN python lib/cad/fetch.py --arm all --meshes-only --mesh-dir /opt/rebot-cad/meshes

COPY lib ./lib
COPY gateway ./gateway
COPY cli ./cli
COPY web ./web
COPY tests ./tests
COPY substrate ./substrate

# Runs as root on purpose: captures, calibrations and certs are bind mounts
# owned by the host user, and a fixed non-root uid would not be able to write
# them on Linux. Nothing here is exposed beyond the LAN.
EXPOSE 8443
CMD ["python", "gateway/capture_server.py"]
