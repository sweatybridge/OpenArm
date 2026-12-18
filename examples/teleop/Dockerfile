# Standalone low-latency teleop server image (no OpenCV, Postgres, Pinocchio, or MediaMTX).
# Build from the repo root:
#   docker build -f examples/teleop/Dockerfile -t rebot-teleop:local .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY examples/teleop/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Reuse the single-source-of-truth pure-NumPy kinematics modules from examples/host/app.
COPY examples/host/app/rebot_ik.py \
     examples/host/app/so101_ik.py \
     examples/host/app/multi_arm.py \
     /app/app/
COPY examples/teleop/app/ /app/app/
COPY examples/teleop/web/ /app/web/

EXPOSE 8444

CMD ["python", "/app/app/teleop_server.py"]
