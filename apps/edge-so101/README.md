# so101-edge

SO-101 edge trajectory player and HTTP service backed by [`hebbian-so101`](https://github.com/Hebbian-Robotics/so101).

It speaks the same HTTP contract as [`examples/edge-rust`](../edge-rust/) (`GET /health`, `GET /pose`, `POST /play`, `POST /stop`) so the host planner (`examples/host/app/planner_server.py`) can coordinate a B601-RS and an SO-101 as heterogeneous arms in a single workspace.

## Offline / Mock Testing

```bash
# Run unit, mock-bus, and HTTP contract tests inside Docker (Rust 1.92)
docker build --target test examples/so101-edge

# Run a mock SO-101 edge server locally on :8082
docker build --target runtime -t so101-edge:local examples/so101-edge
docker run --rm -p 8082:8082 so101-edge:local \
  serve --mock --allow-no-token --allow-execute
```

## Real Hardware (Linux / Raspberry Pi)

```bash
# Cross-compile a static binary for Raspberry Pi Zero W (ARMv6 hard-float musl, default stage):
docker build --output examples/so101-edge/dist examples/so101-edge

# Interactive torque-off calibration & servo register commissioning on the Pi:
sudo systemctl stop so101-edge
sudo /usr/local/bin/so101-edge calibrate --port /dev/so101-arm --out /etc/so101/calibration.json
sudo systemctl start so101-edge

# 5 V STS3215 variant (default: --voltage 5v -> 4.5..6.5 V):
so101-edge serve \
  --listen 0.0.0.0:8082 \
  --port /dev/so101-arm \
  --calibration /etc/so101/calibration.json \
  --token "$SO101_EDGE_TOKEN"

# 12 V STS3215 variant (--voltage 12v -> 10.0..13.0 V; also supports 7.4v -> 6.0..8.5 V,
# plus optional --min-voltage / --max-voltage overrides):
so101-edge serve \
  --listen 0.0.0.0:8082 \
  --port /dev/so101-arm \
  --calibration /etc/so101/calibration.json \
  --voltage 12v \
  --token "$SO101_EDGE_TOKEN" \
  --allow-execute
```
