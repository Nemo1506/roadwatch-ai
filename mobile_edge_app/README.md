# RoadWatch Edge Node (Flutter)

Lightweight mobile sensor client that pairs GPS, gravity-removed Z-axis linear acceleration
(`WelfordRingBuffer` with `ddof = 1` sample standard deviation), and camera capture to stream
telemetry and road images to the RoadWatch AI FastAPI server over a Cloudflare Tunnel HTTPS URL.

> **Build note:** Compile with a machine that has Flutter SDK installed:
> ```bash
> cd mobile_edge_app
> flutter pub get
> flutter run
> ```
