# LIHUA-Geo-AI

**LIHUA — Earth Observation Studio** is a 3D geospatial visualization and Sentinel-2 satellite analysis platform powered by **Rust**, **Candle AI**, and **MapLibre GL JS**.

Part of the **LIHUA** ecosystem alongside [`LIHUA-GUARD-AI`](https://github.com/yumel-kall/LIHUA-GUARD-AI) (Python) and [`Lihua-Guard-Sanctuary`](https://github.com/yumel-kall/Lihua-Guard-Sanctuary) (C++).

## Features

- **3D Earth Observation Studio** — Interactive 3D GIS interface built with MapLibre GL JS and a responsive `100vh` layout.
- **4-Point AOI Calibration** — Define and calibrate Areas of Interest directly on the map.
- **Sentinel-2 STAC Integration** — Fetch and overlay real-world Sentinel-2 satellite imagery via STAC API.
- **CNN Lab (Hybrid Classification Engine)** — Combines spectral analysis with Candle AI inference inside Rust.
- **Spectral Indicators** — Built-in visual indicators including **NDVI** and **NDWI**.

## Tech Stack

- **Backend & AI Inference:** Rust, Candle AI
- **3D Geospatial Frontend:** MapLibre GL JS, HTML/CSS/JS (`src/index.html`)
- **Satellite Data:** Sentinel-2 via STAC API

## Project Structure

```text
├── src/
│   ├── main.rs        # Rust server, STAC integration & Candle AI inference
│   └── index.html     # 3D GIS & CNN Lab frontend interface
├── Cargo.toml
├── Cargo.lock
└── .gitignore
```

## Getting Started

Make sure you have [Rust & Cargo](https://rustup.rs/) installed.

```bash
git clone [https://github.com/yumel-kall/Lihua-Geo-AI.git](https://github.com/yumel-kall/Lihua-Geo-AI.git)
cd Lihua-Geo-AI
cargo run --release
```

> **Note:** Local model weights (`*.safetensors`), datasets (`data_kaggle/`), and build artifacts (`target/`) are excluded via `.gitignore`.
