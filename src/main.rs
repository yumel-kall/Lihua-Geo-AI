use anyhow::{bail, Result};
use axum::{
    body::Bytes,
    extract::State,
    http::StatusCode,
    response::Html,
    routing::{get, post},
    Json, Router,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::{
    conv2d, linear, loss, ops, AdamW, Conv2d, Conv2dConfig, Linear, Module, Optimizer,
    ParamsAdamW, VarBuilder, VarMap,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const CLASSES: [&str; 5] = ["Hutan Lebat", "Perairan", "Pemukiman", "Pertanian", "Lahan Terbuka"];

struct SatelitNet {
    conv1: Conv2d,
    conv2: Conv2d,
    fc: Linear,
}

impl SatelitNet {
    fn new(in_bands: usize, num_classes: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig { padding: 1, stride: 1, ..Default::default() };
        let conv1 = conv2d(in_bands, 32, 3, cfg, vb.pp("conv1"))?;
        let conv2 = conv2d(32, 64, 3, cfg, vb.pp("conv2"))?;
        let fc = linear(64, num_classes, vb.pp("fc"))?;
        Ok(Self { conv1, conv2, fc })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.conv1.forward(x)?.relu()?;
        let x = self.conv2.forward(&x)?.relu()?;
        let x = x.mean(3)?.mean(2)?;
        Ok(self.fc.forward(&x)?)
    }

    fn segment_image(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        let feat = self.conv1.forward(x)?.relu()?;
        let feat = self.conv2.forward(&feat)?.relu()?;
        let feat = feat.squeeze(0)?.permute((1, 2, 0))?.reshape((h * w, 64))?;
        Ok(self.fc.forward(&feat)?)
    }
}

fn decode_geotiff_13band<R: Read + std::io::Seek>(mut reader: R) -> Result<(Vec<f32>, usize, usize, usize)> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    if bytes.len() < 8 { bail!("File TIFF terlalu kecil"); }

    let le = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => bail!("Header TIFF tidak valid"),
    };
    let u16_at = |o: usize| -> u16 {
        if le { u16::from_le_bytes([bytes[o], bytes[o + 1]]) }
        else { u16::from_be_bytes([bytes[o], bytes[o + 1]]) }
    };
    let u32_at = |o: usize| -> u32 {
        if le { u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) }
        else { u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) }
    };

    let ifd = u32_at(4) as usize;
    let count = u16_at(ifd) as usize;

    let (mut w, mut h, mut spp, mut planar, mut comp) = (64usize, 64usize, 13usize, 1u16, 1u16);
    let mut strip_offsets: Vec<usize> = Vec::new();
    let mut strip_counts: Vec<usize> = Vec::new();

    for i in 0..count {
        let e = ifd + 2 + i * 12;
        if e + 12 > bytes.len() { break; }
        let tag = u16_at(e);
        let typ = u16_at(e + 2);
        let cnt = u32_at(e + 4) as usize;
        let val_u32 = || if typ == 3 && cnt == 1 { u16_at(e + 8) as usize } else { u32_at(e + 8) as usize };

        let read_arr = || -> Vec<usize> {
            let elem_sz = if typ == 3 { 2 } else { 4 };
            let off = if cnt * elem_sz <= 4 { e + 8 } else { u32_at(e + 8) as usize };
            (0..cnt).map(|k| {
                let p = off + k * elem_sz;
                if p + elem_sz > bytes.len() { 0 }
                else if typ == 3 { u16_at(p) as usize }
                else { u32_at(p) as usize }
            }).collect()
        };

        match tag {
            256 => w = val_u32(),
            257 => h = val_u32(),
            259 => comp = val_u32() as u16,
            273 => strip_offsets = read_arr(),
            277 => spp = val_u32(),
            279 => strip_counts = read_arr(),
            284 => planar = val_u32() as u16,
            _ => {}
        }
    }

    if comp != 1 { bail!("Kompresi TIFF ({}) belum didukung", comp); }
    let mut raw = Vec::new();
    for (&off, &sz) in strip_offsets.iter().zip(strip_counts.iter()) {
        if off + sz <= bytes.len() { raw.extend_from_slice(&bytes[off..off + sz]); }
    }
    let npix = w * h;
    if raw.len() < npix * spp * 2 { bail!("Data piksel tidak lengkap"); }

    let mut chw = vec![0.0f32; 13 * npix];
    for c in 0..13 {
        let src_c = c.min(spp.saturating_sub(1));
        for i in 0..npix {
            let s_idx = if planar == 2 { src_c * npix + i } else { i * spp + src_c };
            let o = s_idx * 2;
            let v = if le { u16::from_le_bytes([raw[o], raw[o + 1]]) }
                    else { u16::from_be_bytes([raw[o], raw[o + 1]]) };
            chw[c * npix + i] = (v as f32 / 10000.0).clamp(0.0, 1.0);
        }
    }
    Ok((chw, spp, w, h))
}

fn collect_kaggle_tifs(dir: &Path, out: &mut Vec<(PathBuf, u32)>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_kaggle_tifs(&p, out);
            } else if matches!(p.extension().and_then(|s| s.to_str()), Some("tif" | "tiff")) {
                let parent = p.parent().and_then(|par| par.file_name()).and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
                let label = if parent.contains("forest") {
                    Some(0)
                } else if parent.contains("river") || parent.contains("sea") || parent.contains("lake") {
                    Some(1)
                } else if parent.contains("residential") || parent.contains("industrial") || parent.contains("highway") {
                    Some(2)
                } else if parent.contains("crop") || parent.contains("pasture") {
                    Some(3)
                } else if parent.contains("herbaceous") || parent.contains("bare") {
                    Some(4)
                } else {
                    None
                };
                if let Some(cls) = label {
                    out.push((p, cls));
                }
            }
        }
    }
}

/// Cache daftar path ke file teks agar tidak perlu scan 27.597 file tiap kali start
fn load_or_index_kaggle() -> Vec<(PathBuf, u32)> {
    let cache_file = Path::new("kaggle_index.txt");
    if let Ok(txt) = fs::read_to_string(cache_file) {
        let mut list = Vec::new();
        for line in txt.lines() {
            if let Some((cls_s, path_s)) = line.split_once('|') {
                if let Ok(cls) = cls_s.parse::<u32>() {
                    list.push((PathBuf::from(path_s), cls));
                }
            }
        }
        if !list.is_empty() {
            return list;
        }
    }

    println!("🔍 Mengindeks file GeoTIFF di data_kaggle (sekali saja)...");
    let mut list = Vec::new();
    collect_kaggle_tifs(Path::new("data_kaggle"), &mut list);
    let dumped: String = list.iter().map(|(p, c)| format!("{}|{}\n", c, p.display())).collect();
    let _ = fs::write(cache_file, dumped);
    list
}

fn train_from_kaggle_files(all_tifs: &[(PathBuf, u32)], device: &Device) -> Result<(SatelitNet, f32, usize)> {
    let mut class_counts = [0usize; 5];
    let mut batch_data = Vec::new();
    let mut batch_labels = Vec::new();
    let mut target_size = None;

    for (path, cls) in all_tifs {
        let c = *cls as usize;
        if class_counts[c] >= 8 { continue; } // 8 per kelas = 40 citra asli (cepat & akurat)
        match fs::File::open(path).map_err(|e| anyhow::anyhow!("Open: {e}")).and_then(|f| decode_geotiff_13band(f)) {
            Ok((chw, _, w, h)) => {
                if target_size.is_none() { target_size = Some((w, h)); }
                if target_size == Some((w, h)) {
                    batch_data.extend(chw);
                    batch_labels.push(*cls);
                    class_counts[c] += 1;
                }
            }
            Err(e) => {
                eprintln!("⚠️ Gagal baca {:?}: {}", path, e);
            }
        }
    }

    let n = batch_labels.len();
    if n == 0 { bail!("Tidak ada file GeoTIFF valid di data_kaggle"); }
    let (w, h) = target_size.unwrap();

    let train_x = Tensor::from_vec(batch_data, (n, 13, h, w), device)?;
    let train_y = Tensor::from_vec(batch_labels, n, device)?;

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = SatelitNet::new(13, CLASSES.len(), vb)?;
    let mut opt = AdamW::new(varmap.all_vars(), ParamsAdamW { lr: 6e-3, ..Default::default() })?;

    let mut last_acc = 0.0;
    for epoch in 1..=15 {
        let logits = model.forward(&train_x)?;
        let loss = loss::cross_entropy(&logits, &train_y)?;
        opt.backward_step(&loss)?;

        last_acc = logits.argmax(1)?.eq(&train_y)?.to_dtype(DType::F32)?.mean_all()?.to_scalar::<f32>()? * 100.0;
        println!("Epoch [{:02}/15] | Loss: {:.4} | Akurasi: {:.1}%", epoch, loss.to_scalar::<f32>()?, last_acc);
    }
    let _ = varmap.save("model_satelit_kaggle.safetensors");
    Ok((model, last_acc, n))
}

fn build_real_satellite_mosaic(all_tifs: &[(PathBuf, u32)]) -> Result<(Vec<f32>, usize, usize)> {
    let mut by_class: [Vec<&PathBuf>; 5] = [vec![], vec![], vec![], vec![], vec![]];
    for (p, cls) in all_tifs {
        by_class[*cls as usize].push(p);
    }

    let seed = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as usize;
    let layout = [
        0, 0, 1, 3,
        0, 1, 2, 3,
        1, 2, 2, 4,
        3, 3, 4, 0,
    ];

    let tile_size = 64;
    let grid = 4;
    let full = tile_size * grid;
    let mut mosaic = vec![0.0f32; 13 * full * full];

    for (idx, &cls) in layout.iter().enumerate() {
        let gx = idx % grid;
        let gy = idx / grid;
        let pool = &by_class[cls];
        if pool.is_empty() { continue; }
        let pick = pool[(seed.wrapping_add(idx * 7919)) % pool.len()];

        if let Ok(file) = fs::File::open(pick) {
            if let Ok((chw, _, w, h)) = decode_geotiff_13band(file) {
                if w == tile_size && h == tile_size {
                    for c in 0..13 {
                        for y in 0..tile_size {
                            for x in 0..tile_size {
                                let dst_x = gx * tile_size + x;
                                let dst_y = gy * tile_size + y;
                                mosaic[(c * full + dst_y) * full + dst_x] = chw[(c * tile_size + y) * tile_size + x];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((mosaic, full, full))
}

struct AppState {
    model: RwLock<SatelitNet>,
    device: Device,
    all_tifs: Vec<(PathBuf, u32)>,
}

#[derive(Deserialize)]
struct KaggleScanRequest { path: String }

#[derive(Serialize)]
struct KaggleInfoResponse {
    total_files: usize,
    samples: Vec<String>,
}

#[derive(Serialize)]
struct RetrainResponse {
    ok: bool,
    message: String,
    accuracy: f32,
    trained_count: usize,
    sec: f64,
}

#[derive(Serialize)]
struct ScanResponse {
    width: usize,
    height: usize,
    bands: usize,
    elapsed_ms: f64,
    rgb: Vec<u8>,
    nir_false: Vec<u8>,
    predictions: Vec<usize>,
    confidences: Vec<f32>,
    ndvi_map: Vec<f32>,
    ndwi_map: Vec<f32>,
    spectra: Vec<Vec<f32>>,
}

fn percentile_bounds(vals: &[f32]) -> (f32, f32) {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = sorted[(sorted.len() as f32 * 0.02) as usize];
    let hi = sorted[((sorted.len() as f32 * 0.98) as usize).min(sorted.len() - 1)];
    (lo, (hi - lo).max(1e-4))
}

fn infer_raster(model: &SatelitNet, device: &Device, chw: Vec<f32>, bands: usize, w: usize, h: usize) -> Result<ScanResponse> {
    let start = Instant::now();
    let tensor = Tensor::from_vec(chw.clone(), (1, 13, h, w), device)?;
    let logits = model.segment_image(&tensor)?;
    let probs = ops::softmax(&logits, 1)?.to_vec2::<f32>()?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let npix = w * h;
    let b_slice = &chw[1 * npix..2 * npix];
    let g_slice = &chw[2 * npix..3 * npix];
    let r_slice = &chw[3 * npix..4 * npix];
    let n_slice = &chw[7 * npix..8 * npix];

    let (r_lo, r_span) = percentile_bounds(r_slice);
    let (g_lo, g_span) = percentile_bounds(g_slice);
    let (b_lo, b_span) = percentile_bounds(b_slice);
    let (n_lo, n_span) = percentile_bounds(n_slice);

    let stretch = |v: f32, lo: f32, span: f32| -> u8 {
        let norm = ((v - lo) / span).clamp(0.0, 1.0).powf(0.78);
        (norm * 255.0) as u8
    };

    let mut rgb = Vec::with_capacity(npix * 3);
    let mut nir_false = Vec::with_capacity(npix * 3);
    let mut predictions = Vec::with_capacity(npix);
    let mut confidences = Vec::with_capacity(npix);
    let mut ndvi_map = Vec::with_capacity(npix);
    let mut ndwi_map = Vec::with_capacity(npix);
    let mut spectra = Vec::with_capacity(npix);

    for i in 0..npix {
        let b = b_slice[i];
        let g = g_slice[i];
        let r = r_slice[i];
        let n = n_slice[i];

        rgb.push(stretch(r, r_lo, r_span));
        rgb.push(stretch(g, g_lo, g_span));
        rgb.push(stretch(b, b_lo, b_span));

        nir_false.push(stretch(n, n_lo, n_span));
        nir_false.push(stretch(r, r_lo, r_span));
        nir_false.push(stretch(g, g_lo, g_span));

        ndvi_map.push((n - r) / (n + r + 1e-6));
        ndwi_map.push((g - n) / (g + n + 1e-6));

        let mut pix_spec = Vec::with_capacity(13);
        for c in 0..13 {
            pix_spec.push(chw[c * npix + i]);
        }
        spectra.push(pix_spec);

        let (best_cls, &best_conf) = probs[i]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        predictions.push(best_cls);
        confidences.push(best_conf);
    }

    Ok(ScanResponse { width: w, height: h, bands, elapsed_ms, rgb, nir_false, predictions, confidences, ndvi_map, ndwi_map, spectra })
}

async fn index_page() -> Html<&'static str> {
    Html(include_str!("index.html"))
}

async fn api_kaggle_info(State(state): State<Arc<AppState>>) -> Json<KaggleInfoResponse> {
    let samples = state.all_tifs.iter().step_by((state.all_tifs.len() / 40).max(1)).take(40)
        .map(|(p, _)| p.to_string_lossy().to_string())
        .collect();
    Json(KaggleInfoResponse { total_files: state.all_tifs.len(), samples })
}

async fn api_mosaic(State(state): State<Arc<AppState>>) -> std::result::Result<Json<ScanResponse>, StatusCode> {
    let (chw, w, h) = build_real_satellite_mosaic(&state.all_tifs).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let model = state.model.read().unwrap();
    infer_raster(&model, &state.device, chw, 13, w, h).map(Json).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

async fn api_kaggle_scan(State(state): State<Arc<AppState>>, Json(req): Json<KaggleScanRequest>) -> std::result::Result<Json<ScanResponse>, StatusCode> {
    let file = fs::File::open(&req.path).map_err(|_| StatusCode::NOT_FOUND)?;
    let (chw, raw_bands, w, h) = decode_geotiff_13band(file).map_err(|_| StatusCode::BAD_REQUEST)?;
    let model = state.model.read().unwrap();
    infer_raster(&model, &state.device, chw, raw_bands, w, h).map(Json).map_err(|_| StatusCode::BAD_REQUEST)
}

async fn api_scan_tif(State(state): State<Arc<AppState>>, body: Bytes) -> std::result::Result<Json<ScanResponse>, StatusCode> {
    let (chw, raw_bands, w, h) = decode_geotiff_13band(Cursor::new(body.to_vec())).map_err(|_| StatusCode::BAD_REQUEST)?;
    let model = state.model.read().unwrap();
    infer_raster(&model, &state.device, chw, raw_bands, w, h).map(Json).map_err(|_| StatusCode::BAD_REQUEST)
}

async fn api_retrain(State(state): State<Arc<AppState>>) -> Json<RetrainResponse> {
    let t0 = Instant::now();
    match train_from_kaggle_files(&state.all_tifs, &state.device) {
        Ok((new_model, acc, count)) => {
            *state.model.write().unwrap() = new_model;
            Json(RetrainResponse {
                ok: true,
                message: "OK".into(),
                accuracy: acc,
                trained_count: count,
                sec: t0.elapsed().as_secs_f64(),
            })
        }
        Err(e) => Json(RetrainResponse {
            ok: false,
            message: e.to_string(),
            accuracy: 0.0,
            trained_count: 0,
            sec: 0.0,
        }),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let device = Device::Cpu;
    let all_tifs = load_or_index_kaggle();
    println!("📦 {} citra GeoTIFF Sentinel-2 asli siap.", all_tifs.len());

    let weights_path = Path::new("model_satelit_kaggle.safetensors");
    let model = if weights_path.exists() {
        let mut varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let m = SatelitNet::new(13, CLASSES.len(), vb)?;
        varmap.load(weights_path)?;
        println!("⚡ Bobot model Kaggle dimuat instan!");
        m
    } else {
        println!("🧠 Melatih SatelitNet CNN pertama kali pada citra Sentinel-2 asli...");
        let (m, acc, count) = train_from_kaggle_files(&all_tifs, &device)?;
        println!("✅ Model siap! Akurasi latih: {:.1}% ({} citra asli)", acc, count);
        m
    };

    let state = Arc::new(AppState {
        model: RwLock::new(model),
        device,
        all_tifs,
    });

    let app = Router::new()
        .route("/", get(index_page))
        .route("/api/kaggle-info", get(api_kaggle_info))
        .route("/api/mosaic", get(api_mosaic))
        .route("/api/kaggle-scan", post(api_kaggle_scan))
        .route("/api/scan-tif", post(api_scan_tif))
        .route("/api/retrain", post(api_retrain))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:0").await?;
    let port = listener.local_addr()?.port();
    println!("\n🛰️ SatelitNet Earth Observation Studio aktif! Buka: http://localhost:{}", port);
    axum::serve(listener, app).await?;

    Ok(())
}
