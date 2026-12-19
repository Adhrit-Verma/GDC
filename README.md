<div align="center">

![Gradient Dense Code — GDC v11](assets/readme/hero-banner.jpg)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![GDC version](https://img.shields.io/badge/GDC-v11-22D3EE?labelColor=0B0E14)](CHANGELOG.md)
[![Tests](https://img.shields.io/badge/tests-7%20passing-34D399?labelColor=0B0E14)](test_gdc.py)
[![Status](https://img.shields.io/badge/status-research%20preview-A78BFA?labelColor=0B0E14)](#limitations-and-next-steps)

**A QR code whose modules hold levels, not bits.**

[Showcase](#-see-gdc-v11-in-motion) · [Capacity](#-capacity) · [How It Works](#-how-it-works) · [Robustness](#-robustness) · [Quick Start](#-quick-start) · [Testing](#-testing) · [History](#-format-history-v1v11)

</div>

---

A standard QR code stores **1 bit per module**: black or white. **GDC (Gradient Dense Code)** stores **2 to 6 bits per module** by encoding each data module at 4, 8, or 16 gray levels — or 4 levels per RGB channel (64 states).

Everything outside the data modules remains **standard QR geometry**: finder patterns, separators, timing lines, alignment patterns, format/version areas, and the quiet zone. It frames and locates like the QR codes you already scan, while carrying **2× to 6× the payload inside the exact same physical square**.

| **Up to 6× Density** | **0.0% Simulated SER** | **Zero Decoder Settings** |
| :---: | :---: | :---: |
| `213 B → 1,273 B` at QR V10-M (`RGB-4`) · `2,331 B → 13,723 B` at V40-M | Everyday `4-gray` holds `0.0%` symbol error down to `5.8 px/module` in print+phone sim | Profile (`levels`, `gray/RGB`, `ECC`) is BCH-coded inside the standard QR format area |

> [!NOTE]
> **Research Preview.** GDC is a custom research format decoded by [`gdc.py`](gdc.py). A phone's built-in QR app recognizes the shape (OpenCV's standard `QRDetector` locates it cleanly), **but cannot read the multilevel payload**.

---

## 🎬 See GDC v11 in Motion

<div align="center">

![GDC v11 animated preview](assets/readme/gdc-preview.gif)

![GDC v11 highlights: spectral RGB-4 planes, zigzag + SHAKE-256 whitening, curled print recovery, and RGB-4 optical monolith](assets/readme/gdc-scenes.jpg)

</div>

---

## 📊 Capacity

Incompressible bytes at error-correction level **M**, compared with a standard binary QR code of the same version. Compressible text fits even more because GDC applies `zlib` automatically whenever it reduces size.

![Same-size QR vs GDC comparison](assets/readme/qr-vs-gdc.png)

| Version | Modules | QR (M) | GDC 4-gray | × QR | GDC 8-gray | × QR | GDC 16-gray | × QR | GDC RGB-4 | × QR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 21×21 | 14 | 27 | `1.9×` | 43 | `3.1×` | 59 | `4.2×` | 91 | `6.5×` |
| **5** | 37×37 | 84 | 163 | `1.9×` | 247 | `2.9×` | 328 | `3.9×` | 499 | `5.9×` |
| **10** | 57×57 | 213 | 421 | `2.0×` | 640 | `3.0×` | 847 | `4.0×` | 1,273 | `6.0×` |
| **20** | 97×97 | 666 | 1,336 | `2.0×` | 1,997 | `3.0×` | 2,677 | `4.0×` | 3,999 | `6.0×` |
| **30** | 137×137 | 1,370 | 2,695 | `2.0×` | 4,051 | `3.0×` | 5,420 | `4.0×` | 8,107 | `5.9×` |
| **40** | 177×177 | 2,331 | 4,585 | `2.0×` | 6,859 | `2.9×` | 9,140 | `3.9×` | 13,723 | `5.9×` |

> At maximum QR size (**Version 40-L**): standard QR holds **2,953 bytes** · GDC 4-gray holds **5,905 bytes** · GDC 8-gray holds **8,883 bytes**.  
> Check any profile directly with `python gdc.py capacity --levels 8`.

---

## ⚙️ How It Works

![GDC v11 Encoding & Camera Recovery Pipeline](assets/readme/pipeline-architecture.png)

### Simulated Camera Recovery

![Camera recovery: encoded, simulated capture, and rectified samples](assets/readme/camera-recovery.png)

<details>
<summary><b>Engineering deep dive: why each stage exists (and what was rejected)</b></summary>

- **Standard QR geometry, never a hidden carrier:** v10 placed a colored payload under a dummy QR matrix. v11 abandoned that so every single data module carries multilevel data directly while keeping all QR function patterns pure black/white.
- **5-bit BCH self-describing profile:** `mode`, `levels`, and `ecc` live inside the standard QR format-information modules, so `gdc.decode()` requires zero caller flags.
- **`SHAKE-256` whitening:** XORing interleaved bytes with a deterministic `shake_256` keystream prevents long runs of identical gray/color values from forming distracting visual stripes or skewing tone estimation.
- **Gray-coded levels:** Adjacent luminance/channel values differ by **only 1 bit**, minimizing bit-error propagation when camera noise nudges a sample across a threshold.
- **Homography + Moving-Least-Squares (MLS) residual field:** Standard homography removes perspective, while the local MLS residual absorbs mild lens barrel distortion (`~1%` at V40) and curled paper without the overfitting instability of a global high-degree polynomial.
- **Quantile-seeded 1-D k-means + decision-feedback blur cancellation:** Adapts dynamically to unknown printer/camera gamma curves and subtracts neighbor bleed before final Reed-Solomon + CRC-16 verification.
- **Tried & reverted:** RS erasures ranked by k-means decision margin gave zero gain on the failure cliff (errors there are confident misreads); global residual polynomials overfit clustered alignment points; alignment correlation threshold `0.3` produced false matches.

</details>

---

## 🛡️ Robustness

[`tools/benchmark.py`](tools/benchmark.py) simulates a harsh print-and-phone capture: reduced ink/paper dynamic range, `gamma = 1.6`, warm color cast, perspective tilt, Gaussian blur, uneven shading, JPEG quality `70`, and sensor noise. Reported symbol error rates (SER) are for **Version 10** (`65` modules wide including quiet zone):

| Profile | 5.8 px/module | 8.5 px/module | 12 px/module | Recommended Use |
|---|---|---|---|---|
| **4-gray, M** | ✅ `0.0%` | ✅ `0.0%` | ✅ `0.0%` | **Everyday default** |
| **8-gray, M** | ✅ `0.4–2.2%` | ✅ `≤ 0.3%` | ✅ `0.0%` | Clean prints & screens |
| **16-gray, L** | ❌ `27–31%` | ⚠️ `0.7–6.0%` | ✅ `≤ 1.8%` | Sharp high-res captures |
| **RGB-4, M** | ❌ `~10%` | ✅ `< 1%` | ✅ `0.0%` | High-res displays / lossless |

> **Important:** JPEG chroma subsampling disproportionately hurts RGB-4. All benchmarks above are **simulated** — real-world printer, paper, lighting, and phone-camera testing is the next validation milestone.

---

## 🚀 Quick Start

```bash
python -m pip install -r requirements.txt

# Encode (automatically picks the smallest QR version that fits)
python gdc.py encode hello.png --text "Hello from GDC"
python gdc.py encode doc.png --file notes.txt --levels 8 --ecc Q

# Decode (lossless PNG or tilted camera photo)
python gdc.py decode hello.png
python gdc.py decode photo.jpg --output recovered.bin

# Live webcam scanner (press q to quit) & capacity calculator
python gdc.py scan
python gdc.py capacity --levels 4 --mode rgb
```

### Python API

```python
import gdc

# Returns a PIL Image
image = gdc.encode(b"payload", levels=4, mode="gray", ecc="M")
image.save("code.png")

# Accepts a file path, PIL Image, or OpenCV BGR ndarray
assert gdc.decode("code.png") == b"payload"
```

**Printing tip:** Pass a large enough `--module-px` for your printer DPI and print at least **1 mm per module** on matte paper to minimize glare.

---

## 🧪 Testing

```bash
python -m unittest -v test_gdc
```

The test suite (**7 tests passing**) verifies:
- Exact round trips across **Versions 1–40** at `4`, `8`, and `16` levels in both gray and RGB
- Density advantage over standard QR at every version and ECC level (`L/M/Q/H`)
- Simulated camera captures across **all 4 rotations** and perspective warp
- **Version 40** decode under **`1%` lens barrel distortion**
- Recovery with a **`6×6` module patch completely covered**
- Recognition of symbol geometry by **OpenCV's standard `QRDetector`**

---

## 🗂️ Project Structure

```text
gdc.py                      Complete v11 format: geometry, codec, encoder, decoder, CLI
test_gdc.py                 Unit test suite and simulated camera/damage tests
tools/benchmark.py          Print + phone robustness sweep (SER per profile/resolution)
tools/make_readme_assets.py Regenerates qr-vs-gdc.png and camera-recovery.png from gdc.py
assets/readme/              Visuals, showcase GIF, and pipeline diagram
CHANGELOG.md                Format history (v1–v11)
```

<details>
<summary><b>Format History (v1 → v11)</b></summary>

| Version | Milestone |
|---|---|
| **v11** | Current — single multilevel QR symbol (V1–V40), BCH self-describing profile, MLS + k-means + blur feedback, `argparse` CLI & webcam `scan` |
| **v10** | QR carrier with hidden RGB color data (875 B protected) — later abandoned in favor of v11 |
| **v9** | Field profile: 73×73 grid, 49 px modules, 4-level RGB, 4 finders (2,659 B) |
| **v8** | Large-module profile: 121×121 grid, 31 px modules, 4-module quiet zone (16,384 B) |
| **v7** | Dense protected prototype: 251×251, zlib + RS + perspective, 16-level RGB (78,985 B) |
| **v6** | Earliest surviving code: 99×99, 8-level RGB, 3 finders, CRC-32 (9,430 B) |
| **v2–v5** | Historical prototypes (no surviving source in repo) |
| **v1** | Original Gradient Dense Code technical paper concept (March 8, 2025) |

See [`CHANGELOG.md`](CHANGELOG.md) for full verified details.

</details>

---

## ⚠️ Limitations and Next Steps

- **Dedicated decoder required:** Only `gdc.py` reads the multilevel payload; built-in phone QR scanners do not.
- **Physical validation needed:** Testing across real printers, papers, lighting conditions, and phone sensors is the top priority — contributions of real printed test photos are very welcome.
- **Barrel distortion ceiling:** Above Version 25, full-frame codes tolerate roughly `1%` barrel distortion; framing slightly smaller in the viewport keeps distortion inside the recoverable envelope.
- **Open research ideas:** Perceptually spaced tone levels, CIELAB decoding for RGB-4 robustness.

---

<div align="center">

Created by **Adhrit Verma** · Original concept March 2025 · v11 puts it on standard QR geometry.

</div>
