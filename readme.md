# 🌍 Zero-Shot Environmental Destruction Detector

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/OpenCLIP-ViT--L/14-412991" alt="OpenCLIP"/>
  <img src="https://img.shields.io/badge/Dataset-ONERA%20Satellite-orange" alt="ONERA"/>
  <img src="https://img.shields.io/badge/Sentinel--2-Multispectral-green" alt="Sentinel-2"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Colab"/>
</p>

<p align="center">
  A <b>zero-shot satellite image analysis framework</b> for detecting, quantifying, and forecasting <b>environmental destruction</b> using vision-language models — with no training, no labelled damage data, and no fine-tuning.<br>
  Combines <b>OpenCLIP ViT-L/14</b> semantic embeddings, <b>NDVI/NDWI spectral indices</b>, <b>patch-level drift detection</b>, <b>graph-based temporal modeling</b>, and <b>future ecological risk projection</b> across 26 global urban/natural scenes from the <a href="https://www.kaggle.com/datasets/soumikrakshit/onera-satellite-change-detection-dataset">ONERA Satellite Change Detection dataset</a>.
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Research Ideas Implemented](#research-ideas-implemented)
- [Novel Contributions vs Existing Papers](#novel-contributions-vs-existing-papers)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [System Architecture](#system-architecture)
- [Methods](#methods)
  - [1. Satellite Image Loading & Normalization](#1-satellite-image-loading--normalization)
  - [2. OpenCLIP Semantic Embedding](#2-openclip-semantic-embedding)
  - [3. Environmental Ontology Design](#3-environmental-ontology-design)
  - [4. Global Scene Semantic Scoring](#4-global-scene-semantic-scoring)
  - [5. NDVI Vegetation Analysis](#5-ndvi-vegetation-analysis)
  - [6. NDWI Water System Analysis](#6-ndwi-water-system-analysis)
  - [7. Shannon Entropy Analysis](#7-shannon-entropy-analysis)
  - [8. Sobel Edge Fragmentation](#8-sobel-edge-fragmentation)
  - [9. Patch-Level Semantic Drift Detection](#9-patch-level-semantic-drift-detection)
  - [10. Causal Event Classification](#10-causal-event-classification)
  - [11. Ecological State Vector Construction](#11-ecological-state-vector-construction)
  - [12. Graph-Based Temporal Modeling](#12-graph-based-temporal-modeling)
  - [13. Future Risk Projection](#13-future-risk-projection)
  - [14. Multi-Scene Earth Memory System](#14-multi-scene-earth-memory-system)
  - [15. Ontology Expansion & Top-K Semantics](#15-ontology-expansion--top-k-semantics)
- [Sample Results](#sample-results)
- [Installation](#installation)
- [Usage](#usage)
- [Dependencies](#dependencies)
- [Hardware](#hardware)
- [Limitations & Ethics](#limitations--ethics)
- [Future Work](#future-work)
- [References](#references)

---

## 🧭 Overview

This project asks a fundamental question in remote sensing and environmental AI:

> **Can a vision-language model detect, classify, and forecast environmental destruction from satellite imagery — without any supervised training on damage labels?**

Traditional change detection systems require:
- Labelled pairs of before/after satellite images
- Supervised training on specific destruction types (deforestation, flooding, mining)
- Domain-specific architectures for each ecological signal

This framework abandons all of that. Instead, it uses **OpenCLIP's pretrained semantic space** to score satellite images against natural language descriptions of ecological states — allowing zero-shot detection of deforestation, mining, drought, urban sprawl, and ecosystem collapse.

The system then fuses CLIP embeddings with **spectral indices** (NDVI, NDWI), **texture entropy**, **edge fragmentation**, and **transition vector arithmetic** to build a comprehensive multi-modal ecological state representation — and projects future risk by extrapolating the state transition vector.

### Sample Multi-Scene Results

| Scene | Semantic Shift | NDVI Change | Future Risk | Interpretation |
|-------|---------------|-------------|-------------|----------------|
| saclay_w | 0.0336 | **0.1769** | **0.1052** | probable ecological collapse |
| norcia | 0.0240 | 0.1546 | 0.0893 | moderate environmental transition |
| valencia | 0.0587 | 0.1059 | 0.0823 | moderate environmental transition |
| paris | 0.0636 | 0.0922 | 0.0779 | moderate environmental transition |
| pisa | 0.0617 | **0.1389** | — | high vegetation loss |
| hongkong | 0.0593 | 0.0636 | 0.0610 | moderate transition |
| abudhabi | 0.0369 | 0.0230 | 0.0313 | minor transition |
| lasvegas | 0.0228 | 0.0267 | 0.0243 | minor transition |

---

## 📚 Research Ideas Implemented

- **Zero-shot environmental change detection** from satellite imagery using vision-language models
- **Semantic drift quantification** between temporal satellite images via cosine distance in CLIP embedding space
- **Multi-class ecological ontology scoring** — simultaneously scoring each scene against 20+ semantic categories
- **NDVI-based vegetation collapse detection** from Sentinel-2 multispectral bands (B04/B08)
- **NDWI-based water system disturbance detection** from Sentinel-2 bands (B03/B08)
- **Shannon entropy change analysis** for scene complexity and texture disruption measurement
- **Sobel edge-based habitat fragmentation scoring** across temporal satellite pairs
- **Patch-level semantic drift localization** — 64×64 pixel grid scanning for local ecological anomalies
- **Causal event classification** combining semantic shift + NDVI + NDWI multi-signal thresholding
- **Multi-modal ecological state vector construction** fusing CLIP embeddings with spectral/entropy indices
- **Transition vector arithmetic** for computing direction and magnitude of ecological state change
- **Future ecological risk projection** by extrapolating the transition vector forward in state space
- **Ecological collapse probability estimation** from normalized transition strength
- **Graph-based temporal scene modeling** using NetworkX directed graphs (past→present→future)
- **Multi-scene Earth Memory System** storing and ranking 10+ scenes by composite risk score
- **KMeans ecological state clustering** for unsupervised scene grouping
- **PCA semantic drift visualization** in 2D embedding space
- **Weighted destruction scoring** with domain-specific class weights per ecological category
- **Seasonal confidence estimation** via semantic shift / NDVI ratio decomposition
- **Ecological stability scoring** from inverse combined signal magnitudes
- **Dynamic ontology expansion** with generated descriptive prompts beyond standard categories
- **Top-K ecological semantics extraction** per scene for narrative interpretation
- **Semantic fragmentation index** computed as product of semantic shift and entropy shift
- **Vegetation collapse heatmap generation** from absolute NDVI difference maps
- **Recovery index estimation** from vegetation restoration prompt similarity scores
- **Persistent collapse index** averaged over multiple destruction prompt categories

---

## 🏆 Novel Contributions vs Existing Papers

### vs. Traditional Change Detection (FC-EF, ChangeFormer, BIT)

- **No supervised training required** — existing methods require pixel-labelled change masks; this system requires zero annotation
- **Open-vocabulary destruction classification** — existing models detect binary change; this system classifies the *type* of ecological change (deforestation, mining, drought, urbanization) via natural language
- **No architecture fine-tuning** — existing SOTA methods (ChangeFormer, BIT) require extensive training on change detection datasets; OpenCLIP is used as-is
- **Semantic change vs. pixel change** — existing methods measure pixel intensity change; this measures *semantic meaning* change in vision-language embedding space

### vs. CLIP-Based Remote Sensing (RemoteCLIP, GeoRSCLIP, SkyCLIP)

- **Temporal contrastive reasoning** — existing CLIP remote sensing models score single images; this system computes *before/after semantic drift* as a temporal signal
- **Multi-modal fusion with spectral indices** — existing CLIP RS models use RGB only; this fuses CLIP embeddings with NDVI, NDWI, Shannon entropy, and edge fragmentation into a unified ecological state vector
- **Ecological state vector transition arithmetic** — computes a direction vector in joint embedding+spectral space and extrapolates it forward as future risk prediction
- **Patch-level zero-shot localization** — no existing CLIP RS paper applies patch-wise temporal semantic comparison for local anomaly detection without training
- **Causal event rule system** combining vision-language similarity with spectral thresholds for interpretable event classification

### vs. Vegetation Index Methods (NDVI, EVI, LAI monitoring)

- **Semantic grounding of spectral signals** — NDVI alone cannot distinguish *why* vegetation changed; this system provides semantic labels (deforestation vs. drought vs. agricultural harvest)
- **Composite risk scoring** integrating spectral + semantic + texture signals into a single ecological risk index
- **Future state projection** — standard NDVI monitoring is retrospective; this system projects future ecological state using transition vector extrapolation
- **Language-conditioned anomaly detection** — standard spectral methods use fixed thresholds; this uses natural language to define what constitutes "destruction" dynamically

### vs. Graph-Based Change Detection

- **Semantic weight on graph edges** — existing graph-based change detection (e.g., GCN on object graphs) uses geometric features; this uses CLIP cosine distance and transition vector magnitude as edge weights
- **Multi-hop temporal graph forecasting** — past→present→future graph structure with estimated future node position via state extrapolation
- **Collapse probability from graph edge weights** — novel encoding of irreversibility through transition strength normalization

### Entirely Novel Components

- **Ecological ontology expansion** — dynamically generates new semantic categories beyond standard destruction classes, extending the vocabulary with domain-specific descriptors
- **Weighted irreversible collapse scoring** — each destruction class assigned domain expert weights (destroyed ecosystem=1.2, illegal mining=1.0, pollution=1.1) for severity-adjusted scoring
- **Semantic fragmentation index** — product of cosine semantic drift and Shannon entropy shift as a compound landscape disruption metric
- **Recovery vs. collapse index comparison** — simultaneously tracking ecosystem recovery potential vs. persistent collapse probability
- **Earth Memory multi-scene risk ranking** — persistent longitudinal memory across 10+ scenes with risk-sorted global priority list
- **Future Earth Risk extrapolation** — linear prediction of future ecological state by applying 50% of transition vector, yielding a projected risk score
- **Collapse probability estimation** — normalized future risk as probability of irreversible collapse

---

## 📁 Project Structure

```
zero-shot-environmental-detector/
│
├── ZERO-SHOT ENVIRONMENTAL DESTRUCTION DETECTOR.ipynb
│
├── images/
│   └── Onera Satellite Change Detection dataset - Images/
│       ├── abudhabi/
│       │   ├── imgs_1_rect/      # Pre-change Sentinel-2 bands (B01–B12, B8A)
│       │   └── imgs_2_rect/      # Post-change Sentinel-2 bands
│       ├── aguasclaras/
│       ├── beihai/
│       ├── beirut/
│       ├── bercy/
│       ├── bordeaux/
│       ├── brasilia/
│       ├── chongqing/
│       ├── ...                   # 26 global scenes total
│       └── valencia/
│
└── (no saved models — fully zero-shot inference)
```

---

## 📦 Dataset

**Source:** [Kaggle — ONERA Satellite Change Detection Dataset (soumikrakshit)](https://www.kaggle.com/datasets/soumikrakshit/onera-satellite-change-detection-dataset)

| Info | Value |
|------|-------|
| Satellite | Sentinel-2 (ESA) |
| Total scenes | **26 global locations** |
| Image pairs | Before (`imgs_1_rect`) + After (`imgs_2_rect`) per scene |
| Spectral bands | **13 bands** per image (B01–B12, B8A) |
| Spatial resolution | 10–60m per pixel (band-dependent) |
| Image size | ~458×476 pixels (varies by scene) |
| Archive size | ~504 MB |
| License | Unknown |

### Available Scenes

```
abudhabi · aguasclaras · beihai · beirut · bercy · bordeaux
brasilia · chongqing · cupertino · dubai · hongkong · istanbul
lasvegas · milano · montpellier · mumbai · nantes · norcia
paris · pisa · rennes · rio · saclay_w · shanghai · valencia
```

### Sentinel-2 Band Mapping

| Band | Wavelength | Description | Used For |
|------|-----------|-------------|---------|
| B02 | 490 nm | Blue | RGB visualization |
| B03 | 560 nm | Green | RGB visualization, NDWI |
| B04 | 665 nm | Red | RGB visualization, NDVI |
| B08 | 842 nm | Near-Infrared (NIR) | NDVI, NDWI |
| B8A | 865 nm | Narrow NIR | Additional vegetation |
| B11 | 1610 nm | SWIR-1 | Moisture analysis |
| B12 | 2190 nm | SWIR-2 | Burn detection |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│              SENTINEL-2 MULTI-TEMPORAL IMAGE PAIR                   │
│         Before (imgs_1_rect)    |    After (imgs_2_rect)            │
│         13 bands (.tif files)   |    13 bands (.tif files)          │
└──────────────────┬──────────────┴──────────────────┬───────────────┘
                   │                                  │
       ┌───────────┴────────────┐        ┌────────────┴──────────────┐
       │   RGB Composite        │        │   RGB Composite           │
       │   B04/B03/B02          │        │   B04/B03/B02             │
       │   + Percentile Norm    │        │   + Percentile Norm        │
       └─────────┬──────────────┘        └──────────┬────────────────┘
                 │                                   │
    ┌────────────┴────────────────────────┬──────────┴──────────────┐
    │         OpenCLIP ViT-L/14           │   Spectral Indices       │
    │         laion2b_s32b_b82k           │   NDVI = (NIR-R)/(NIR+R) │
    │         [1024-dim embeddings]       │   NDWI = (G-NIR)/(G+NIR) │
    └──────────────┬──────────────────────┴──────────┬──────────────┘
                   │                                  │
    ┌──────────────┴──────────────────────────────────┴──────────────┐
    │              Ecological State Vector Construction                │
    │   [CLIP_1024 | NDVI_mean | NDWI_mean | Shannon_entropy]        │
    └──────────────────────────┬──────────────────────────────────────┘
                               │
    ┌──────────────────────────┴──────────────────────────────────────┐
    │                  Multi-Signal Analysis                          │
    │                                                                  │
    │  Semantic Drift  │  NDVI Collapse  │  Fragmentation  │ Entropy  │
    │  cosine(B,A)     │  |NDVI_A-NDVI_B│  Sobel edges    │ Shannon  │
    │                  │                │                  │          │
    └──────────────────┴───────────────┬──────────────────┴──────────┘
                                       │
    ┌──────────────────────────────────┴──────────────────────────────┐
    │              Transition Vector & Risk Projection                 │
    │   T = eco_after - eco_before                                    │
    │   future = eco_after + 0.5 × T                                  │
    │   risk = 0.5×semantic + 0.5×ndvi                                │
    └──────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Methods

### 1. Satellite Image Loading & Normalization

Sentinel-2 bands are loaded individually using `rasterio` and composited into RGB:

```python
import rasterio

def load_rgb(band_paths):
    band_map = {}
    for p in band_paths:
        fname = os.path.basename(p)
        if "B04" in fname: band_map["R"] = p   # Red
        elif "B03" in fname: band_map["G"] = p  # Green
        elif "B02" in fname: band_map["B"] = p  # Blue

    red   = rasterio.open(band_map["R"]).read(1)
    green = rasterio.open(band_map["G"]).read(1)
    blue  = rasterio.open(band_map["B"]).read(1)

    return np.stack([red, green, blue], axis=-1)

def normalize_satellite(img):
    img = img.astype(np.float32)
    p2  = np.percentile(img, 2)
    p98 = np.percentile(img, 98)
    return np.clip((img - p2) / (p98 - p2 + 1e-8), 0, 1)
```

**Why percentile normalization (p2/p98)?**
Sentinel-2 raw values are 16-bit integers with atmospheric noise at extremes. Stretching to the 2nd–98th percentile removes outliers while preserving the contrast of ecologically meaningful features.

---

### 2. OpenCLIP Semantic Embedding

Two model variants are used progressively:

```python
import open_clip

# Phase 1: ViT-B/32 (fast, exploratory)
model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='laion2b_s34b_b79k'
)

# Phase 2: ViT-L/14 (high quality, final analysis)
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="laion2b_s32b_b82k"
)
tokenizer = open_clip.get_tokenizer("ViT-L-14")

def encode_image(img):
    img = (img * 255).astype(np.uint8)
    pil = Image.fromarray(img)
    x   = preprocess(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(x)
        feat /= feat.norm(dim=-1, keepdim=True)   # L2 normalize
    return feat.cpu().numpy()[0]
```

**Why LAION-2B pretrained weights?**
LAION-2B contains ~2 billion diverse image-text pairs including aerial/satellite imagery, nature photography, environmental news images, and geographic content — giving the model strong priors for ecological semantic reasoning.

---

### 3. Environmental Ontology Design

The semantic vocabulary is organized into ecological categories:

```python
prompts = [
    # Healthy ecosystem
    "healthy forest",       "stable ecosystem",
    "healthy agriculture",  "dense vegetation",
    "healthy river",

    # Urbanization pressure
    "urban expansion",      "road construction",
    "industrial construction", "city growth",

    # Active destruction
    "deforestation",        "illegal mining",
    "burned land",          "destroyed ecosystem",
    "polluted environment", "environmental collapse",

    # Climate stress
    "drought affected land", "desertification",
    "heat damaged vegetation",

    # Recovery signals
    "ecosystem recovery",   "vegetation restoration"
]
```

**Extended ontology with generated descriptors (20 total):**

```python
generated_prompts = [
    "urban ecological pressure",
    "collapsed biodiversity region",
    "fragmented vegetation corridor",
    "industrial ecological scar"
]
```

```python
# Encode all text prompts
with torch.no_grad():
    text_tokens   = tokenizer(prompts).to(device)
    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)
```

---

### 4. Global Scene Semantic Scoring

```python
from sklearn.metrics.pairwise import cosine_similarity

before_sim = cosine_similarity([before_feat], text_features.cpu().numpy())[0]
after_sim  = cosine_similarity([after_feat],  text_features.cpu().numpy())[0]

# Top-K semantics for after image
top_indices = np.argsort(after_sim)[::-1][:5]
```

**Sample output:**
```
Top Ecological Semantics:
urban expansion            → 0.2323
urban ecological pressure  → 0.2070
collapsed biodiversity region → 0.1989
fragmented vegetation corridor → 0.1772
industrial ecological scar → 0.1742
```

**Semantic shift (before → after):**
```python
semantic_shift = 1 - cosine_similarity([before_feat], [after_feat])[0][0]
# Range: 0 (identical) → 2 (opposite)
```

---

### 5. NDVI Vegetation Analysis

```python
def compute_ndvi(band_paths):
    red_path, nir_path = None, None
    for p in band_paths:
        if "B04" in p: red_path = p
        elif "B08" in p: nir_path = p

    red = rasterio.open(red_path).read(1).astype(np.float32)
    nir = rasterio.open(nir_path).read(1).astype(np.float32)

    return (nir - red) / (nir + red + 1e-8)
```

**NDVI interpretation:**
```
NDVI > 0.6  → Dense healthy vegetation (forests, crops)
0.2–0.6     → Moderate vegetation (grasslands, sparse forest)
0.0–0.2     → Bare soil / sparse grass
< 0.0       → Water / built-up areas / bare rock

ndvi_change = mean(|NDVI_after - NDVI_before|)
```

**Sample results:**
```
saclay_w:    NDVI Change = 0.1769 (high — probable vegetation loss)
norcia:      NDVI Change = 0.1546
pisa:        NDVI Change = 0.1389
valencia:    NDVI Change = 0.1059
NDVI Collapse (single scene): 0.1059
```

---

### 6. NDWI Water System Analysis

```python
def compute_ndwi(band_paths):
    for p in band_paths:
        if "B03" in p: green_path = p
        elif "B08" in p: nir_path = p

    green = rasterio.open(green_path).read(1).astype(np.float32)
    nir   = rasterio.open(nir_path).read(1).astype(np.float32)

    return (green - nir) / (green + nir + 1e-8)

water_collapse = mean(|NDWI_after - NDWI_before|)
# Sample: Water Collapse = 0.1006
```

**NDWI > 0 indicates open water presence; negative values indicate vegetation/soil.** Changes in NDWI signal river drainage, lake drying, wetland destruction, or irrigation expansion.

---

### 7. Shannon Entropy Analysis

```python
from skimage.measure import shannon_entropy

before_entropy = shannon_entropy(before_vis)   # = 10.316
after_entropy  = shannon_entropy(after_vis)    # = 10.100

entropy_shift = abs(after_entropy - before_entropy)
# Sample: Entropy Shift = 0.2843
```

**Ecological interpretation:**
- High entropy → Complex scene with diverse textures (healthy mixed ecosystem)
- Low entropy → Uniform texture (monoculture, bare soil, burned land)
- Decreasing entropy over time → ecosystem homogenization (destruction / urbanization)

---

### 8. Sobel Edge Fragmentation

```python
from skimage.filters import sobel

edges_before = sobel(before_vis.mean(axis=-1))
edges_after  = sobel(after_vis.mean(axis=-1))

fragmentation = mean(|edges_after - edges_before|)
# Sample: Fragmentation = 0.0477–0.0554
```

Increasing edge intensity over time signals habitat fragmentation — roads cutting through forests, urban expansion creating hard boundaries, or industrial developments creating sharp artificial edges.

---

### 9. Patch-Level Semantic Drift Detection

Local ecological anomalies are detected by comparing 64×64 pixel patch embeddings between the two temporal images:

```python
PATCH = 64

def patchify(img):
    patches = []
    H, W, _ = img.shape
    for y in range(0, H-PATCH, PATCH):
        for x in range(0, W-PATCH, PATCH):
            patches.append((x, y, img[y:y+PATCH, x:x+PATCH]))
    return patches

for (x1,y1,p1), (_,_,p2) in zip(patches_before, patches_after):
    f1 = encode_image(p1)
    f2 = encode_image(p2)
    drift = 1 - cosine_similarity([f1], [f2])[0][0]
    if drift > 0.20:
        local_events.append((x1, y1, drift))
```

High-drift patches (drift > 0.20) are outlined in red on the post-change image, providing **spatial localization** of environmental change without any trained detector.

---

### 10. Causal Event Classification

A rule-based causal system combines multiple signals:

```python
if semantic_shift > 0.10 and ndvi_change > 0.08:
    event = "probable ecological destruction"
elif semantic_shift > 0.10 and ndvi_change < 0.03:
    event = "probable urban expansion"
elif ndvi_change > 0.12:
    event = "vegetation collapse"
elif ndwi_change > 0.10:
    event = "water system disturbance"
else:
    event = "minor environmental transition"
```

**Seasonal confidence decomposition:**
```python
seasonal_confidence = semantic_shift / (ndvi_change + 1e-8)
# High ratio → semantic change not explained by vegetation → urban/human cause
# Low ratio  → NDVI dominates → likely seasonal/ecological change
```

**Ecological stability score:**
```python
stability = 1 / (semantic_shift + ndvi_change + ndwi_change + 1e-8)
# Higher value → more stable ecosystem
```

---

### 11. Ecological State Vector Construction

A **hybrid state representation** fusing semantic and spectral signals:

```python
eco_vector_before = np.concatenate([
    before_feat,          # 1024-dim CLIP embedding
    [before_ndvi.mean(),  # 1 scalar: vegetation density
     before_ndwi.mean(),  # 1 scalar: water presence
     before_entropy]      # 1 scalar: scene complexity
])  # Total: 1027-dim

eco_vector_after = np.concatenate([after_feat, [after_ndvi.mean(), after_ndwi.mean(), after_entropy]])

eco_distance = np.linalg.norm(eco_vector_after - eco_vector_before)
# Sample: Ecological Collapse Distance = 0.3054
```

---

### 12. Graph-Based Temporal Modeling

```python
import networkx as nx

G = nx.DiGraph()

G.add_node("past")
G.add_node("present")
G.add_node("future")

# Past → Present edge: actual measured transition
transition_vector   = eco_state_after - eco_state_before
transition_strength = np.linalg.norm(transition_vector)
G.add_edge("past", "present", weight=transition_strength)

# Present → Future edge: projected transition (50% extrapolation)
future_state = eco_state_after + transition_vector * 0.5
future_weight = np.linalg.norm(future_state - eco_state_before)
G.add_edge("present", "future", weight=future_weight)

# Sample graph:
# ('past', 'present', {'weight': 0.2498})
# ('present', 'future', {'weight': 0.3747})
```

---

### 13. Future Risk Projection

```python
# Composite future risk (semantic + vegetation weighted)
future_risk = semantic_shift * 0.4 + ndvi_change * 0.4 + ndwi_change * 0.2

# Ecological collapse probability
collapse_probability = transition_strength / (transition_strength + 1 + 1e-8)
# Sample: Collapse Probability = 0.5926
```

**Recovery vs. collapse comparison:**
```python
recovery_score = sum(after_sim[prompts.index(c)] for c in recovery_prompts)
# Sample: Recovery Index = 0.1890

collapse_index = mean(after_sim[prompts.index(c)] for c in collapse_prompts)
# Sample: Persistent Collapse = 0.1000
```

---

### 14. Multi-Scene Earth Memory System

```python
earth_memory = []

for scene in all_scenes:
    # ... process scene ...
    risk = 0.5 * semantic_shift + 0.5 * ndvi_change
    earth_memory.append({
        "scene": scene_name,
        "semantic_shift": float(semantic_shift),
        "ndvi_change": float(ndvi_change),
        "risk": float(risk)
    })

# Rank by risk
high_risk = sorted(earth_memory, key=lambda x: x["risk"], reverse=True)
```

**Highest risk scenes (sorted):**
```
1. saclay_w      → risk=0.1052  (probable ecological collapse)
2. norcia        → risk=0.0893  (moderate transition)
3. valencia      → risk=0.0823  (moderate transition)
4. paris         → risk=0.0779  (moderate transition)
5. montpellier   → risk=0.0532  (moderate transition)
```

---

### 15. Ontology Expansion & Top-K Semantics

```python
# Standard base prompts + dynamically generated descriptors
base_prompts = ["healthy forest", "urban expansion", "deforestation", ...]
generated_prompts = [
    "urban ecological pressure",
    "collapsed biodiversity region",
    "fragmented vegetation corridor",
    "industrial ecological scar"
]
prompts = base_prompts + generated_prompts   # Ontology size: 20

# Semantic fragmentation
fragmentation_index = semantic_shift * entropy_shift
# = 0.0020 (compound signal of spatial and semantic disruption)
```

---

## 📊 Sample Results

### Semantic Shift Across Global Scenes

```
Scene         Semantic Shift   NDVI Change   Future Risk
-----------   --------------   -----------   -----------
saclay_w      0.0336           0.1769        0.1052  ← HIGHEST RISK
norcia        0.0240           0.1546        0.0893
valencia      0.0587           0.1059        0.0823
paris         0.0636           0.0922        0.0779
montpellier   0.0372           0.0655        0.0484
hongkong      0.0593           0.0636        0.0610
cupertino     0.0293           0.0702        0.0457
abudhabi      0.0369           0.0230        0.0313
lasvegas      0.0228           0.0267        0.0243
```

### Single Scene Deep Analysis (Valencia)

```
Before dominant semantic: urban expansion
After dominant semantic:  urban expansion
Collapse Score:           0.0964
Before Entropy:           10.316
After Entropy:            10.100
Entropy Shift:            0.284
NDVI Collapse:            0.1059
Water Collapse:           0.1006
Fragmentation:            0.0477
Transition Magnitude:     0.4530
Future Earth Risk:        0.3747
Causal Event:             vegetation collapse
Seasonal Confidence:      0.4439
Ecological Stability:     3.3200
```

### Top Ecological Semantics (Urban Scene)

```
1. urban expansion            → 0.2323
2. urban ecological pressure  → 0.2070
3. collapsed biodiversity region → 0.1989
4. fragmented vegetation corridor → 0.1772
5. industrial ecological scar → 0.1742
```

---

## 🚀 Installation

### 1. Setup Google Colab (GPU Runtime)

Runtime → Change runtime type → **T4 GPU**.

### 2. Install Dependencies

```bash
pip install rasterio timm transformers open_clip_torch scikit-image einops kagglehub
```

### 3. Setup Kaggle API

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 4. Download Dataset

```bash
kaggle datasets download -d soumikrakshit/onera-satellite-change-detection-dataset
unzip -q onera-satellite-change-detection-dataset.zip
```

### 5. Load Model

```python
import open_clip
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14",
    pretrained="laion2b_s32b_b82k"
)
tokenizer = open_clip.get_tokenizer("ViT-L-14")
model = model.to(device).eval()
```

---

## 💻 Usage

### Quick Scene Analysis

```python
import glob, random, rasterio
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

DATASET_ROOT = "/content/images/Onera Satellite Change Detection dataset - Images"
all_scenes   = sorted(glob.glob(DATASET_ROOT + "/*"))

scene_path   = random.choice(all_scenes)
before_bands = sorted(glob.glob(scene_path + "/imgs_1_rect/*.tif"))
after_bands  = sorted(glob.glob(scene_path + "/imgs_2_rect/*.tif"))

before = load_rgb(before_bands)
after  = load_rgb(after_bands)

before_vis = normalize_satellite(before)
after_vis  = normalize_satellite(after)

before_feat = encode_image(before_vis)
after_feat  = encode_image(after_vis)

semantic_shift = 1 - cosine_similarity([before_feat], [after_feat])[0][0]

before_ndvi    = compute_ndvi(before_bands)
after_ndvi     = compute_ndvi(after_bands)
ndvi_change    = np.mean(np.abs(after_ndvi - before_ndvi))

risk = 0.5 * semantic_shift + 0.5 * ndvi_change
print(f"Scene: {scene_path.split('/')[-1]}")
print(f"Semantic Shift: {semantic_shift:.4f}")
print(f"NDVI Change:    {ndvi_change:.4f}")
print(f"Future Risk:    {risk:.4f}")
```

### Multi-Scene Earth Memory Scan

```python
earth_memory = []
for scene_path in all_scenes:
    before_bands = sorted(glob.glob(scene_path + "/imgs_1_rect/*.tif"))
    after_bands  = sorted(glob.glob(scene_path + "/imgs_2_rect/*.tif"))
    before = load_rgb(before_bands)
    after  = load_rgb(after_bands)
    if before is None or after is None: continue

    bf = encode_image(normalize_satellite(before))
    af = encode_image(normalize_satellite(after))
    shift = 1 - cosine_similarity([bf], [af])[0][0]
    ndvi  = np.mean(np.abs(compute_ndvi(after_bands) - compute_ndvi(before_bands)))
    earth_memory.append({"scene": scene_path.split("/")[-1],
                         "risk": 0.5*shift + 0.5*ndvi})

for item in sorted(earth_memory, key=lambda x: x["risk"], reverse=True)[:5]:
    print(item)
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `torch` + `torchvision` | Deep learning backend |
| `open_clip_torch` | OpenCLIP ViT-B/32 and ViT-L/14 models (LAION pretrained) |
| `ftfy` | Unicode text fixing (required by open_clip) |
| `rasterio` | GeoTIFF satellite band loading |
| `transformers` | HuggingFace model utilities |
| `timm` | Image model utilities |
| `scikit-image` | `shannon_entropy`, `sobel` edge detection |
| `scikit-learn` | `cosine_similarity`, `PCA`, `KMeans` |
| `einops` | Tensor operations for transformer models |
| `networkx` | Directed graph temporal modeling |
| `opencv-python` | Patch rectangle visualization |
| `numpy` | Numerical array operations |
| `matplotlib` | Heatmaps, charts, RGB visualization |
| `Pillow` | Image format conversion for CLIP preprocessing |
| `kagglehub` | Dataset download |

```bash
pip install rasterio timm transformers open_clip_torch scikit-image einops kagglehub networkx opencv-python
```

---

## 🖥️ Hardware

| Component | Specification |
|-----------|--------------|
| **GPU** | NVIDIA Tesla T4 (~15 GB VRAM) |
| **CUDA** | 12.8 |
| **PyTorch** | 2.10.0+cu128 |
| **OpenCLIP** | 3.3.0 |
| **Model (ViT-L/14)** | ~880 MB VRAM |

### Inference Times

| Operation | Time |
|-----------|------|
| Model loading (ViT-L/14) | ~20s |
| Single scene encode | ~0.5s |
| Patch-level scan (64px grid, ~100 patches) | ~16–22s |
| NDVI/NDWI computation | <1s |
| Full single scene analysis | ~25s |
| 10-scene Earth Memory scan | ~2 min |

---

## ⚠️ Limitations & Ethics

### Technical Limitations

| Issue | Description |
|-------|-------------|
| **No pixel-level ground truth comparison** | Results are not validated against annotated change masks |
| **CLIP not trained on satellite imagery** | LAION-2B has limited satellite coverage; semantic scores reflect general visual concepts |
| **Small semantic differences** | Most cosine similarity scores differ by <0.05 — near statistical noise |
| **RGB composite only for CLIP** | 10 additional Sentinel-2 bands (IR, SWIR, etc.) unused by the vision encoder |
| **No temporal metadata** | Season, year, and acquisition date not factored into analysis |
| **Random scene selection** | Multi-scene experiments use random sampling — results vary per run |

### Ethical Considerations

- Results should not be used for official environmental damage assessment without validation
- Semantic labels (e.g., "illegal mining") are probabilistic text similarity scores, not legal determinations
- Cultural and geographic biases in CLIP pretraining may systematically mischaracterize certain regions

---

## 🔮 Future Work

- [ ] Validate against ONERA's provided change detection GT masks using IoU/F1
- [ ] Replace RGB composite with all 13 bands using a multi-spectral CLIP adapter (HyperCLIP, SatCLIP)
- [ ] Integrate **GeoSAM** for zero-shot segmentation of detected destruction zones
- [ ] Add temporal metadata (acquisition date, season) for seasonal adjustment
- [ ] Expand to video-like multi-temporal sequences (3+ time points) for trend analysis
- [ ] Deploy as a **Gradio/Streamlit web application** for real-time satellite monitoring
- [ ] Integrate with **Google Earth Engine** API for fresh Sentinel-2 data retrieval
- [ ] Add **deforestation alert system** with Telegram/email notifications for high-risk scenes
- [ ] Benchmark against supervised methods (ChangeFormer, BIT) for quantitative comparison

---

## 📖 References

- **OpenCLIP:** Cherti et al. (2023) — *Reproducible Scaling Laws for Contrastive Language-Image Learning* (CVPR 2023)
- **CLIP:** Radford et al. (2021) — *Learning Transferable Visual Models From Natural Language Supervision* (ICML 2021)
- **LAION-5B:** Schuhmann et al. (2022) — *LAION-5B: An open large-scale dataset for training next generation image-text models* (NeurIPS 2022)
- **ONERA Dataset:** Daudt et al. (2018) — *Fully Convolutional Siamese Networks for Change Detection* (ICIP 2018)
- **Sentinel-2:** ESA (2015) — *Sentinel-2 User Handbook*
- **NDVI:** Rouse et al. (1974) — *Monitoring vegetation systems in the Great Plains with ERTS*
- **NDWI:** McFeeters (1996) — *The use of the NDWI in the delineation of open water features*
- **ChangeFormer:** Bandara & Patel (2022) — *A Transformer-Based Siamese Network for Change Detection* (IGARSS 2022)
- **BIT:** Chen et al. (2021) — *Remote Sensing Image Change Detection with Transformers* (TGRS 2021)
- **RemoteCLIP:** Liu et al. (2023) — *RemoteCLIP: A Vision Language Foundation Model for Remote Sensing*
- **Shannon Entropy:** Shannon (1948) — *A Mathematical Theory of Communication*
- **Rasterio:** Gillies et al. — [rasterio.readthedocs.io](https://rasterio.readthedocs.io)
- **NetworkX:** Hagberg et al. (2008) — *Exploring network structure, dynamics, and function using NetworkX*

---

## 📄 License

**Dataset (ONERA):** License unknown — for research use only  
**OpenCLIP weights (LAION):** MIT License  
**Code:** MIT License

---

<p align="center">
  Made with ❤️ for Environmental AI Research | OpenCLIP + Sentinel-2 + Google Colab<br>
  <i>"Watching the Earth change — one semantic embedding at a time"</i><br>
  <b>Zero-Shot · No Labels · No Fine-tuning · 26 Global Scenes</b>
</p>