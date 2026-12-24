# DNA-CBIR

**DNA Translation Inspired Content-Based Image Retrieval** — a Flask web application and Python toolkit that encodes image pixel intensities into DNA nucleotide sequences and retrieves visually similar images using either codon-group histograms (**Model I**) or CNN classification over amplified DNA planes (**Model II**).

---

## Architecture

```mermaid
flowchart LR
    A["Input Image (RGB)"] --> B["DNAEncoder<br/>3-bit MSB + Alternating Trees T / T'"]
    B --> C["DNA Planes<br/>(Nucleotide Sequences)"]

    C --> D["Model I: Instance-Based CBIR<br/>Codon Groups → 10-bin Histograms<br/>(480-d for RGB)"]
    D --> E["SimilarityMatcher<br/>Euclidean / Cosine / Chi-Square / Weighted"]
    E --> F["Top-K Ranked Images"]

    C --> G["DNATranslator<br/>A=0, G=1, C=2, T=3 × 85<br/>Reshaped to (H, 3W, C)"]
    G --> H["Model II: Class-Based CBIR<br/>ResNet50 / VGG16 / VGG19 / InceptionV3"]
    H --> I["Predicted Class +<br/>Within-Class L2 Retrieval"]
```

---

## Features

- **Model I — Instance-Based CBIR (`InstanceBasedCBIR`)**
  - Converts each channel into a DNA sequence using alternating 3-bit MSB encoding trees (`T` and `T'`).
  - Splits codon groups (`0–7`) into even/odd subsequences and computes normalized 10-bin histograms (160 features/channel, 480 features for RGB).
  - Ranks database images using **Euclidean**, **Cosine**, **Chi-Square**, or a **Weighted** combination (`0.3` Euclidean + `0.4` Cosine + `0.3` Chi-Square).
- **Model II — Class-Based CBIR (`ClassBasedCBIR`)**
  - Translates nucleotides to numeric values (`A=00→0`, `G=01→1`, `C=10→2`, `T=11→3`) and amplifies them by a factor of `85` (`0, 85, 170, 255`) into `(H, 3W, C)` arrays.
  - Supports frozen ImageNet backbones: `resnet50`, `vgg16`, `vgg19`, and `inception_v3`, with a custom dense head (`512 → 256 → softmax`).
  - Predicts the query class and ranks same-class images by L2 distance on penultimate-layer features.
- **DNA Feature Analysis**: Reports channel count, DNA length per channel, feature vector dimensions, GC content percentage, 40–60% GC constraint check, and a sample DNA sequence.
- **Metric Comparison**: Side-by-side comparison of top-K rankings across all four similarity metrics.
- **Web Interface**: Browser UI for uploading query images, managing the image database, analyzing DNA encodings, and comparing similarity metrics.
- **Dataset & Training Utilities**: Synthetic demo dataset generator, directory organizer, train/test splitter, and standalone CLI trainer for Model II.

---

## DNA Encoding Scheme

### Encoding Trees (3-bit MSB)

Even pixel indices (0-based) use Tree **`T`**; odd indices use Tree **`T'`**.

| 3-bit MSB | Tree `T` (odd 1-based pos.) | Tree `T'` (even 1-based pos.) | Codon Group |
| :---: | :---: | :---: | :---: |
| `000` | `ATA` | `GAG` | `0` |
| `001` | `AGT` | `GAC` | `1` |
| `010` | `ACA` | `GCG` | `2` |
| `011` | `ACG` | `GCC` | `3` |
| `100` | `TTA` | `CAG` | `4` |
| `101` | `TGT` | `CAC` | `5` |
| `110` | `TCA` | `CCG` | `6` |
| `111` | `TCG` | `CCC` | `7` |

### Nucleotide Translation (Model II)

| Nucleotide | Binary | Numeric | Amplified (`× 85`) |
| :---: | :---: | :---: | :---: |
| `A` | `00` | `0` | `0` |
| `G` | `01` | `1` | `85` |
| `C` | `10` | `2` | `170` |
| `T` | `11` | `3` | `255` |

---

## Project Structure

```text
dna_cbir/
├── app.py               # Flask app — Model I only (default Docker/gunicorn target)
├── app2.py              # Flask app — Model I + Model II (auto-loads models/model2_*.h5)
├── dna_encoding.py      # DNAEncoder, DNATranslator, SimilarityMatcher
├── cbir_models.py       # InstanceBasedCBIR, ClassBasedCBIR, compute_retrieval_metrics
├── dataset_manager.py   # Dataset downloading, synthetic generation, organization & splitting
├── setup_datasets.py    # CLI helper for demo/custom dataset setup
├── train_model2.py      # Standalone CLI script to train Model II CNNs
├── simple_test.py       # Core DNA encoding & retrieval smoke test (no TensorFlow needed)
├── test_system.py       # Full smoke test including InstanceBasedCBIR
├── templates/
│   └── index.html       # Web UI template
├── static/
│   ├── css/style.css    # Styling
│   └── js/script.js     # Frontend logic and API calls
├── Dockerfile           # Container image (Python 3.10, gunicorn on port 7860)
├── requirements.txt     # Python dependencies
├── runtime.txt          # Target Python version (3.11.0)
└── .python-version      # Python version pin (3.11.0)
```

---

## Quick Start

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/Athiya-Farhanaz/dna_cbir.git
cd dna_cbir

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

> **Note on versions:** `requirements.txt` pins `tensorflow==2.13.0` with an unpinned `numpy`. If installing with TensorFlow 2.13, install `numpy<2` to avoid ABI incompatibilities (e.g., `pip install "numpy<2"`).

### 2. Prepare a Dataset

Generate a synthetic 5-class demo dataset (`red`, `green`, `blue`, `yellow`, `purple`) and populate `database/`:

```bash
python setup_datasets.py --demo
```

Or organize and import a custom image directory:

```bash
python setup_datasets.py --custom /path/to/images
```

List supported benchmark dataset configs (`corel-1k`, `corel-5k`, `corel-10k`, `caltech-101`, `flowers-17`):

```bash
python setup_datasets.py --list
```

### 3. Run the Smoke Tests

Without TensorFlow dependency:

```bash
python simple_test.py
```

With full module checks:

```bash
python test_system.py
```

> **Note:** Both test scripts write sample PNG images into `database/`.

### 4. Start the Web Application

**Model I only** (listens on `PORT`, default `5000`):

```bash
python app.py
```

**Model I + Model II** (auto-loads any saved `models/model2_*.h5` model):

```bash
python app2.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Training Model II (CLI)

Train a class-based CNN model on a directory of class subfolders (`train/<class_name>/*.png`):

```bash
python train_model2.py \
  --train-dir datasets/demo_dataset_cbir/train \
  --architecture resnet50 \
  --epochs 10 \
  --batch-size 32 \
  --learning-rate 0.001 \
  --output-dir models
```

Available flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--train-dir` | `datasets/demo_dataset/train` | Path to class-organized training images |
| `--architecture` | `resnet50` | `resnet50`, `vgg16`, `vgg19`, or `inception_v3` |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size` | `32` | Training batch size |
| `--learning-rate` | `0.001` | RMSprop learning rate |
| `--output-dir` | `models` | Directory to save `.h5` weights and `_labels.pkl` |
| `--prepare-dataset` | `false` | Run `DatasetManager.prepare_for_cbir()` before training |
| `--dataset-source` | — | Source folder required when `--prepare-dataset` is set |

Trained models are saved to `models/model2_<architecture>.h5` and `models/model2_<architecture>.h5_labels.pkl` (ignored by git due to file size).

---

## API Reference

### Core Endpoints (`app.py` and `app2.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Render the web UI |
| `POST` | `/api/upload` | Upload a query image (`multipart/form-data`, field `file`) |
| `POST` | `/api/search` | Search similar images (`query_file`, `model_type`, `k`, `use_multi_scale`, `similarity_metric`) |
| `POST` | `/api/analyze` | Extract DNA stats, GC content, and sample sequence (`filename`) |
| `POST` | `/api/compare-metrics` | Compare top-K results across all 4 metrics (`query_file`, `k`) |
| `POST` | `/api/database/upload` | Upload multiple images to `database/` (field `files[]`) |
| `GET` | `/api/database/list` | List all database images |
| `GET` | `/uploads/<filename>` | Serve an uploaded query image |
| `GET` | `/database/<filename>` | Serve a database image |

### Model II Endpoints (`app2.py` only)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/model2/status` | Check whether Model II is loaded and list `models/model2_*.h5` |
| `POST` | `/api/model2/prepare-dataset` | Organize & split a source directory for Model II training |
| `POST` | `/api/model2/train` | Train a Model II CNN and save it under `models/` |
| `POST` | `/api/model2/load` | Load a saved Model II `.h5` model (`model_path`, `architecture`) |
| `POST` | `/api/model2/predict` | Predict the class and confidence for an uploaded image (`filename`) |
| `POST` | `/api/model2/search` | Perform class-filtered deep-feature retrieval (`query_file`, `k`) |

---

## Docker

Build and run the containerized server (serves `app:app` on port `7860`):

```bash
docker build -t dna-cbir .
docker run -p 7860:7860 dna-cbir
```

---

## Known Limitations

- **Multi-scale MSB toggle**: `extract_multi_scale_features()` currently passes through the default 3-bit lookup tables, so multi-scale `[3, 4, 5]` concatenates three identical 3-bit feature vectors.
- **No feature caching**: Model I re-encodes the `database/` folder on each search request (`/api/compare-metrics` builds it once per metric).
- **Windows case-insensitive globbing**: `DatasetManager` globs both lowercase and uppercase extensions, which can duplicate files during train/test splitting on Windows.
- **Security hardening**: Intended for local/research use only — `app2.py` defaults to `debug=True` on `0.0.0.0`, Model II endpoints accept filesystem paths and unpickle `_labels.pkl`, and upload/database endpoints have no authentication.
- **Model II UI tab**: The `#model2-tab` panel exists in `templates/index.html`, though its navigation tab button is currently omitted; `app.py` does not register `/api/model2/*` routes.

---

## License

No license file is currently included in this repository. Add a `LICENSE` file if you plan to distribute or accept contributions.
