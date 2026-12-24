# DNA-CBIR: DNA Translation Inspired Content-Based Image Retrieval

A Flask web application implementing Content-Based Image Retrieval (CBIR) using DNA-inspired encoding, codon-group histograms, and CNN classification over amplified DNA planes.

## Features

- **Model I (`InstanceBasedCBIR`)**: Encodes RGB pixel MSBs into alternating DNA codon trees (`T` / `T'`), groups codons, builds binned histograms, and retrieves similar images using Euclidean, Cosine, Chi-Square, or weighted similarity.
- **Model II (`ClassBasedCBIR`)**: Translates DNA planes into amplified numeric arrays (`(H, 3W, C)`) and feeds them into pretrained CNN backbones (`ResNet50`, `VGG16`, `VGG19`, `InceptionV3`) for class prediction and within-class retrieval.
- **DNA Feature Analysis**: Inspects channel encoding statistics, feature lengths, GC content, and sample nucleotide sequences.
- **Metric Comparison**: Compares retrieval rankings across similarity metrics side by side.
- **Dataset & Model Utilities**: Includes helpers for synthetic demo datasets, dataset organization, and standalone Model II training.

## Project Structure

- `app.py` — Flask server for Model I (instance-based retrieval)
- `app2.py` — Flask server with both Model I and Model II endpoints (auto-loads saved `.h5` models in `models/`)
- `dna_encoding.py` — `DNAEncoder`, `DNATranslator`, and `SimilarityMatcher`
- `cbir_models.py` — `InstanceBasedCBIR`, `ClassBasedCBIR`, and retrieval metrics
- `dataset_manager.py` / `setup_datasets.py` — Dataset setup and preprocessing helpers
- `train_model2.py` — Standalone Model II training CLI
- `templates/` & `static/` — Web frontend assets
- `simple_test.py` / `test_system.py` — Basic smoke test scripts

## Getting Started

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Generate Demo Dataset

```bash
python setup_datasets.py --demo
```

### Run the Web App

Model I only:
```bash
python app.py
```

Model I + Model II (loads trained models from `models/`):
```bash
python app2.py
```

Open `http://127.0.0.1:5000` in your browser.
