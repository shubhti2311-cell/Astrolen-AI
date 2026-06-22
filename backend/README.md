# AstroLens AI 🌌📡 - ISRO National Hackathon Backend Core
> **AI-Powered Exoplanet Discovery Pipeline from Space-Telescope Light Curves (TESS & Kepler)**

AstroLens AI is a production-style, beginner-friendly FastAPI backend designed to process raw space-telescope photometric data, apply advanced denoising filters, isolate periodic eclipses via Box Least Squares (BLS), and categorize signals using a deep convolutional neural network (1D-CNN) with Bayesian uncertainty scoring.

---

## 📂 Project Directory Architecture

This backend follows standard modular API patterns:

```text
backend/
├── api/                    # Route controllers and endpoints
│   └── routes/
├── config/                 # Pydantic global system configurations
│   └── config.py
├── datasets/               # Simulated astronomical target catalog curves
│   └── demo/
├── ml_models/              # Serialized neural weights (H5 configs)
├── models/                 # Database schema models (SQLAlchemy / ready for PostgreSQL)
├── schemas/                # Pydantic validation schemas
│   └── schemas.py
├── services/               # Modularized scientific pipelines
│   ├── dataset_service/    # Lightkurve MAST wrappers & CSV decoders
│   ├── preprocessing_service/ # Savitzky-Golay & Haar Wavelet Filters
│   ├── transit_service/    # Box Least Squares Periodograms
│   ├── classification_service/ # TensorFlow 1D-CNN categorization
│   ├── parameter_service/  # Batman orbits + Emcee MCMC Bayesian fitters
│   ├── confidence_service/ # Monte Carlo (MC) Dropout uncertainty spreads
│   └── visualization_service/ # Matplotlib PNG base64 plot renders
├── tests/                  # Pipeline integration testing units
├── main.py                 # FastAPI Web Server entry point
└── requirements.txt        # System requirements
```

---

## 🛠️ Step-by-Step Installation Guides

Follow these simple guidelines to boot the backend locally during hackathon judging:

### 1. Prerequisite Installations
Ensure you have Python 3.9+ installed.

### 2. Configure Virtual Environment (Highly Recommended)
```bash
# Form a separate container virtual environment
python -m venv venv

# Activate on MacOS/Linux
source venv/bin/activate

# Activate on Windows CMD
venv\Scripts\activate
```

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Boot FastAPI Server
Launch Uvicorn to run the live reload interface:
```bash
python main.py
```
API endpoints are exposed instantly at `http://localhost:8000`. You can test every route interactively via Swagger UI docs at `http://localhost:8000/docs`.

---

## 🛰️ Modular Services Decoded (Beginner's Guide)

### 1. Dataset Service (`services/dataset_service/`)
Uses the standard NASA-backed `lightkurve` library. Searches Kepler and TESS catalogs by target identifiers (like TESS Input Catalog Number `TIC 307210830`). It pulls flux measurements and handles missing values.

### 2. Preprocessing Service (`services/preprocessing_service/`)
Applies **Savitzky-Golay Filtering** to establish smooth trendlines without flattening real astronomical transits. Residual noise is filtered out via **Wavelet Denoising** (splitting signals into approximations and detail sub-bands to prune high-frequency thermal sensor noise). Cosmic rays are clipped using standard **Sigma-Clipping** standard deviation limits.

### 3. Transit Service (`services/transit_service/`)
Integrates the **Box Least Squares (BLS)** periodogram search engine from `astropy.timeseries`. Fits a sequence of rectangular box models over a grid of orbital period bounds to find the orbital period that maximizes the goodness of fit.

### 4. Classification Service (`services/classification_service/`)
Compiles a **1D Convolutional Neural Network (CNN)**. It extracts local features (ingress slope, egress speed, and depth symmetry) from phase-folded curves to categorize stars as exoplanetary host stars, stellar flare stars, eclipsing binary stars, or false positive background noise.

### 5. Parameter Service (`services/parameter_service/`)
Uses the professional `batman` engine to construct physical Keplerian orbit curves. Couples it with `emcee` Markov Chain Monte Carlo (MCMC) Bayesian samplers to determine exact orbital periods ($P$), planet-to-star radius ratios ($R_p/R_s$), and transit signal-to-noise ratios (SNR).

### 6. Confidence Service (`services/confidence_service/`)
Performs **Monte Carlo Dropout** trials (executing 100 random forward feeds with active dropout layers). Collects variance statistics and computes Bayesian uncertainty parameters to report a reliable probability score.

---

## 🛡️ Exception Handling & Logging Built-In
- **FastAPI Exception Handlers**: Intercepts custom validation errors and provides transparent feedback to client frontends.
- **Python logging module**: Fully configured to output structured telemetry events directly to command outputs for monitoring.
