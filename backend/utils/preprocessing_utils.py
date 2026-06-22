import logging
import numpy as np
import pandas as pd
import io
import base64
from typing import Tuple, List, Optional

logger = logging.getLogger("PreprocessingUtils")

# =========================================================================
# BEGINNER LESSONS IN EXOPLANET photometry CLEANING:
# 
# 1. WHY ARE MISSING VALUES (NaNs) HARMFUL?
#    Astronomy detectors on space telescopes like TESS experience temporary 
#    outages, cosmic ray resets, or telemetry drops. This leads to gaps with NaNs.
#    NaNs are harmful because mathematical operations like Fourier Transforms, 
#    signal smoothing filters (Savitzky-Golay), and Wavelet decompositions fail, 
#    crash, or propagate NaNs across the entire array, completely destroying the analysis.
#
# 2. WHY IS FLUX NORMALIZATION NEEDED?
#    Different stars have different absolute sizes and brightness values. Normalization 
#    scales all light curves around a baseline of 1.0. This allows us to compare 
#    dips relative to the star's own radius, meaning we can detect an Earth-sized 
#    planet around a small dwarf star and a massive Jupiter around a giant star 
#    using the exact same mathematical scale!
#
# 3. WHY IS A SIMPLE MOVING AVERAGE NOT IDEAL?
#    A simple moving average smooths data by averaging adjacent points, which acts 
#    as a harsh low-pass filter. While it reduces noise, it severely rounds off 
#    and dilutes the sharp ingress (entry) and egress (exit) edges of an exoplanet 
#    transit. This causes astronomers to underestimate both the size of the planet 
#    and the tilt of its orbit. Savitzky-Golay filtering fits local low-degree 
#    polynomials, which smooths high-frequency scatter while preserving sharp transits!
#
# 4. WHAT ARE WAVELETS IN BEGINNER LANGUAGE?
#    Think of wavelets as an adjustable musical tuner for signals. Instead of analyzing 
#    the entire light curve at one persistent frequency (like traditional Fourier transforms), 
#    wavelets act like dynamic magnifying glasses that break down the signal into localized, 
#    short wave-like chunks at different positions and timescales. This allows us to 
#    wipe away random instrumental "hiss" or "static noise" without smearing the physical 
#    planet transit dip itself!
# =========================================================================

def handle_missing_values_utility(time: np.ndarray, flux: np.ndarray, method: str = "interpolate") -> Tuple[np.ndarray, np.ndarray]:
    """
    Step 1: Detects and resolves NaN (Not a Number) gaps safely.
    Time and Flux arrays must be cleaned in perfect sync to maintain coordinate alignment.
    
    Inputs:
        time: Timestamps (days)
        flux: Raw photometric stellar energy measurements
        method: Can be 'interpolate' (linear interpolation) or 'drop' (removes gaps)
        
    Outputs:
        time_clean, flux_clean as parallel cleaned numpy arrays.
    """
    logger.info(f"Handling missing values using method: {method}")
    
    # Create pandas series for alignment convenience
    df = pd.DataFrame({"time": time, "flux": flux})
    
    # Find indices with NaN values
    null_count = df["flux"].isna().sum() + df["time"].isna().sum()
    if null_count > 0:
        logger.warning(f"Detected {null_count} missing or NaN values in input dataset!")
    
    if method == "interpolate":
        # First interpolate middle NaN points linearly
        df["flux"] = df["flux"].interpolate(method="linear")
        # Backfill and forwardfill any remaining NaNs at the edges
        df["flux"] = df["flux"].bfill().ffill()
        df["time"] = df["time"].interpolate(method="linear").bfill().ffill()
    else:
         # Drop rows where either time or flux is missing to keep coordinates aligned
         df = df.dropna(subset=["time", "flux"])
         
    # Return as clean numpy arrays
    return df["time"].values, df["flux"].values


def normalize_flux_utility(flux: np.ndarray) -> np.ndarray:
    """
    Step 2: Normalizes light curve flux around a baseline of 1.0.
    Divides by the median value of the flux to make signal level consistent.
    
    Input:
        flux: Cleaned raw flux array
        
    Output:
        Normalized flux where 1.0 represents the flat-stellar light baseline.
    """
    logger.info("Normalizing flux array to baseline 1.0 using median estimation.")
    median_val = np.nanmedian(flux)
    
    if median_val == 0:
        logger.warning("Stellar median flux is 0! Utilizing average fallback scale.")
        mean_val = np.nanmean(flux)
        if mean_val == 0:
            return flux # Flat empty line
        return flux / mean_val
        
    return flux / median_val


def generate_preprocess_comparison_plot(
    time_raw: np.ndarray, 
    flux_raw: np.ndarray, 
    time_clean: np.ndarray, 
    flux_clean: np.ndarray,
    target_id: str = "AstroLens Target"
) -> str:
    """
    Creates a high-resolution comparison matplotlib visual.
    Shows the Raw vs Preprocessed Light Curves side-by-side or stacked.
    Returns the visual as a base64 encoded PNG string.
    """
    logger.info("Generating matplotlib Raw vs Preprocessed comparison plot.")
    try:
        import matplotlib
        matplotlib.use('Agg')  # Thread-safe headless rasterization backend
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, dpi=100)
        
        # Plot 1: Raw lightcurve
        axes[0].scatter(time_raw, flux_raw, s=2.0, color="#e74c3c", alpha=0.5, label="Raw Stellar Flux")
        axes[0].set_title(f"AstroLens Preprocessing Pipeline Analysis: {target_id}", fontsize=12, fontweight="bold", color="#1a252f")
        axes[0].set_ylabel("Raw Photometric Value", fontsize=10)
        axes[0].grid(True, linestyle=":", alpha=0.5)
        axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
        
        # Plot 2: Cleaned lightcurve
        axes[1].scatter(time_clean, flux_clean, s=2.0, color="#2ecc71", alpha=0.7, label="Cleaned Signal (SG + Wavelet + Sigma Clipped)")
        axes[1].set_xlabel("Observation Time (Barycentric Julian Days - BJD)", fontsize=10)
        axes[1].set_ylabel("Normalized Flux (Relative)", fontsize=10)
        axes[1].grid(True, linestyle=":", alpha=0.5)
        axes[1].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
        
        # Beautify spacing
        plt.tight_layout()
        
        # Convert matplotlib figure to base64 buffer without disk I/O
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        base64_img = base64.b64encode(buf.getvalue()).decode("utf-8")
        plt.close(fig)
        
        return f"data:image/png;base64,{base64_img}"
    except Exception as e:
        logger.error(f"Failed to compile comparison charts: {str(e)}", exc_info=True)
        return ""
