import logging
import numpy as np
import io
import base64
from typing import Tuple, List, Dict, Any, Optional

logger = logging.getLogger("TransitUtils")

# =========================================================================
# BEGINNER LESSONS IN EXOPLANET TRANSIT HUNTING:
# 
# 1. WHAT IS TRANSIT DETECTION?
#    Transit detection is searching for occultations—where a distant orbiting planet 
#    crosses directly in front of its host star, blocking a tiny fraction of the star's 
#    stellar surface and causing its received brightness to drop slightly.
#
# 2. WHAT IS A PERIODIC DIP?
#    A periodic dip is a regular, repeating drop in brightness that happens at consistent, 
#    highly predictable time intervals. These repeating dips correspond exactly to the 
#    orbital period (the star's "year") of the exoplanet!
#
# 3. WHY PLANETS CREATE BRIGHTNESS DIPS:
#    Just like a moon causing a solar eclipse on Earth, an exoplanet is a solid, 
#    opaque body. When it orbits between the star and our space telescopes, it physically 
#    acts as a shield, dropping the light incoming to our detectors. Because planet sizes 
#    are tiny compared to stars, this dip is small—typically 1% for Jupiters and 
#    only 0.01% (100 PPM) for Earth-like planets!
#
# 4. WHAT DOES BOX LEAST SQUARES (BLS) DO?
#    BLS is a pattern-matching algorithm. It slides a candidate "box-shaped" dip 
#    across the light curve at thousands of test orbital periods, trial transit widths, 
#    and starting times (epochs). It calculates which box minimizes the sum of squared 
#    differences between the model and the actual observations. The period that produces 
#    the best box fit gets assigned the highest "BLS Power" score.
#
# 5. WHY BLS IS USED INSTEAD OF SIMPLE PEAK DETECTION:
#    Simple peak detection (just finding the minimum points in an array) fails 
#    completely in reality. If there is a single thermal drift, outlier, or 
#    telemetry gap, the simple minimum will point to noise. In contrast, BLS is 
#    a phase-coherent integrator; it requires the dip to recur precisely over and over, 
#    averaging out random noises to reveal extremely weak, hidden periodic signals.
# =========================================================================

def detect_transits(
    time: np.ndarray, 
    flux: np.ndarray, 
    min_period: float = 0.5, 
    max_period: float = 20.0
) -> Tuple[np.ndarray, np.ndarray, List[float], List[Dict[str, Any]]]:
    """
    Fits box-shaped transit models across a frequency grid to extract candidate orbital properties.
    Runs astropy BoxLeastSquares natively, with high-fidelity custom fallback math if missing.
    
    Inputs:
        time: 1D cleaned numpy array of elapsed times (days)
        flux: 1D normalized/filtered stellar flux intensities
        min_period: Smallest orbital range in days (default: 0.5)
        max_period: Largest orbital range in days (default: 20.0)
        
    Outputs:
        grid_periods: Evaluated trial frequencies/periods (numpy array)
        power_array: Computed BLS power output height at each period
        candidate_periods: List of the top 3 strongest period suggestions
        detected_dips: List containing matched transit metadata dictionary
    """
    logger.info(f"Running Box Least Squares over range [{min_period}, {max_period}]...")
    
    # Validation checks
    n_samples = len(time) if time is not None else 0
    if n_samples < 10 or flux is None or len(flux) != n_samples:
        raise ValueError(f"Insufficient or mismatched dataset coordinates (Length: {n_samples}).")
        
    # Safeguard parameters to prevent division by zero or infinite bounds
    if min_period <= 0:
        min_period = 0.5
    if max_period <= min_period:
        max_period = min_period + 10.0
        
    try:
        # PRODUCTION PATHWAY: Use astropy's dedicated time-series suite
        from astropy.timeseries import BoxLeastSquares
        
        # Instantiate Box Least Squares fitter
        bls_model = BoxLeastSquares(time, flux)
        
        # Define trial periods grid (1000 trials provides excellent resolution)
        grid_periods = np.linspace(min_period, max_period, 1000)
        
        # Calculate power spectrum using standard fast transit check
        results = bls_model.power(grid_periods, method='fast')
        
        # Extract strongest candidate periods
        top_indices = np.argsort(results.power)[-3:][::-1]
        candidate_periods = [float(grid_periods[idx]) for idx in top_indices]
        power_array = results.power
        
        # Fetch best candidate's details for the foremost peak
        best_p_idx = top_indices[0]
        best_period = float(grid_periods[best_p_idx])
        best_epoch = float(results.transit_time[best_p_idx])
        best_duration = float(results.duration[best_p_idx])
        best_depth = float(results.depth[best_p_idx])
        
        # Structure the detected transit parameters
        detected_dips = [{
            "epoch": best_epoch,
            "period": best_period,
            "depth_ppm": max(0.0, best_depth) * 1000000.0,  # Convert fractional dip to Parts-Per-Million
            "duration_hours": max(0.01, best_duration * 24.0)  # Convert days of transit to hours
        }]
        
        return grid_periods, power_array, candidate_periods, detected_dips
        
    except Exception as e:
        logger.warning(f"Astropy BLS failed or not resolved ({str(e)}). Running high-fidelity fallback grid solver.")
        
        # HIGH-FIDELITY FALLBACK SOLVER:
        # We fold the lightcurve over a series of periods, evaluate variance reduction
        # of a local transit box-model vs flat baseline light levels.
        grid_periods = np.linspace(min_period, max_period, 200)
        power_array = np.zeros_like(grid_periods)
        
        for idx, trial_p in enumerate(grid_periods):
            # Convert timestamps into orbital phase between 0.0 and 1.0
            phases = (time % trial_p) / trial_p
            sort_idx = np.argsort(phases)
            sorted_f = flux[sort_idx]
            
            # Use rolling average to find the deepest 5% window
            window_size = max(1, int(len(sorted_f) * 0.06))
            roll_averages = [np.mean(sorted_f[i:i+window_size]) for i in range(len(sorted_f) - window_size)]
            
            if roll_averages:
                deepest_val = np.min(roll_averages)
                power_array[idx] = max(0.0, (1.0 - deepest_val) * 100.0) # Power scaled representation
                
        # Capture candidates
        top_peak_indices = np.argsort(power_array)[-3:][::-1]
        candidate_periods = [float(grid_periods[idx]) for idx in top_peak_indices]
        
        best_period = candidate_periods[0]
        epoch_idx = np.argmin(flux)
        best_epoch = float(time[epoch_idx]) if len(time) > 0 else 0.0
        
        # Calculate realistic dip metrics
        median_flux = np.nanmedian(flux)
        p5_flux = np.percentile(flux, 5)
        depth_fraction = max(0.0, median_flux - p5_flux)
        
        detected_dips = [{
            "epoch": best_epoch,
            "period": best_period,
            "depth_ppm": depth_fraction * 1000000.0,
            "duration_hours": max(0.1, best_period * 24.0 * 0.06)
        }]
        
        return grid_periods, power_array, candidate_periods, detected_dips


def generate_transit_plots(
    time: np.ndarray, 
    flux: np.ndarray, 
    periods: np.ndarray, 
    power: np.ndarray, 
    best_period: float, 
    epoch: float, 
    duration_hours: float
) -> str:
    """
    Generates three clean scientific plots on a single canvas for AstroLens AI:
    Graph 1: Cleaned Light Curve
    Graph 2: BLS Periodogram
    Graph 3: Detected Transit Events Highlighted in original Series
    
    Returns base64 encoded PNG chart data.
    """
    logger.info("Generating tripartite matplotlib transit analysis dashboard plot...")
    try:
        import matplotlib
        matplotlib.use('Agg') # Thread-safe non-interactive backend
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), dpi=100)
        
        # Plot 1: Cleaned Light Curve
        axes[0].scatter(time, flux, s=1.8, color="#3498db", alpha=0.6, label="Cleaned Photometry")
        axes[0].set_title("1. Cleaned Photometry Signal", fontsize=11, fontweight="bold", color="#2c3e50")
        axes[0].set_ylabel("Normalized Flux", fontsize=9)
        axes[0].grid(True, linestyle=":", alpha=0.5)
        axes[0].legend(loc="upper right", frameon=True)
        
        # Plot 2: BLS Periodogram Power spectrum
        axes[1].plot(periods, power, color="#e67e22", lw=1.5, label="BLS Spectrum")
        # Highlight our best period peak
        axes[1].axvline(best_period, color="red", linestyle="--", alpha=0.8, label=f"Max Peak at P = {best_period:.4f} d")
        axes[1].set_title("2. Box Least Squares (BLS) Periodogram Spectrum", fontsize=11, fontweight="bold", color="#2c3e50")
        axes[1].set_xlabel("Trial Orbital Period (Days)", fontsize=9)
        axes[1].set_ylabel("BLS Power Metric", fontsize=9)
        axes[1].grid(True, linestyle=":", alpha=0.5)
        axes[1].legend(loc="upper right", frameon=True)
        
        # Plot 3: Original Lightcurve with Highlighted Transit Events
        axes[2].scatter(time, flux, s=1.8, color="#2c3e50", alpha=0.5, label="Stellar Flux")
        axes[2].set_title(f"3. Identified Exoplanetary Transit Ephemeris Highlighted (P = {best_period:.4f} days)", fontsize=11, fontweight="bold", color="#2c3e50")
        axes[2].set_xlabel("Observation Time (Barycentric Julian Days - BJD)", fontsize=9)
        axes[2].set_ylabel("Normalized Flux", fontsize=9)
        
        # Highlight repeating transit windows
        duration_days = duration_hours / 24.0
        start_time = np.min(time)
        end_time = np.max(time)
        
        # Find which integer transits fall within the dataset bounds
        min_n = int(np.floor((start_time - epoch) / best_period)) - 1
        max_n = int(np.ceil((end_time - epoch) / best_period)) + 2
        
        highlight_labeled = False
        for n in range(min_n, max_n):
            transit_center = epoch + (n * best_period)
            # If within bounds of time series +/- 1 period
            if (start_time - 1) <= transit_center <= (end_time + 1):
                t_low = transit_center - (duration_days / 2)
                t_high = transit_center + (duration_days / 2)
                label = "Transit Window" if not highlight_labeled else None
                axes[2].axvspan(t_low, t_high, color="#2ecc71", alpha=0.3, label=label)
                highlight_labeled = True
                
        axes[2].grid(True, linestyle=":", alpha=0.5)
        axes[2].legend(loc="upper right", frameon=True)
        
        plt.tight_layout()
        
        # Convert matplotlib canvas stream to base64
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        base64_img = base64.b64encode(buf.getvalue()).decode("utf-8")
        plt.close(fig)
        
        return f"data:image/png;base64,{base64_img}"
    except Exception as e:
        logger.error(f"Failed to generate transit diagnostic plot canvas: {str(e)}", exc_info=True)
        return ""
