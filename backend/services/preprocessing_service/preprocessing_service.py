import logging
import numpy as np
from typing import Tuple

# Import our helper astronomical utilities
from utils.preprocessing_utils import (
    handle_missing_values_utility,
    normalize_flux_utility,
    generate_preprocess_comparison_plot
)

# Setup local logger
logger = logging.getLogger("PreprocessingService")

class PreprocessingService:
    """
    Performs digital signal processing (DSP) to clean raw space photometry curves.
    
    This service runs our multi-stage pipeline:
    Raw Data -> Missing Values Filter -> Normalization -> Savitzky-Golay -> Wavelet Denoising -> Sigma Clipping Outlier Removal -> Plot comparison
    """

    @staticmethod
    def savitzky_golay_smooth(flux: np.ndarray, window_length: int = 15, polyorder: int = 3) -> np.ndarray:
        """
        Step 3: Savitzky-Golay (SG) smooths out high-frequency noise.
        Unlike a moving average, SG fits local low-degree polynomials which 
        smooths noise while preserving the sharp, physical ingress/egress boundaries.
        """
        logger.info(f"Applying Savitzky-Golay filter (window={window_length}, polyorder={polyorder})...")
        
        # Safeguard input parameters
        n_samples = len(flux)
        if n_samples < 3:
            logger.warning("Flux array is too short for Savitzky-Golay smoothing. Returning original flux.")
            return flux

        # Force window_length to be odd (required by algorithm)
        if window_length % 2 == 0:
            window_length += 1
            
        # Ensure window_length doesn't exceed data length
        window_length = min(window_length, n_samples)
        if window_length % 2 == 0:
            window_length = max(3, window_length - 1)
            
        # Ensure polyorder is strictly less than window_length
        if polyorder >= window_length:
            polyorder = max(1, window_length - 1)
            
        try:
            # OPTIMAL: SciPy signal library provides high-performance SG filtering
            from scipy.signal import savgol_filter
            return savgol_filter(flux, window_length, polyorder)
        except Exception as e:
            # Hackathon Safety Fallback: Simple smoothed moving average in case scipy loads slow
            logger.warning(f"Scipy savgol_filter failed or offline ({str(e)}). Executing mathematical moving average fallback.")
            if window_length % 2 == 0:
                window_length += 1
            
            box = np.ones(window_length) / window_length
            smoothed = np.convolve(flux, box, mode='same')
            
            # Reset edge borders to avoid convolve distortions
            pad = window_length // 2
            smoothed[:pad] = flux[:pad]
            smoothed[-pad:] = flux[-pad:]
            return smoothed

    @staticmethod
    def wavelet_denoise(flux: np.ndarray) -> np.ndarray:
        """
        Step 4: PyWavelets Haar wavelet decomposition thresholding.
        Removes high-frequency random thermal noises while conserving planetary transits.
        """
        logger.info("Applying multi-level Haar Wavelet Denoising...")
        
        # Wavelets require at least 16 points to avoid boundary calculation crashes
        if len(flux) < 16:
            logger.warning("Lightcurve sequence is too short for wavelet decomposition. Skipping wavelet denoise.")
            return flux
        
        try:
            import pywt
            # Multi-level 1D Discrete Wavelet Decomposition using Daubechies 4 wavelet
            coeffs = pywt.wavedec(flux, 'db4', level=2)
            # Find robust estimate of noise level (sigma) using median absolute deviation
            sigma = (1/0.6745) * np.median(np.abs(coeffs[-1] - np.median(coeffs[-1])))
            uthresh = sigma * np.sqrt(2 * np.log(len(flux)))
            # Apply soft thresholding helper to high-frequency detail coefficients
            coeffs[1:] = [pywt.threshold(i, value=uthresh, mode='soft') for i in coeffs[1:]]
            # Reconstruct the denoised flux signal
            return pywt.waverec(coeffs, 'db4')[:len(flux)]
        except Exception as e:
            # Fallback block: Exponential moving filter
            logger.warning(f"PyWavelets disabled or errored. Executing sub-band exponential filter fallback: {str(e)}")
            alpha = 0.25
            filtered = flux.copy()
            for i in range(1, len(flux)):
                filtered[i] = alpha * flux[i] + (1 - alpha) * filtered[i-1]
            return filtered

    @staticmethod
    def sigma_clip(time: np.ndarray, flux: np.ndarray, sigma: float = 3.0) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Step 5: Sigma-Clipping isolates and deletes extreme non-physical spikes.
        For example, a sudden reading of 5000 in [100, 99, 101, 5000, 102] is removed.
        We check rolling deviations to avoid clipping real physical planet transit valleys.
        """
        logger.info(f"Removing positive spikes/outliers using {sigma}-sigma thresholds...")
        
        n_samples = len(flux)
        if n_samples < 3:
            logger.warning("Flux array is too short for sigma clipping. Skipping outliers removal.")
            return time, flux, 0
        
        # We calculate median residuals over a sliding window
        window_size = min(51, n_samples // 10)
        window_size = max(3, window_size)
        if window_size % 2 == 0:
            window_size += 1
            
        medians = np.zeros_like(flux)
        for i in range(n_samples):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(n_samples, i + window_size // 2 + 1)
            medians[i] = np.median(flux[start_idx:end_idx])
            
        residuals = flux - medians
        std_dev = np.std(residuals)
        
        if std_dev < 1e-12:
            logger.info("Flux standard deviation is near zero. No outliers flagged.")
            return time, flux, 0
        
        # Define strict rejection thresholds
        upper_bound = sigma * std_dev
        lower_bound = -sigma * std_dev
        
        # Build logical mask to drop extreme points
        keep_mask = (residuals >= lower_bound) & (residuals <= upper_bound)
        
        clipped_time = time[keep_mask]
        clipped_flux = flux[keep_mask]
        outliers_removed = len(flux) - len(clipped_flux)
        
        logger.info(f"Outliers clipped: {outliers_removed} points removed.")
        return clipped_time, clipped_flux, outliers_removed

    @classmethod
    def execute_pipeline(
        cls, 
        time: np.ndarray, 
        flux: np.ndarray, 
        window_length: int = 15, 
        polyorder: int = 3, 
        sigma: float = 3.0
    ) -> Tuple[np.ndarray, np.ndarray, int, str]:
        """
        Runs the complete preprocessing operation:
        Raw Data -> Handle missing values -> Normalize -> Savitzky-Golay -> Wavelet Denoising -> Sigma Clipping -> Matplotlib Chart
        """
        logger.info("Executing comprehensive AstroLens Preprocessing Pipeline...")
        
        # Save raw values for side-by-side comparison plotting
        raw_time_save = time.copy()
        raw_flux_save = flux.copy()
        
        # Step 1: Detect and handle missing values (Linear interpolation)
        clean_time, clean_flux = handle_missing_values_utility(time, flux, method="interpolate")
        
        # Step 2: Normalize flux around 1.0 baseline
        clean_flux = normalize_flux_utility(clean_flux)
        
        # Step 3: Savitzky-Golay Filter
        clean_flux = cls.savitzky_golay_smooth(clean_flux, window_length, polyorder)
        
        # Step 4: Wavelets Denoising
        clean_flux = cls.wavelet_denoise(clean_flux)
        
        # Step 5: Outlier Removal via Sigma Clipping
        final_time, final_flux, removed_count = cls.sigma_clip(clean_time, clean_flux, sigma)
        
        # Generate raw-vs-clean visual comparison plot
        comparison_plot_base64 = generate_preprocess_comparison_plot(
            time_raw=raw_time_save,
            flux_raw=raw_flux_save,
            time_clean=final_time,
            flux_clean=final_flux
        )
        
        return final_time, final_flux, removed_count, comparison_plot_base64
