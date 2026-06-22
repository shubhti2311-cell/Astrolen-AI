import logging
import io
import base64
from typing import List, Tuple, Optional
import numpy as np

# Setup local logger
logger = logging.getLogger("VisualizationService")

class VisualizationService:
    """
    Constructs high-fidelity professional scientific plots of light curves and transits.
    Designed to quickly export figures to png buffers or base64 streams for easy React UI display.
    """

    @staticmethod
    def render_light_curve_base64(time: np.ndarray, raw_flux: np.ndarray, cleaned_flux: Optional[np.ndarray] = None) -> str:
        """
        Creates a dual-layer Raw vs Preprocessed light curve plot, returning a base64 asset.
        """
        logger.info("Plotting light curve comparison metrics...")
        
        try:
            import matplotlib
            matplotlib.use('Agg') # Configure non-interactive background engine
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 4.5), dpi=100)
            
            # Plot raw flux as faded grey scatter background
            ax.scatter(time, raw_flux, s=4, color='#7f8c8d', alpha=0.4, label='Raw Flux (Noisy)')
            
            # Plot cleaned flux as solid scientific blue curve if provided
            if cleaned_flux is not None:
                ax.plot(time, cleaned_flux, color='#3498db', linewidth=1.5, label='Filtered & Cleaned Flux')
                
            ax.set_title("Stellar Flux Intensity vs Barycentric Julian Date", fontsize=12, fontweight='bold', pad=12)
            ax.set_xlabel("Time (Barycentric Julian Days)", fontsize=10)
            ax.set_ylabel("Normalized Flux", fontsize=10)
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.legend(loc='best', frameon=True, fontsize=9)
            
            # Save to memory stream
            img_buf = io.BytesIO()
            plt.savefig(img_buf, format='png', bbox_inches='tight')
            img_buf.seek(0)
            
            # Encode
            base64_str = base64.b64encode(img_buf.getvalue()).decode('utf-8')
            plt.close()
            return f"data:image/png;base64,{base64_str}"
            
        except Exception as e:
            logger.warning(f"Matplotlib backend unavailable: {str(e)}. Returning vector fallback placeholder.")
            return "" # Frontend will draw it beautiful using high performance SVG/Canvas anyway

    @staticmethod
    def render_phase_folded_lc(time: np.ndarray, flux: np.ndarray, period: float, epoch: float) -> str:
        """
        Folds the lightcurve data along the exoplanetary candidate frequency.
        This focuses all dips together, confirming whether it is a symmetric transit orbiter or false alarm.
        """
        logger.info(f"Folds the light curve at calculated period: {period}...")
        
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
            
            # Calculate phase folders
            # Phase is the decimal fractional part of (time - epoch) / period
            phase = ((time - epoch) / period) % 1.0
            # Shift phases to center the transit at 0.5 for visual satisfaction
            phase_centered = np.where(phase > 0.5, phase - 1.0, phase) + 0.5
            
            ax.scatter(phase_centered, flux, s=6, color='#2ecc71', alpha=0.6, label='Folded Data points')
            
            # Plot rolling binned trendline
            bins = np.linspace(0, 1.0, 50)
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            digitized = np.digitize(phase_centered, bins)
            bin_means = [np.median(flux[digitized == i]) for i in range(1, len(bins))]
            
            ax.plot(bin_centers, bin_means, color='#27ae60', linewidth=2.5, label='Binned Transit Profile')
            
            ax.set_title(f"Phase Folded Light Curve (Period = {period:.5f} Days)", fontsize=11, fontweight='bold', pad=10)
            ax.set_xlabel("Phase (Fractional Orbital Cycle)", fontsize=9)
            ax.set_ylabel("Normalized Flux", fontsize=9)
            ax.grid(True, linestyle='--', alpha=0.20)
            ax.legend(loc='best', frameon=True, fontsize=8)
            
            img_buf = io.BytesIO()
            plt.savefig(img_buf, format='png', bbox_inches='tight')
            img_buf.seek(0)
            
            base64_str = base64.b64encode(img_buf.getvalue()).decode('utf-8')
            plt.close()
            return f"data:image/png;base64,{base64_str}"
            
        except Exception:
            return ""
