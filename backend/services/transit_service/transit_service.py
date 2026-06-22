import logging
import numpy as np
from typing import List, Dict, Any, Tuple

# Import our helper transit utilities
from utils.transit_utils import (
    detect_transits,
    generate_transit_plots
)

# Setup local logger
logger = logging.getLogger("TransitService")

class TransitService:
    """
    Orchestrates exoplanet transit hunting by fitting a Box Least Squares (BLS) periodical model.
    Provides candidate orbital periods, calculated epochs, transit durations, and beautiful matplotlib visualizations.
    """

    @staticmethod
    def run_box_least_squares(
        time: np.ndarray, 
        flux: np.ndarray, 
        min_period: float = 0.5, 
        max_period: float = 20.0
    ) -> Tuple[np.ndarray, np.ndarray, List[float], List[Dict[str, Any]], str]:
        """
        Main runner executing multi-stage transit hunting pipeline.
        
        1. Invokes the BLS spectrum search.
        2. Resolves primary exoplanetary candidate orbital repetition.
        3. Generates high-fidelity visual analysis comparisons of periodogram peaks and highlighted dips.
        
        Outputs:
            grid_periods: Array of trial search periods in days.
            power_array: Evaluated BLS power profile at each period point.
            candidate_periods: Three highest-power potential periods.
            detected_dips: List containing matched dip epochs, depths (PPM), and durations (hours).
            plot_base64: Embedded base64 matplotlib diagnostic charts string.
        """
        logger.info(f"TransitService run_box_least_squares: Initiating search deck [{min_period} - {max_period}] days.")
        
        # Guard clause: ensure data matches minimum scientific integrity bounds
        n_samples = len(time) if time is not None else 0
        if n_samples < 5 or flux is None or len(flux) != n_samples:
            logger.warning("Abnormally tiny or unbalanced input dataset. Serving flat mock baseline signals.")
            mock_periods = np.linspace(min_period, max_period, 100)
            mock_powers = np.zeros_like(mock_periods)
            placeholder_dips = [{
                "epoch": 0.0,
                "period": float(min_period),
                "depth_ppm": 0.0,
                "duration_hours": 0.0
            }]
            return mock_periods, mock_powers, [float(min_period)], placeholder_dips, ""

        # Remove infinite/corrupt photometry readings
        valid_mask = np.isfinite(time) & np.isfinite(flux)
        clean_time = time[valid_mask]
        clean_flux = flux[valid_mask]
        
        if len(clean_time) < 5:
            logger.error("No valid finite telemetry values available for transit exploration.")
            mock_periods = np.linspace(min_period, max_period, 100)
            mock_powers = np.zeros_like(mock_periods)
            placeholder_dips = [{
                "epoch": 0.0,
                "period": float(min_period),
                "depth_ppm": 0.0,
                "duration_hours": 0.0
            }]
            return mock_periods, mock_powers, [float(min_period)], placeholder_dips, ""

        try:
            # 1. Evaluate trial period and power lists
            grid_periods, power_array, candidate_periods, detected_dips = detect_transits(
                time=clean_time,
                flux=clean_flux,
                min_period=min_period,
                max_period=max_period
            )
            
            # 2. Extract best candidate context to build detailed visual timelines
            best_dict = detected_dips[0]
            best_period_days = best_dict["period"]
            best_epoch_days = best_dict["epoch"]
            best_duration_hours = best_dict["duration_hours"]
            
            # 3. Generate combined comparison matplotlib plots
            plot_base64 = generate_transit_plots(
                time=clean_time,
                flux=clean_flux,
                periods=grid_periods,
                power=power_array,
                best_period=best_period_days,
                epoch=best_epoch_days,
                duration_hours=best_duration_hours
            )
            
            return grid_periods, power_array, candidate_periods, detected_dips, plot_base64
            
        except Exception as e:
            logger.critical(f"Critical exception raised during transit hunting run: {str(e)}", exc_info=True)
            # Safe recovery fallback
            mock_periods = np.linspace(min_period, max_period, 100)
            mock_powers = np.zeros_like(mock_periods)
            placeholder_dips = [{
                "epoch": 0.0,
                "period": float(min_period),
                "depth_ppm": 0.0,
                "duration_hours": 0.0
            }]
            return mock_periods, mock_powers, [float(min_period)], placeholder_dips, ""
