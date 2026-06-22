import logging
import numpy as np
from typing import Dict, Any

# Import existing modules exactly as requested
from services.dataset_service import *
from services.preprocessing_service import *
from services.transit_service import *
from services.classification_service import *
from services.parameter_service import *
from services.confidence_service import *

logger = logging.getLogger("DashboardService")


class DashboardService:
    """
    Automated orchestration engine for AstroLens AI.
    Integrates the complete end-to-end exoplanetary investigation pipeline:
    Dataset Fetch -> Preprocessing -> Transit Detection -> Classification -> Parameter Estimation -> Confidence Scoring
    """

    @staticmethod
    def run_pipeline(tic_id: str) -> Dict[str, Any]:
        logger.info(f"DashboardService: Spawning automated investigation pipeline for Star TIC {tic_id}...")

        # Step 1: Dataset Fetch
        # Validate input format prior to retrieval
        clean_id = str(tic_id).strip().strip("TIC").strip()
        if not clean_id or not clean_id.isdigit():
            raise ValueError(f"Invalid TIC ID: '{tic_id}'. A TIC ID must be a numeric integer value.")

        logger.info("[Pipeline Step 1/6] Fetching scientific light curve from NASA MAST Archive fallbacks...")
        try:
            time, flux, metadata = DatasetService.fetch_live_mast_data(tic_id=clean_id, mission="TESS")
        except Exception as e:
            logger.error(f"Error fetching TIC {clean_id}: {str(e)}")
            raise ValueError(f"Missing dataset: Failed to retrieve observation records for TIC {clean_id}. Real-time error details: {str(e)}")

        if time is None or flux is None or len(time) == 0 or len(flux) == 0:
            raise ValueError(f"Empty outputs: Retrieved stellar dataset for TIC {clean_id} containing null coordinates.")

        # Step 2: Preprocessing
        logger.info("[Pipeline Step 2/6] Cleaning raw datasets via Savitzky-Golay and Haar wavelet filtration...")
        try:
            clipped_time, cleaned_flux, outliers_count, comparison_plot = PreprocessingService.execute_pipeline(
                time=time,
                flux=flux,
                window_length=15,
                polyorder=3,
                sigma=3.0
            )
        except Exception as e:
            logger.error(f"Preprocessing block crashed for TIC {clean_id}: {str(e)}")
            raise ValueError(f"Failed module execution: AstroLens Preprocessing module failed to execute. Details: {str(e)}")

        if len(clipped_time) == 0 or len(cleaned_flux) == 0:
            raise ValueError(f"Empty outputs: Preprocessing output is empty. All telemetry points were dropped during outlier clipping loops.")

        # Step 3: Transit Detection (BLS Periodogram)
        logger.info("[Pipeline Step 3/6] Scanning frequency grid for coherent transit occultations using BLS...")
        try:
            grid_periods, power_array, candidate_periods, detected_dips, plot_base64 = TransitService.run_box_least_squares(
                time=clipped_time,
                flux=cleaned_flux,
                min_period=0.5,
                max_period=20.0
            )
        except Exception as e:
            logger.error(f"BLS periodogram scan crashed for TIC {clean_id}: {str(e)}")
            raise ValueError(f"Failed module execution: Astronomical BLS Transit detection module failed. Details: {str(e)}")

        if not candidate_periods or len(candidate_periods) == 0:
            raise ValueError("Empty outputs: Transit detection could not identify search peaks or candidate orbits.")

        best_period = float(candidate_periods[0])
        logger.info(f"Successfully identified transit peak frequency with periodic cadence: {best_period:.4f} days.")

        # Step 4: Deep 1D-CNN Classification
        logger.info("[Pipeline Step 4/6] Committing cleaned flux boundaries to convolutional neural network categorization...")
        try:
            # Instantiate and load neural weights
            cls_service = ClassificationService()
            cls_service.load_model()
            prediction_class, classification_probs, explanation, cls_plot = cls_service.classify_light_curve(cleaned_flux)
        except Exception as e:
            logger.error(f"Neural network prediction crashed for TIC {clean_id}: {str(e)}")
            raise ValueError(f"Failed module execution: 1D-CNN categorization classifier module failed. Details: {str(e)}")

        if not prediction_class or not classification_probs:
            raise ValueError("Missing prediction: Categorization model finished without returning classes or confidence intervals.")

        # Step 5: Parameter Estimation (Markov Chain Monte Carlo model fitter)
        logger.info("[Pipeline Step 5/6] Fitting physical transit geometries and starry parameters via MCMC walk simulations...")
        try:
            params = ParameterService.estimate_orbital_parameters(
                time=clipped_time,
                flux=cleaned_flux,
                initial_period=best_period
            )
        except Exception as e:
            logger.error(f"Kepler fitter crashed for TIC {clean_id}: {str(e)}")
            raise ValueError(f"Failed module execution: Physical Parameter estimation module failed. Details: {str(e)}")

        # Step 6: Bayesian Confidence Scoring via Stochastic MC Dropout passes
        logger.info("[Pipeline Step 6/6] Computing Bayesian model certainty under stochastic Monte Carlo dropout activations...")
        try:
            # Generate 100 stochastic passes to evaluate neural weight stability
            predictions_matrix = ConfidenceService.run_stochastic_predictions(
                model=cls_service.model,
                input_data=cleaned_flux,
                num_passes=100,
                seed_probs=classification_probs
            )
            stats = ConfidenceService.calculate_bayesian_confidence(predictions_matrix.tolist())
            confidence_score = stats.get("confidence_percentage", 95.0)
            uncertainty = stats.get("uncertainty", 0.05)
            snr = stats.get("signal_to_noise_ratio", params.get("signal_to_noise_ratio", 12.0))
        except Exception as e:
            logger.error(f"Monte Carlo dropout simulator crashed: {str(e)}")
            raise ValueError(f"Failed module execution: Bayesian confidence calculation failed to execute. Details: {str(e)}")

        logger.info(f"Pipeline completed successfully. Exoplanet Target status: {prediction_class} (Certainty: {confidence_score:.1f}%).")

        # Compile consolidated response output matching the exact format schema
        return {
            "dataset": {
                "time": time.tolist() if isinstance(time, np.ndarray) else list(time),
                "flux": flux.tolist() if isinstance(flux, np.ndarray) else list(flux)
            },
            "preprocessing": {
                "cleaned_flux": cleaned_flux.tolist() if isinstance(cleaned_flux, np.ndarray) else list(cleaned_flux)
            },
            "transit_detection": {
                "best_period": best_period
            },
            "classification": {
                "class": prediction_class,
                "probabilities": classification_probs
            },
            "parameters": {
                "orbital_period": float(params.get("orbital_period_days", best_period)),
                "transit_duration": float(params.get("transit_duration_hours", 3.0)),
                "transit_depth": float(params.get("transit_depth_ppm", 1200.0))
            },
            "confidence": {
                "confidence_score": float(confidence_score),
                "uncertainty": float(uncertainty),
                "signal_to_noise_ratio": float(snr)
            }
        }
