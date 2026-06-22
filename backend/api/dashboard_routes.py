import logging
from fastapi import APIRouter, HTTPException, Depends, Query
from typing import Dict, Any

from schemas.schemas import AnalyzeRequest, AnalyzeResponse
from services.dashboard_service import DashboardService

# Import other services directly to satisfy secondary endpoints
from services.dataset_service import DatasetService
from services.preprocessing_service import PreprocessingService
from services.transit_service import TransitService
from services.classification_service import ClassificationService
from services.parameter_service import ParameterService
from services.confidence_service import ConfidenceService

logger = logging.getLogger("DashboardRoutes")
router = APIRouter(tags=["Dashboard Pipeline Integration"])


# -------------------------------------------------------------
# 1. POST /analyze (The principal pipeline endpoint)
# -------------------------------------------------------------
@router.post("/analyze", response_model=AnalyzeResponse, summary="Spwns end-to-end exoplanet analysis pipeline.")
async def analyze_target_system(payload: AnalyzeRequest) -> Dict[str, Any]:
    """
    Spawns the total AstroLens pipeline orchestration:
    Dataset Fetch -> Preprocessing -> Transit Detection -> Classification -> Parameter Fitting -> Confidence Scoring.
    Returns the fully combined response JSON matching the official Hackathon schema.
    """
    logger.info(f"Received API command to analyze Star Target TIC ID: {payload.TIC_ID}")
    try:
        results = DashboardService.run_pipeline(tic_id=payload.TIC_ID)
        return results
    except ValueError as e:
        logger.warning(f"Validation or model-level user error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        logger.warning(f"Data not located error: {str(e)}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.critical(f"Pipeline crashed internally: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed module execution: {str(e)}")


# -------------------------------------------------------------
# 2. POST & GET /raw-lightcurve
# -------------------------------------------------------------
@router.post("/raw-lightcurve", summary="Retrieve raw photometry flux values and plot.")
async def post_raw_lightcurve(payload: AnalyzeRequest) -> Dict[str, Any]:
    try:
        time, flux, metadata = DatasetService.fetch_live_mast_data(tic_id=payload.TIC_ID, mission="TESS")
        return {
            "tic_id": payload.TIC_ID,
            "time": time.tolist(),
            "flux": flux.tolist(),
            "plot_base64": metadata.get("plot_raw_base64", ""),
            "metadata": metadata
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed module execution: {str(e)}")


@router.get("/raw-lightcurve", summary="Retrieve raw photometry flux values and plot via GET.")
async def get_raw_lightcurve(TIC_ID: str = Query(..., description="Target TESS star catalog ID")) -> Dict[str, Any]:
    payload = AnalyzeRequest(TIC_ID=TIC_ID)
    return await post_raw_lightcurve(payload)


# -------------------------------------------------------------
# 3. POST & GET /cleaned-lightcurve
# -------------------------------------------------------------
@router.post("/cleaned-lightcurve", summary="Retrieve smoothed, outlier-clipped photometry curves.")
async def post_cleaned_lightcurve(payload: AnalyzeRequest) -> Dict[str, Any]:
    try:
        time, flux, metadata = DatasetService.fetch_live_mast_data(tic_id=payload.TIC_ID, mission="TESS")
        clipped_time, cleaned_flux, outliers_count, comparison_plot = PreprocessingService.execute_pipeline(
            time=time,
            flux=flux,
            window_length=15,
            polyorder=3,
            sigma=3.0
        )
        return {
            "tic_id": payload.TIC_ID,
            "time": clipped_time.tolist(),
            "cleaned_flux": cleaned_flux.tolist(),
            "outliers_removed": outliers_count,
            "comparison_plot_base64": comparison_plot
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed module execution: {str(e)}")


@router.get("/cleaned-lightcurve", summary="Retrieve smoothed, outlier-clipped photometry curves via GET.")
async def get_cleaned_lightcurve(TIC_ID: str = Query(..., description="Target TESS star catalog ID")) -> Dict[str, Any]:
    payload = AnalyzeRequest(TIC_ID=TIC_ID)
    return await post_cleaned_lightcurve(payload)


# -------------------------------------------------------------
# 4. POST & GET /periodogram
# -------------------------------------------------------------
@router.post("/periodogram", summary="Run BLS periodogram and return orbital search powers.")
async def post_periodogram(payload: AnalyzeRequest) -> Dict[str, Any]:
    try:
        time, flux, metadata = DatasetService.fetch_live_mast_data(tic_id=payload.TIC_ID, mission="TESS")
        clipped_time, cleaned_flux, _, _ = PreprocessingService.execute_pipeline(time=time, flux=flux)
        grid_periods, power_array, candidate_periods, detected_dips, plot_base64 = TransitService.run_box_least_squares(
            time=clipped_time,
            flux=cleaned_flux,
            min_period=0.5,
            max_period=20.0
        )
        return {
            "tic_id": payload.TIC_ID,
            "periods": grid_periods.tolist(),
            "power": power_array.tolist(),
            "candidate_periods": candidate_periods,
            "plot_base64": plot_base64
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed module execution: {str(e)}")


@router.get("/periodogram", summary="Run BLS periodogram and return orbital search powers via GET.")
async def get_periodogram(TIC_ID: str = Query(..., description="Target TESS star catalog ID")) -> Dict[str, Any]:
    payload = AnalyzeRequest(TIC_ID=TIC_ID)
    return await post_periodogram(payload)


# -------------------------------------------------------------
# 5. POST & GET /transit-curve
# -------------------------------------------------------------
@router.post("/transit-curve", summary="Formulate Kepler physical model fits and plots.")
async def post_transit_curve(payload: AnalyzeRequest) -> Dict[str, Any]:
    try:
        time, flux, metadata = DatasetService.fetch_live_mast_data(tic_id=payload.TIC_ID, mission="TESS")
        clipped_time, cleaned_flux, _, _ = PreprocessingService.execute_pipeline(time=time, flux=flux)
        _, _, candidate_periods, _, _ = TransitService.run_box_least_squares(time=clipped_time, flux=cleaned_flux)
        
        best_period = float(candidate_periods[0]) if candidate_periods else 10.0
        params = ParameterService.estimate_orbital_parameters(
            time=clipped_time,
            flux=cleaned_flux,
            initial_period=best_period
        )
        return {
            "tic_id": payload.TIC_ID,
            "parameters": {
                "orbital_period": float(params.get("orbital_period_days", best_period)),
                "transit_duration": float(params.get("transit_duration_hours", 3.0)),
                "transit_depth": float(params.get("transit_depth_ppm", 1200.0)),
                "planet_radius": float(params.get("planet_radius_earth", 11.2)),
                "stellar_radius": float(params.get("stellar_radius_solar", 1.0))
            },
            "transit_plot_base64": params.get("parameter_plot_base64", "")
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed module execution: {str(e)}")


@router.get("/transit-curve", summary="Formulate Kepler physical model fits and plots via GET.")
async def get_transit_curve(TIC_ID: str = Query(..., description="Target TESS star catalog ID")) -> Dict[str, Any]:
    payload = AnalyzeRequest(TIC_ID=TIC_ID)
    return await post_transit_curve(payload)


# -------------------------------------------------------------
# 6. POST & GET /results
# -------------------------------------------------------------
@router.post("/results", summary="Consolidated scientific pipeline report.")
async def post_results(payload: AnalyzeRequest) -> Dict[str, Any]:
    try:
        results = DashboardService.run_pipeline(tic_id=payload.TIC_ID)
        return results
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed module execution: {str(e)}")


@router.get("/results", summary="Consolidated scientific pipeline report via GET.")
async def get_results(TIC_ID: str = Query(..., description="Star target TIC ID")) -> Dict[str, Any]:
    payload = AnalyzeRequest(TIC_ID=TIC_ID)
    return await post_results(payload)
