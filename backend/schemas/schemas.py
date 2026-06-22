from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any

# ==========================================
# Schema definitions for AstroLens AI
# Pydantic is used for strict data validation
# and auto-generating API documentation.
# ==========================================

class FetchDataRequest(BaseModel):
    """Input parameters for fetching astronomical light curves."""
    TIC_ID: str = Field(..., description="TESS Input Catalog ID, e.g., '307210830'")
    mission: str = Field("TESS", description="Mission name, e.g., 'TESS' or 'Kepler'")

    model_config = {
        "json_schema_extra": {
            "example": {
                "TIC_ID": "307210830",
                "mission": "TESS"
            }
        }
    }


class FetchDataResponse(BaseModel):
    """Output containing parsed Raw Light Curve arrays."""
    tic_id: str
    mission: str
    time: List[float] = Field(..., description="Barycentric Julian Date (BJD) time array")
    flux: List[float] = Field(..., description="Normalized relative flux intensity")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Stellar properties (Radius, Temp, etc.)")


class PreprocessRequest(BaseModel):
    """Input raw arrays to clean using filtering techniques."""
    time: List[float]
    flux: List[float]
    window_length: Optional[int] = Field(15, description="Savitzky-Golay filtering window (must be odd)")
    polyorder: Optional[int] = Field(3, description="Savitzky-Golay polynomial fitting order")
    sigma: Optional[float] = Field(3.0, description="Standard deviations for outlier sigma-clipping")


class PreprocessResponse(BaseModel):
    """Cleaned light curve outputs from filters."""
    time: List[float] = Field(..., description="Filtered timestamp array")
    raw_flux: List[float] = Field(..., description="Unmodified original relative flux")
    cleaned_flux: List[float] = Field(..., description="Smoothed, noise-filtered, outlier-clipped flux")
    outliers_removed: int = Field(..., description="Total count of extreme data spikes cropped")
    comparison_plot_base64: Optional[str] = Field(None, description="Matplotlib raw vs cleaned comparison plot image as a base64 encoded string")


class DetectTransitsRequest(BaseModel):
    """Cleaned arrays to hunt for periodic transit dips."""
    time: List[float]
    flux: List[float]
    min_period: Optional[float] = Field(0.5, description="Minimum search period in days")
    max_period: Optional[float] = Field(20.0, description="Maximum search period in days")


class TransitDetail(BaseModel):
    """A single detected transit event interval."""
    epoch: float = Field(..., description="Timestamp center of the first transit dip")
    period: float = Field(..., description="Calculated orbital repetition period in days")
    depth_ppm: float = Field(..., description="Transit Dip Depth in Parts-Per-Million")
    duration_hours: float = Field(..., description="Ingress-to-egress transit duration")


class DetectTransitsResponse(BaseModel):
    """Box Least Squares periodogram outcome."""
    periods: List[float] = Field(..., description="Evaluated trial periods array")
    power: List[float] = Field(..., description="BLS power value at each trial period")
    candidate_periods: List[float] = Field(..., description="Top 3 likely exoplanetary periods")
    detected_dips: List[TransitDetail] = Field(..., description="Details of matched periodic transits")
    transit_plot_base64: Optional[str] = Field(None, description="Matplotlib base64 string combining periodogram and highlighted transit visual")


class ClassifyRequest(BaseModel):
    """Input light curve segments for deep learning 1D-CNN categorization."""
    flux: List[float] = Field(..., description="1D cleaned flux array (typically phase-folded or binned to fixed length like 200/500)")


class ClassifyResponse(BaseModel):
    """Categorization outcome and soft-max probabilities."""
    prediction: str = Field(..., description="Primary prediction: 'Planet Transit', 'Eclipsing Binary', 'Stellar Flare', or 'False Positive'")
    probabilities: Dict[str, float] = Field(..., description="Softmax probabilities for each category class")
    explanation: Optional[str] = Field(None, description="Expert explanation summarizing classification insights")
    classification_plot_base64: Optional[str] = Field(None, description="Base64 encoded matplotlib validation performance graphs")


class DynamicParamsRequest(BaseModel):
    """Data inputs to fit an orbit model."""
    time: List[float]
    flux: List[float]
    initial_period: float = Field(..., description="Seed period in days for the orbital fitter")


class EstimateParametersResponse(BaseModel):
    """Calculated orbital properties generated from light-curve fitting."""
    orbital_period_days: float = Field(..., description="Perfected orbital period")
    transit_duration_hours: float = Field(..., description="Observed transit duration")
    transit_depth_ppm: float = Field(..., description="Estimated depth of dip")
    planet_radius_earth: float = Field(..., description="Estimated planetary radius in Earth radii")
    stellar_radius_solar: float = Field(..., description="Estimated home star radius in Solar radii")
    signal_to_noise_ratio: float = Field(..., description="Signal-to-Noise Ratio (SNR) of transit detection")
    parameter_plot_base64: Optional[str] = Field(None, description="Base64 encoded diagnostic plots representing physical models and posteriors")
    uncertainty: Optional[Dict[str, float]] = Field(None, description="Standard deviations derived from the converged Markov Chain Monte Carlo parameters")


class ConfidenceScoreRequest(BaseModel):
    """Model properties to run Bayesian uncertainty analysis."""
    predictions_matrix: List[List[float]] = Field(..., description="Batch of inference vectors generated under Monte Carlo dropout layers")


class ConfidenceScoreResponse(BaseModel):
    """Bayesian model uncertainty diagnostics."""
    confidence_percentage: float = Field(..., description="Bayesian model certainty score (0% to 100%)")
    uncertainty_interval: List[float] = Field(..., description="Uncertainty lower and upper bound [lower, upper]")
    explanation: str = Field(..., description="Human-digestible confidence diagnostics summary")
    predicted_class: Optional[str] = Field(None, description="The predicted class name")
    confidence_score: Optional[float] = Field(None, description="Confidence score percentage")
    uncertainty: Optional[float] = Field(None, description="Prediction standard deviation/uncertainty value")
    signal_to_noise_ratio: Optional[float] = Field(None, description="Signal-to-noise ratio estimate")
    confidence_interval: Optional[Dict[str, float]] = Field(None, description="Lower and upper bounds")
    confidence_plot_base64: Optional[str] = Field(None, description="Base64 encoded diagnostic plots representing MC Dropout distribution density studies")


class AnalysisResult(BaseModel):
    """Consolidated report on a target TIC ID."""
    tic_id: str
    mission: str
    raw_data_points: int
    is_exoplanet_candidate: bool
    classification: str
    confidence: float
    orbital_parameters: Optional[EstimateParametersResponse] = None
    historical_notes: str


# ==========================================
# New schemas for the combined /analyze pipeline
# ==========================================

class DatasetOutput(BaseModel):
    time: List[float]
    flux: List[float]


class PreprocessingOutput(BaseModel):
    cleaned_flux: List[float]


class TransitDetectionOutput(BaseModel):
    best_period: float


class ClassificationOutput(BaseModel):
    prediction_class: str = Field(..., alias="class", description="The predicted class name, e.g., 'Planet Transit'")
    probabilities: Dict[str, float]

    model_config = {
        "populate_by_name": True
    }


class ParametersOutput(BaseModel):
    orbital_period: float
    transit_duration: float
    transit_depth: float


class ConfidenceOutput(BaseModel):
    confidence_score: float
    uncertainty: float
    signal_to_noise_ratio: float


class AnalyzeRequest(BaseModel):
    TIC_ID: str = Field(..., description="TESS Input Catalog ID, e.g., '307210830'")

    @field_validator("TIC_ID", mode="before")
    @classmethod
    def validate_tic_id(cls, v: Any) -> str:
        clean_v = str(v).strip().strip("TIC").strip()
        if not clean_v or not clean_v.isdigit():
            raise ValueError("TIC ID must be a numeric integer value (such as 307210830).")
        return clean_v


class AnalyzeResponse(BaseModel):
    dataset: DatasetOutput
    preprocessing: PreprocessingOutput
    transit_detection: TransitDetectionOutput
    classification: ClassificationOutput
    parameters: ParametersOutput
    confidence: ConfidenceOutput

