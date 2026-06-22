from sqlalchemy import Column, Integer, String, Float, Boolean, ForeignKey, DateTime
from sqlalchemy.orm import declarative_base, relationship
import datetime

Base = declarative_base()


class TargetSystem(Base):
    """
    SQLAlchemy model representing a target celestial star observed by missions (TESS / Kepler).
    Stores key physical stellar coordinates, temperatures, and catalog listings.
    """
    __tablename__ = "target_systems"

    id = Column(Integer, primary_key=True, index=True)
    tic_id = Column(String(50), unique=True, nullable=False, index=True)
    mission = Column(String(20), default="TESS")
    star_name = Column(String(100), nullable=True)
    stellar_radius_solar = Column(Float, nullable=True)
    stellar_temp_k = Column(Integer, nullable=True)
    tess_magnitude = Column(Float, nullable=True)
    historical_notes = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    # Relationship to historical analysis runs
    analysis_history = relationship("PipelineAnalysis", back_populates="target_system", cascade="all, delete-orphan")


class PipelineAnalysis(Base):
    """
    SQLAlchemy model representing a finished exoplanet discovery pipeline run.
    Stores optimal orbital parameters, 1D-CNN class indices, and Bayesian certainty scores.
    """
    __tablename__ = "pipeline_analyses"

    id = Column(Integer, primary_key=True, index=True)
    target_system_id = Column(Integer, ForeignKey("target_systems.id", ondelete="CASCADE"), nullable=False)
    
    # 1D-CNN outcome parameters
    prediction_class = Column(String(50), nullable=False)  # e.g., 'Planet Transit', 'Stellar Flare'
    confidence_score = Column(Float, nullable=False)       # certainty percentage
    uncertainty_spread = Column(Float, nullable=False)     # standard deviation
    signal_to_noise_ratio = Column(Float, nullable=True)

    # Fitted Kepler geometries
    orbital_period_days = Column(Float, nullable=False)
    transit_duration_hours = Column(Float, nullable=True)
    transit_depth_ppm = Column(Float, nullable=True)
    planet_radius_earth = Column(Float, nullable=True)

    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    # Bidirectional ORM relations
    target_system = relationship("TargetSystem", back_populates="analysis_history")
