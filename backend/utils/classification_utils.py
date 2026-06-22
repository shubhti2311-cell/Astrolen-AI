import logging
import numpy as np
import pandas as pd
import io
import base64
from typing import Tuple, List, Dict, Any, Optional

logger = logging.getLogger("ClassificationUtils")

# =========================================================================
# BEGINNER LESSONS IN DEEP LEARNING & SIGNAL CLASSIFICATION:
#
# 1. WHAT IS CLASSIFICATION?
#    Classification is a branch of supervised machine learning where the goal is 
#    to train an AI model to assign a class label (such as "Planet Transit" or 
#    "Stellar Flare") to an incoming input data vector (such as a light curve).
#
# 2. WHY EXOPLANET DETECTION NEEDS CLASSIFICATION?
#    TESS and Kepler observe hundreds of thousands of stars. Ground stations 
#    receive millions of periodic "dips." But more than 95% of these dips are 
#    NOT exoplanets! They are caused by binary star systems crossing each other, 
#    instrument glitches, or starspots. Manual human sorting would take decades. 
#    An AI classifier filters through the noise in milliseconds, flag-pointing 
#    high-probability true planetary transits.
#
# 3. WHAT IS A CNN?
#    A Convolutional Neural Network (CNN) is a deep neural network that uses "kernels" 
#    (mathematical sliders) to detect local spatial or temporal patterns. In image recognition, 
#    CNNs detect edges, eyes, and shapes. In light-curve analysis, CNNs detect the sharp, 
#    box-like shapes of transit entries and exits, or the sharp exponential spikes of stellar flares.
#
# 4. WHY USE 1D CNN INSTEAD OF A NORMAL NEURAL NETWORK?
#    A fully-connected neural network (ANN) treats every point in a light-curve as independent, 
#    forgetting chronological relationships. This makes it highly sensitive to horizontal shifts. 
#    A 1D CNN runs a mathematical filter along the time axis, which makes it "translation invariant." 
#    Whether a transit occurs at the beginning, middle, or end of the light curve, the 1D CNN will 
#    detect it equally well!
#
# 5. WHY TRANSIT SIGNALS CAN LOOK SIMILAR:
#    Eclipsing binary stars (two stars orbiting each other) can create symmetrical periodic dips 
#    that look almost identical to giant exoplanets! False positives, instrument telemetry gaps, 
#    and stellar noise can also mock exoplanet transits. A 1D CNN evaluates subtle features, 
#    such as transit symmetry, egress slope, and floor flatness, to distinguish between them.
#
# 6. WHY CLASS IMBALANCE IS A SEVERE PROBLEM:
#    In orbital surveys, we might have 10,000 "False Positive" examples and only 100 actual "Planet 
#    Transit" examples. If we trained a generic classifier directly on this raw data, the model 
#    would quickly learn that it can achieve 99% accuracy simply by predicting "False Positive" for 
#    every single input, without ever learning how to recognize a real planet! SMOTE (Synthetic 
#    Minority Over-sampling Technique) solves this by mathematically interpolating between the existing 
#    rare planet curves to create realistic new synthetic examples, balancing our dataset!
# =========================================================================


class AstroDataPrep:
    """Handles parsing, reshaping, and normalizing light curve inputs for the convolutional layers."""

    @staticmethod
    def resample_flux(flux: np.ndarray, target_length: int = 200) -> np.ndarray:
        """
        Smoothly interpolates a light curve to a fixed dimensional grid.
        All input curves must have identical dimensions before submitting to 1D CNN layers.
        """
        if len(flux) == 0:
            raise ValueError("Input flux sequence is empty.")
        
        # Linearly interpolate flux indexes to target length
        xp = np.linspace(0, 1, len(flux))
        x_new = np.linspace(0, 1, target_length)
        resampled = np.interp(x_new, xp, flux)
        return resampled

    @staticmethod
    def normalize_for_cnn(flux: np.ndarray) -> np.ndarray:
        """
        Applies standard Z-score statistical normalization: (x - mean) / std.
        Ensures signal variations are scale-invariant, focusing on shape and features.
        """
        mean_val = np.nanmean(flux)
        std_val = np.nanstd(flux)
        
        if std_val < 1e-9:
            return np.zeros_like(flux)
            
        return (flux - mean_val) / std_val


class SMOTEBalancer:
    """Resolves severe class inequalities via Synthetic Minority Over-sampling (SMOTE)."""

    @staticmethod
    def balance_samples(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Balances multi-class astronomical vectors.
        Attempts to load imbalanced-learn 'SMOTE'. If not preloaded, deploys
        a standard numpy-based interpolation emulator.
        
        Inputs:X of shape (n_samples, feature_dim), y of shape (n_samples,) containing integer indices.
        """
        logger.info(f"Targeting dataset balancing. Initial sample counts: {len(X)}")
        
        if len(X) < 10:
            logger.warning("Dataset too tiny for active SMOTE oversampling. Returning original data.")
            return X, y

        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42, k_neighbors=min(3, len(X) // 4))
            X_balanced, y_balanced = smote.fit_resample(X, y)
            logger.info(f"Oversampling completed via SMOTE. Balanced sample size: {len(X_balanced)}")
            return X_balanced, y_balanced
            
        except ImportError:
            logger.warning("imblearn.over_sampling.SMOTE not loaded. Activating high-fidelity custom SMOTE emulator.")
            
            # --- CUSTOM NUMPY SMOTE EMULATOR ---
            # Group instances by class, find the maximum class size, and interpolate minority entries.
            unique_classes, counts = np.unique(y, return_counts=True)
            max_count = np.max(counts)
            
            X_balanced_list = [X]
            y_balanced_list = [y]
            
            for cls in unique_classes:
                cls_indices = np.where(y == cls)[0]
                cls_samples = X[cls_indices]
                current_count = len(cls_samples)
                
                if current_count < max_count:
                    needed = max_count - current_count
                    synthetic_samples = []
                    
                    for _ in range(needed):
                        # Pick a random sample from this class
                        base_idx = np.random.choice(cls_indices)
                        base_val = X[base_idx]
                        
                        # Find closest neighbor from the same class (excluding itself)
                        other_indices = cls_indices[cls_indices != base_idx]
                        if len(other_indices) > 0:
                            distances = np.linalg.norm(X[other_indices] - base_val, axis=1)
                            neighbor_idx = other_indices[np.argmin(distances)]
                            neighbor_val = X[neighbor_idx]
                            
                            # Interpolate synthetic points linearly
                            alpha = np.random.uniform(0.0, 1.0)
                            synthetic = base_val + alpha * (neighbor_val - base_val)
                        else:
                            # If only one item exists, inject minor random gaussian jitter
                            synthetic = base_val + np.random.normal(0.0, 0.02, size=base_val.shape)
                            
                        synthetic_samples.append(synthetic)
                        
                    X_balanced_list.append(np.array(synthetic_samples))
                    y_balanced_list.append(np.full(needed, cls))
                    
            X_balanced = np.concatenate(X_balanced_list, axis=0)
            y_balanced = np.concatenate(y_balanced_list, axis=0)
            
            logger.info(f"Oversampling completed via custom SMOTE. Total Balanced samples: {len(X_balanced)}")
            return X_balanced, y_balanced


class CNNModelBuilder:
    """Builds and compiles the TensorFlow/Keras 1D-CNN framework with full type hint assertions."""

    @staticmethod
    def build_1d_cnn_model(input_shape: Tuple[int, int], num_classes: int = 4) -> Any:
        """
        Creates a sequential Keras model with the following architecture:
        Input Layer -> Conv1D -> ReLU -> MaxPooling -> Conv1D -> ReLU -> Flatten -> Dense -> Dropout -> Softmax Output
        """
        logger.info(f"Assembling 1D Convolutional Neural Network with input shape: {input_shape}")
        
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Input, Activation
            
            model = Sequential([
                Input(shape=input_shape),
                
                # First Layer block
                Conv1D(filters=32, kernel_size=5, padding="same"),
                Activation("relu"),
                MaxPooling1D(pool_size=2),
                
                # Second Layer block
                Conv1D(filters=64, kernel_size=5, padding="same"),
                Activation("relu"),
                MaxPooling1D(pool_size=2),
                
                # Flatten and Dense layers
                Flatten(),
                Dense(128, activation="relu"),
                Dropout(0.3),
                
                # Output probabilities distribution
                Dense(num_classes, activation="softmax")
            ])
            
            # Use Adam optimizer with Categorical Crossentropy for multi-class classification
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )
            
            logger.info("CNN Model compiled successfully.")
            return model
        except Exception as e:
            logger.error(f"Failed to compile TensorFlow Keras deep model: {str(e)}", exc_info=True)
            raise RuntimeError(f"Keras compilation failure: {str(e)}")


class VisualizationGenerator:
    """Produces beautiful scientific diagnostic charts representing model metrics."""

    @staticmethod
    def generate_training_and_confusion_visuals(
        accuracy_history: List[float],
        loss_history: List[float],
        val_accuracy_history: List[float],
        val_loss_history: List[float],
        confusion_matrix: np.ndarray,
        classes: List[str]
    ) -> str:
        """
        Generates 3 charts side-by-side:
        1. Training vs Validation Accuracy Graph
        2. Training vs Validation Loss Graph
        3. Super Beautiful Normalized Confusion Matrix
        
        Returns Base64 encoded PNG representation.
        """
        logger.info("Generating training accuracy, loss, and confusion matrix visual summary.")
        try:
            import matplotlib
            matplotlib.use('Agg') # Safe headless backend
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=100)
            
            # Chart 1: Accuracy History
            epochs = range(1, len(accuracy_history) + 1)
            axes[0].plot(epochs, accuracy_history, color="#2ecc71", marker="o", lw=2, label="Train Accuracy")
            axes[0].plot(epochs, val_accuracy_history, color="#27ae60", linestyle="--", marker="x", lw=2, label="Val Accuracy")
            axes[0].set_title("CNN Classification Accuracy", fontsize=11, fontweight="bold", color="#2c3e50")
            axes[0].set_xlabel("Epochs", fontsize=9)
            axes[0].set_ylabel("Accuracy", fontsize=9)
            axes[0].grid(True, linestyle=":", alpha=0.5)
            axes[0].legend(loc="lower right", frameon=True)
            
            # Chart 2: Loss History
            axes[1].plot(epochs, loss_history, color="#e74c3c", marker="o", lw=2, label="Train Loss")
            axes[1].plot(epochs, val_loss_history, color="#c0392b", linestyle="--", marker="x", lw=2, label="Val Loss")
            axes[1].set_title("CNN Loss Path", fontsize=11, fontweight="bold", color="#2c3e50")
            axes[1].set_xlabel("Epochs", fontsize=9)
            axes[1].set_ylabel("Binary Crossentropy Loss", fontsize=9)
            axes[1].grid(True, linestyle=":", alpha=0.5)
            axes[1].legend(loc="upper right", frameon=True)
            
            # Chart 3: Confusion Matrix
            # Normalize confusion matrix
            row_sums = confusion_matrix.sum(axis=1, keepdims=True)
            normalized_matrix = np.divide(confusion_matrix, row_sums, out=np.zeros_like(confusion_matrix, dtype=float), where=row_sums!=0)
            
            sns.heatmap(
                normalized_matrix, 
                annot=confusion_matrix, 
                fmt="d", 
                cmap="Blues", 
                xticklabels=classes, 
                yticklabels=classes,
                ax=axes[2],
                cbar=False,
                annot_kws={"size": 12, "weight": "bold"}
            )
            axes[2].set_title("AstroLens CNN-Classifier Confusion Matrix", fontsize=11, fontweight="bold", color="#2c3e50")
            axes[2].set_xlabel("Predicted Label Class", fontsize=9)
            axes[2].set_ylabel("True Groundtruth Class", fontsize=9)
            
            plt.tight_layout()
            
            # Save to Base64
            buf = io.BytesIO()
            plt.savefig(buf, format="png", bbox_inches="tight")
            buf.seek(0)
            base64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
            plt.close(fig)
            
            return f"data:image/png;base64,{base64_str}"
            
        except Exception as e:
            logger.error(f"Failed compiling validation visual sheets: {str(e)}", exc_info=True)
            return ""
