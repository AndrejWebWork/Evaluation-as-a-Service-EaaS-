"""
Metrics Framework
Plug-in system for task-appropriate metrics with confidence intervals.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, log_loss
)


class Metric(ABC):
    """Base class for all metrics."""
    
    @abstractmethod
    def compute(self, predictions: Any, targets: Any, **kwargs) -> float:
        """Compute metric value."""
        pass
    
    def compute_with_confidence(
        self,
        predictions: Any,
        targets: Any,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        **kwargs
    ) -> Dict[str, float]:
        """Compute metric with confidence interval via bootstrapping."""
        n_samples = len(predictions)
        bootstrap_scores = []
        
        for _ in range(n_bootstrap):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            boot_preds = [predictions[i] for i in indices]
            boot_targets = [targets[i] for i in indices]
            score = self.compute(boot_preds, boot_targets, **kwargs)
            bootstrap_scores.append(score)
        
        bootstrap_scores = np.array(bootstrap_scores)
        alpha = 1 - confidence_level
        lower = np.percentile(bootstrap_scores, alpha/2 * 100)
        upper = np.percentile(bootstrap_scores, (1 - alpha/2) * 100)
        
        return {
            "value": self.compute(predictions, targets, **kwargs),
            "ci_lower": lower,
            "ci_upper": upper,
            "ci_width": upper - lower,
            "std": np.std(bootstrap_scores)
        }


class AccuracyMetric(Metric):
    """Classification accuracy."""
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        return accuracy_score(targets, predictions)


class F1Metric(Metric):
    """F1 score with support for binary and multi-class."""
    
    def __init__(self, average: str = 'weighted'):
        self.average = average
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        _, _, f1, _ = precision_recall_fscore_support(
            targets, predictions, average=self.average, zero_division=0
        )
        return f1


class ROCAUCMetric(Metric):
    """ROC-AUC for binary and multi-class classification."""
    
    def __init__(self, multi_class: str = 'ovr'):
        self.multi_class = multi_class
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        proba = kwargs.get('probabilities')
        if proba is None:
            return 0.0
        try:
            return roc_auc_score(targets, proba, multi_class=self.multi_class)
        except ValueError:
            return 0.0


class CalibrationMetric(Metric):
    """Expected Calibration Error (ECE) for probability calibration."""
    
    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        proba = kwargs.get('probabilities')
        if proba is None:
            return 0.0
        
        # For binary classification
        if len(proba.shape) == 1 or proba.shape[1] == 2:
            confidences = proba if len(proba.shape) == 1 else proba[:, 1]
            predictions_binary = (confidences > 0.5).astype(int)
        else:
            confidences = np.max(proba, axis=1)
            predictions_binary = np.argmax(proba, axis=1)
        
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        ece = 0.0
        
        for i in range(self.n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            
            if np.sum(in_bin) > 0:
                bin_accuracy = np.mean(predictions_binary[in_bin] == np.array(targets)[in_bin])
                bin_confidence = np.mean(confidences[in_bin])
                ece += np.sum(in_bin) / len(confidences) * np.abs(bin_accuracy - bin_confidence)
        
        return ece


class RMSEMetric(Metric):
    """Root Mean Squared Error for regression."""
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        return np.sqrt(mean_squared_error(targets, predictions))


class MAEMetric(Metric):
    """Mean Absolute Error for regression."""
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        return mean_absolute_error(targets, predictions)


class R2Metric(Metric):
    """R-squared for regression."""
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        return r2_score(targets, predictions)


class LatencyMetric(Metric):
    """Inference latency (milliseconds)."""
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        latencies = kwargs.get('latencies', [])
        return np.mean(latencies) * 1000 if latencies else 0.0


class ThroughputMetric(Metric):
    """Samples per second."""
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        latencies = kwargs.get('latencies', [])
        if not latencies:
            return 0.0
        return len(latencies) / np.sum(latencies)


class RobustnessMetric(Metric):
    """Robustness to input perturbations."""
    
    def compute(self, predictions: List, targets: List, **kwargs) -> float:
        perturbed_predictions = kwargs.get('perturbed_predictions', [])
        if not perturbed_predictions:
            return 1.0
        
        # Measure consistency between original and perturbed predictions
        consistency = np.mean([
            pred == pert_pred 
            for pred, pert_pred in zip(predictions, perturbed_predictions)
        ])
        return consistency


class MetricRegistry:
    """Registry for all available metrics."""
    
    _metrics = {
        'accuracy': AccuracyMetric,
        'f1': F1Metric,
        'f1_macro': lambda: F1Metric(average='macro'),
        'f1_micro': lambda: F1Metric(average='micro'),
        'roc_auc': ROCAUCMetric,
        'calibration_ece': CalibrationMetric,
        'rmse': RMSEMetric,
        'mae': MAEMetric,
        'r2': R2Metric,
        'latency_ms': LatencyMetric,
        'throughput': ThroughputMetric,
        'robustness': RobustnessMetric,
    }
    
    @classmethod
    def get(cls, metric_name: str) -> Metric:
        """Get metric instance by name."""
        if metric_name not in cls._metrics:
            raise ValueError(f"Unknown metric: {metric_name}")
        
        metric_class = cls._metrics[metric_name]
        return metric_class() if callable(metric_class) else metric_class
    
    @classmethod
    def register(cls, name: str, metric_class: type):
        """Register custom metric."""
        cls._metrics[name] = metric_class
    
    @classmethod
    def list_metrics(cls) -> List[str]:
        """List all available metrics."""
        return list(cls._metrics.keys())


def compute_metrics(
    predictions: Any,
    targets: Any,
    metric_names: List[str],
    with_confidence: bool = True,
    **kwargs
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Compute multiple metrics with optional confidence intervals.
    
    Returns:
        metrics: Dict of metric values
        details: Dict with confidence intervals and additional info
    """
    metrics = {}
    details = {'confidence_intervals': {}}
    
    for metric_name in metric_names:
        metric = MetricRegistry.get(metric_name)
        
        if with_confidence:
            result = metric.compute_with_confidence(predictions, targets, **kwargs)
            metrics[metric_name] = result['value']
            details['confidence_intervals'][metric_name] = {
                'lower': result['ci_lower'],
                'upper': result['ci_upper'],
                'width': result['ci_width'],
                'std': result['std']
            }
        else:
            metrics[metric_name] = metric.compute(predictions, targets, **kwargs)
    
    return metrics, details
