"""
Core Evaluation Engine
Provides the foundation for all evaluation operations with full auditability.
"""
import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import uuid


@dataclass
class EvaluationConfig:
    """Versioned, auditable evaluation configuration."""
    eval_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    target_type: str = "model"  # model, prompt, agent, pipeline
    task_type: str = "classification"  # classification, regression, generation, etc.
    metrics: List[str] = field(default_factory=list)
    dataset_id: str = ""
    baseline_id: Optional[str] = None
    threshold_config: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def compute_hash(self) -> str:
        """Deterministic hash for reproducibility."""
        config_str = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()


@dataclass
class EvaluationResult:
    """Complete evaluation result with full provenance."""
    eval_id: str
    config_hash: str
    timestamp: str
    metrics: Dict[str, float]
    metric_details: Dict[str, Any] = field(default_factory=dict)
    samples_evaluated: int = 0
    duration_seconds: float = 0.0
    passed: bool = True
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def save(self, path: Path):
        """Save result with full auditability."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class EvaluationEngine:
    """
    Core evaluation engine with reproducibility guarantees.
    Orchestrates metrics, datasets, and evaluators.
    """
    
    def __init__(self, results_dir: Path = Path("./eval_results")):
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    def evaluate(
        self,
        target: Any,
        config: EvaluationConfig,
        dataset: Any,
        evaluator: Any
    ) -> EvaluationResult:
        """
        Execute evaluation with full traceability.
        
        Args:
            target: Model, prompt, agent, or pipeline to evaluate
            config: Evaluation configuration
            dataset: Evaluation dataset
            evaluator: Domain-specific evaluator
            
        Returns:
            Complete evaluation result with provenance
        """
        start_time = time.time()
        config_hash = config.compute_hash()
        
        # Execute evaluation
        metrics, details = evaluator.evaluate(target, dataset, config.metrics)
        
        # Check thresholds
        passed = self._check_thresholds(metrics, config.threshold_config)
        warnings = self._generate_warnings(metrics, details)
        
        # Create result
        result = EvaluationResult(
            eval_id=config.eval_id,
            config_hash=config_hash,
            timestamp=datetime.utcnow().isoformat(),
            metrics=metrics,
            metric_details=details,
            samples_evaluated=len(dataset) if hasattr(dataset, '__len__') else 0,
            duration_seconds=time.time() - start_time,
            passed=passed,
            warnings=warnings,
            metadata=config.metadata
        )
        
        # Save for auditability
        result_path = self.results_dir / f"{config.eval_id}.json"
        result.save(result_path)
        
        return result
    
    def _check_thresholds(
        self,
        metrics: Dict[str, float],
        thresholds: Dict[str, float]
    ) -> bool:
        """Check if metrics meet threshold requirements."""
        for metric_name, threshold in thresholds.items():
            if metric_name in metrics:
                if metrics[metric_name] < threshold:
                    return False
        return True
    
    def _generate_warnings(
        self,
        metrics: Dict[str, float],
        details: Dict[str, Any]
    ) -> List[str]:
        """Generate warnings for potential issues."""
        warnings = []
        
        # Check for suspiciously perfect metrics
        if any(v >= 0.999 for v in metrics.values()):
            warnings.append("Near-perfect metrics detected - check for data leakage")
        
        # Check for metric instability
        if 'confidence_intervals' in details:
            for metric, ci in details['confidence_intervals'].items():
                if ci['width'] > 0.1:
                    warnings.append(f"High uncertainty in {metric}: CI width = {ci['width']:.3f}")
        
        return warnings
    
    def compare_to_baseline(
        self,
        current_result: EvaluationResult,
        baseline_id: str
    ) -> Dict[str, Any]:
        """Compare current evaluation to baseline."""
        baseline_path = self.results_dir / f"{baseline_id}.json"
        
        if not baseline_path.exists():
            return {"error": "Baseline not found"}
        
        with open(baseline_path) as f:
            baseline = json.load(f)
        
        comparison = {
            "baseline_id": baseline_id,
            "current_id": current_result.eval_id,
            "metric_changes": {},
            "regression_detected": False
        }
        
        for metric, current_value in current_result.metrics.items():
            if metric in baseline['metrics']:
                baseline_value = baseline['metrics'][metric]
                change = current_value - baseline_value
                pct_change = (change / baseline_value * 100) if baseline_value != 0 else 0
                
                comparison['metric_changes'][metric] = {
                    "baseline": baseline_value,
                    "current": current_value,
                    "absolute_change": change,
                    "percent_change": pct_change
                }
                
                # Detect regression (>5% drop)
                if pct_change < -5:
                    comparison['regression_detected'] = True
        
        return comparison
