"""
Continuous Evaluation
Regression detection, drift monitoring, and baseline tracking.
"""
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np


@dataclass
class Baseline:
    """Baseline evaluation for comparison."""
    baseline_id: str
    version: str
    timestamp: str
    metrics: Dict[str, float]
    metadata: Dict[str, Any]


@dataclass
class RegressionReport:
    """Report of detected regressions."""
    timestamp: str
    current_eval_id: str
    baseline_id: str
    regressions: List[Dict[str, Any]]
    severity: str  # low, medium, high, critical
    passed: bool


class BaselineManager:
    """Manage evaluation baselines."""
    
    def __init__(self, baselines_dir: Path = Path("./baselines")):
        self.baselines_dir = baselines_dir
        self.baselines_dir.mkdir(parents=True, exist_ok=True)
    
    def save_baseline(self, baseline: Baseline):
        """Save baseline for future comparisons."""
        baseline_path = self.baselines_dir / f"{baseline.baseline_id}.json"
        with open(baseline_path, 'w') as f:
            json.dump(asdict(baseline), f, indent=2)
    
    def load_baseline(self, baseline_id: str) -> Optional[Baseline]:
        """Load baseline by ID."""
        baseline_path = self.baselines_dir / f"{baseline_id}.json"
        
        if not baseline_path.exists():
            return None
        
        with open(baseline_path) as f:
            data = json.load(f)
        
        return Baseline(**data)
    
    def list_baselines(self) -> List[str]:
        """List all available baselines."""
        return [f.stem for f in self.baselines_dir.glob("*.json")]


class RegressionDetector:
    """Detect metric regressions compared to baseline."""
    
    def __init__(
        self,
        relative_threshold: float = 0.05,  # 5% relative drop
        absolute_threshold: float = 0.02   # 2% absolute drop
    ):
        self.relative_threshold = relative_threshold
        self.absolute_threshold = absolute_threshold
    
    def detect(
        self,
        current_metrics: Dict[str, float],
        baseline_metrics: Dict[str, float],
        current_eval_id: str,
        baseline_id: str
    ) -> RegressionReport:
        """
        Detect regressions by comparing current metrics to baseline.
        
        Returns:
            RegressionReport with detected regressions
        """
        regressions = []
        
        for metric_name, current_value in current_metrics.items():
            if metric_name not in baseline_metrics:
                continue
            
            baseline_value = baseline_metrics[metric_name]
            
            # Skip if baseline is zero
            if baseline_value == 0:
                continue
            
            # Calculate changes
            absolute_change = current_value - baseline_value
            relative_change = absolute_change / baseline_value
            
            # Detect regression (for metrics where higher is better)
            is_regression = False
            severity = "low"
            
            # Check if metric dropped significantly
            if relative_change < -self.relative_threshold or absolute_change < -self.absolute_threshold:
                is_regression = True
                
                # Determine severity
                if relative_change < -0.20:  # >20% drop
                    severity = "critical"
                elif relative_change < -0.10:  # >10% drop
                    severity = "high"
                elif relative_change < -0.05:  # >5% drop
                    severity = "medium"
                else:
                    severity = "low"
            
            if is_regression:
                regressions.append({
                    "metric": metric_name,
                    "baseline_value": baseline_value,
                    "current_value": current_value,
                    "absolute_change": absolute_change,
                    "relative_change": relative_change,
                    "severity": severity
                })
        
        # Overall severity
        if regressions:
            severities = [r['severity'] for r in regressions]
            if 'critical' in severities:
                overall_severity = 'critical'
            elif 'high' in severities:
                overall_severity = 'high'
            elif 'medium' in severities:
                overall_severity = 'medium'
            else:
                overall_severity = 'low'
        else:
            overall_severity = 'none'
        
        report = RegressionReport(
            timestamp=datetime.utcnow().isoformat(),
            current_eval_id=current_eval_id,
            baseline_id=baseline_id,
            regressions=regressions,
            severity=overall_severity,
            passed=len(regressions) == 0
        )
        
        return report


class DriftDetector:
    """Detect metric drift over time."""
    
    def __init__(self, window_size: int = 10):
        self.window_size = window_size
    
    def detect_drift(
        self,
        metric_history: List[Dict[str, float]],
        metric_name: str
    ) -> Dict[str, Any]:
        """
        Detect drift in metric over time.
        
        Args:
            metric_history: List of metric dicts over time
            metric_name: Name of metric to analyze
            
        Returns:
            Drift report with statistics
        """
        if len(metric_history) < 2:
            return {"drift_detected": False, "reason": "Insufficient history"}
        
        # Extract metric values
        values = [m.get(metric_name, 0) for m in metric_history]
        
        # Calculate statistics
        mean = np.mean(values)
        std = np.std(values)
        
        # Recent window
        recent_values = values[-self.window_size:]
        recent_mean = np.mean(recent_values)
        
        # Detect drift (recent mean differs significantly from overall mean)
        drift_detected = False
        if std > 0:
            z_score = abs(recent_mean - mean) / std
            drift_detected = z_score > 2.0  # 2 standard deviations
        
        # Trend analysis
        if len(values) >= 3:
            # Simple linear trend
            x = np.arange(len(values))
            coeffs = np.polyfit(x, values, 1)
            trend_slope = coeffs[0]
            trend_direction = "increasing" if trend_slope > 0 else "decreasing"
        else:
            trend_slope = 0
            trend_direction = "stable"
        
        return {
            "drift_detected": drift_detected,
            "metric": metric_name,
            "overall_mean": mean,
            "overall_std": std,
            "recent_mean": recent_mean,
            "trend_slope": trend_slope,
            "trend_direction": trend_direction,
            "num_samples": len(values)
        }


class ContinuousEvaluator:
    """Orchestrate continuous evaluation with regression and drift detection."""
    
    def __init__(
        self,
        baseline_manager: BaselineManager,
        regression_detector: RegressionDetector,
        drift_detector: DriftDetector
    ):
        self.baseline_manager = baseline_manager
        self.regression_detector = regression_detector
        self.drift_detector = drift_detector
        self.history: List[Dict[str, Any]] = []
    
    def evaluate_with_checks(
        self,
        current_metrics: Dict[str, float],
        current_eval_id: str,
        baseline_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate with regression and drift checks.
        
        Returns:
            Complete report with regression and drift analysis
        """
        report = {
            "eval_id": current_eval_id,
            "timestamp": datetime.utcnow().isoformat(),
            "metrics": current_metrics,
            "regression_check": None,
            "drift_check": {},
            "passed": True
        }
        
        # Regression check
        if baseline_id:
            baseline = self.baseline_manager.load_baseline(baseline_id)
            if baseline:
                regression_report = self.regression_detector.detect(
                    current_metrics,
                    baseline.metrics,
                    current_eval_id,
                    baseline_id
                )
                report["regression_check"] = asdict(regression_report)
                report["passed"] = report["passed"] and regression_report.passed
        
        # Add to history
        self.history.append({
            "eval_id": current_eval_id,
            "timestamp": report["timestamp"],
            "metrics": current_metrics
        })
        
        # Drift check (if enough history)
        if len(self.history) >= 3:
            for metric_name in current_metrics.keys():
                drift_report = self.drift_detector.detect_drift(
                    [h["metrics"] for h in self.history],
                    metric_name
                )
                report["drift_check"][metric_name] = drift_report
        
        return report
    
    def create_baseline_from_current(
        self,
        eval_id: str,
        metrics: Dict[str, float],
        version: str,
        metadata: Dict[str, Any] = None
    ) -> Baseline:
        """Create and save a new baseline."""
        baseline = Baseline(
            baseline_id=eval_id,
            version=version,
            timestamp=datetime.utcnow().isoformat(),
            metrics=metrics,
            metadata=metadata or {}
        )
        
        self.baseline_manager.save_baseline(baseline)
        return baseline
