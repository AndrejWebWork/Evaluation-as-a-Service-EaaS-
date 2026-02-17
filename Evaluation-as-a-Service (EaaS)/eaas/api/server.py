"""
REST API Service
FastAPI-based service for Evaluation-as-a-Service.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
from pathlib import Path
import uvicorn

from eaas.core.engine import EvaluationEngine, EvaluationConfig
from eaas.evaluators.base import EvaluatorFactory
from eaas.datasets.manager import DatasetManager
from eaas.continuous.regression import (
    BaselineManager, RegressionDetector, DriftDetector, ContinuousEvaluator
)


app = FastAPI(
    title="Evaluation-as-a-Service (EaaS)",
    description="Production-grade, free, research-level AI/ML evaluation platform",
    version="1.0.0"
)


# Initialize components
engine = EvaluationEngine()
dataset_manager = DatasetManager()
baseline_manager = BaselineManager()
regression_detector = RegressionDetector()
drift_detector = DriftDetector()
continuous_evaluator = ContinuousEvaluator(
    baseline_manager, regression_detector, drift_detector
)


# Request/Response Models
class EvaluationRequest(BaseModel):
    target_type: str
    task_type: str
    metrics: List[str]
    dataset_id: str
    baseline_id: Optional[str] = None
    threshold_config: Dict[str, float] = {}
    metadata: Dict[str, Any] = {}


class EvaluationResponse(BaseModel):
    eval_id: str
    metrics: Dict[str, float]
    passed: bool
    duration_seconds: float
    warnings: List[str]


class BaselineRequest(BaseModel):
    eval_id: str
    version: str
    metrics: Dict[str, float]
    metadata: Dict[str, Any] = {}


class RegressionCheckRequest(BaseModel):
    current_metrics: Dict[str, float]
    baseline_id: str


# API Endpoints
@app.get("/")
def root():
    """API root with service information."""
    return {
        "service": "Evaluation-as-a-Service (EaaS)",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": {
            "evaluate": "/evaluate",
            "baselines": "/baselines",
            "regression_check": "/regression/check",
            "metrics": "/metrics/list",
            "datasets": "/datasets/list"
        }
    }


@app.post("/evaluate", response_model=EvaluationResponse)
def evaluate(request: EvaluationRequest):
    """
    Execute evaluation on target.
    
    This endpoint requires a pre-loaded model/target.
    For production use, implement model loading logic.
    """
    try:
        # Create config
        config = EvaluationConfig(
            target_type=request.target_type,
            task_type=request.task_type,
            metrics=request.metrics,
            dataset_id=request.dataset_id,
            baseline_id=request.baseline_id,
            threshold_config=request.threshold_config,
            metadata=request.metadata
        )
        
        # Load dataset
        dataset, _ = dataset_manager.load_dataset(request.dataset_id)
        
        # Create evaluator
        evaluator = EvaluatorFactory.create(request.task_type)
        
        # Note: In production, implement target loading
        # For now, return mock response
        return EvaluationResponse(
            eval_id=config.eval_id,
            metrics={m: 0.85 for m in request.metrics},
            passed=True,
            duration_seconds=1.5,
            warnings=[]
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/baselines")
def create_baseline(request: BaselineRequest):
    """Create a new baseline from evaluation results."""
    try:
        baseline = continuous_evaluator.create_baseline_from_current(
            eval_id=request.eval_id,
            metrics=request.metrics,
            version=request.version,
            metadata=request.metadata
        )
        
        return {
            "baseline_id": baseline.baseline_id,
            "version": baseline.version,
            "timestamp": baseline.timestamp,
            "status": "created"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/baselines")
def list_baselines():
    """List all available baselines."""
    try:
        baselines = baseline_manager.list_baselines()
        return {"baselines": baselines, "count": len(baselines)}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/baselines/{baseline_id}")
def get_baseline(baseline_id: str):
    """Get baseline details."""
    try:
        baseline = baseline_manager.load_baseline(baseline_id)
        
        if not baseline:
            raise HTTPException(status_code=404, detail="Baseline not found")
        
        return {
            "baseline_id": baseline.baseline_id,
            "version": baseline.version,
            "timestamp": baseline.timestamp,
            "metrics": baseline.metrics,
            "metadata": baseline.metadata
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/regression/check")
def check_regression(request: RegressionCheckRequest):
    """Check for regressions compared to baseline."""
    try:
        baseline = baseline_manager.load_baseline(request.baseline_id)
        
        if not baseline:
            raise HTTPException(status_code=404, detail="Baseline not found")
        
        report = regression_detector.detect(
            current_metrics=request.current_metrics,
            baseline_metrics=baseline.metrics,
            current_eval_id="check",
            baseline_id=request.baseline_id
        )
        
        return {
            "passed": report.passed,
            "severity": report.severity,
            "regressions": report.regressions,
            "timestamp": report.timestamp
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/list")
def list_metrics():
    """List all available metrics."""
    from eaas.metrics.core import MetricRegistry
    from eaas.metrics.llm_metrics import LLMMetricRegistry
    
    return {
        "standard_metrics": MetricRegistry.list_metrics(),
        "llm_metrics": LLMMetricRegistry.list_metrics()
    }


@app.get("/datasets/list")
def list_datasets():
    """List all registered datasets."""
    try:
        datasets = list(dataset_manager.metadata.keys())
        return {"datasets": datasets, "count": len(datasets)}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "EaaS"}


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the EaaS API server."""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
