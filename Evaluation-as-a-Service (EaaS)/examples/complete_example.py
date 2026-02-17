"""
Complete EaaS Example
Demonstrates full evaluation pipeline with all features.
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from eaas.core.engine import EvaluationEngine, EvaluationConfig
from eaas.evaluators.base import EvaluatorFactory
from eaas.datasets.manager import DatasetManager, DatasetMetadata
from eaas.continuous.regression import (
    BaselineManager, RegressionDetector, DriftDetector, ContinuousEvaluator
)
from eaas.security.safeguards import SecurityAuditor
from datetime import datetime


def main():
    print("=" * 70)
    print("Evaluation-as-a-Service (EaaS) - Complete Example")
    print("=" * 70)
    
    # Dataset Preparation
    print("\n[1] Dataset Preparation")
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"[OK] Generated dataset: {len(X_train)} train, {len(X_test)} test samples")
    
    # Model Training
    print("\n[2] Model Training - Baseline v1.0")
    model_v1 = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
    model_v1.fit(X_train, y_train)
    print("[OK] Baseline model trained")
    
    # Evaluation
    print("\n[3] Baseline Evaluation")
    config_v1 = EvaluationConfig(
        target_type="model",
        task_type="classification",
        metrics=["accuracy", "f1", "roc_auc"],
        dataset_id="test_v1",
        threshold_config={"accuracy": 0.80, "f1": 0.75}
    )
    
    engine = EvaluationEngine()
    evaluator = EvaluatorFactory.create("classification")
    result_v1 = engine.evaluate(model_v1, config_v1, (X_test, y_test), evaluator)
    
    print(f"[OK] Evaluation: {result_v1.eval_id}")
    for metric, value in result_v1.metrics.items():
        print(f"  {metric}: {value:.4f}")
    print(f"  Passed: {'PASS' if result_v1.passed else 'FAIL'}")
    
    # Create Baseline
    print("\n[4] Create Baseline")
    baseline_manager = BaselineManager()
    continuous_eval = ContinuousEvaluator(
        baseline_manager,
        RegressionDetector(),
        DriftDetector()
    )
    baseline = continuous_eval.create_baseline_from_current(
        result_v1.eval_id, result_v1.metrics, "1.0.0"
    )
    print(f"[OK] Baseline created: {baseline.baseline_id}")
    
    # New Model
    print("\n[5] Train Improved Model v2.0")
    model_v2 = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
    model_v2.fit(X_train, y_train)
    print("[OK] New model trained")
    
    # Evaluate with Regression Check
    print("\n[6] Evaluate with Regression Check")
    config_v2 = EvaluationConfig(
        target_type="model",
        task_type="classification",
        metrics=["accuracy", "f1", "roc_auc"],
        dataset_id="test_v1",
        baseline_id=baseline.baseline_id
    )
    result_v2 = engine.evaluate(model_v2, config_v2, (X_test, y_test), evaluator)
    
    comparison = engine.compare_to_baseline(result_v2, baseline.baseline_id)
    print(f"[OK] Regression detected: {comparison['regression_detected']}")
    for metric, changes in comparison['metric_changes'].items():
        print(f"  {metric}: {changes['baseline']:.4f} -> {changes['current']:.4f} "
              f"({changes['percent_change']:+.2f}%)")
    
    print("\n" + "=" * 70)
    print("EaaS Example Completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
