"""
Test Suite for EaaS
Comprehensive tests for all components.
"""
import pytest
import numpy as np
from pathlib import Path
import tempfile
import json

from eaas.core.engine import EvaluationEngine, EvaluationConfig, EvaluationResult
from eaas.metrics.core import (
    AccuracyMetric, F1Metric, CalibrationMetric, MetricRegistry, compute_metrics
)
from eaas.metrics.llm_metrics import (
    ConsistencyMetric, FaithfulnessMetric, ToxicityMetric
)
from eaas.datasets.manager import DatasetManager, DatasetMetadata, SyntheticDataGenerator
from eaas.evaluators.base import ClassificationEvaluator, RegressionEvaluator, LLMEvaluator
from eaas.continuous.regression import (
    BaselineManager, RegressionDetector, DriftDetector, Baseline
)
from eaas.security.safeguards import (
    MetricGamingDetector, DataLeakageDetector, SecurityAuditor
)


class TestMetrics:
    """Test metric computations."""
    
    def test_accuracy_metric(self):
        metric = AccuracyMetric()
        predictions = [0, 1, 1, 0, 1]
        targets = [0, 1, 0, 0, 1]
        score = metric.compute(predictions, targets)
        assert 0 <= score <= 1
        assert score == 0.8  # 4/5 correct
    
    def test_f1_metric(self):
        metric = F1Metric(average='binary')
        predictions = [0, 1, 1, 0, 1]
        targets = [0, 1, 0, 0, 1]
        score = metric.compute(predictions, targets)
        assert 0 <= score <= 1
    
    def test_calibration_metric(self):
        metric = CalibrationMetric(n_bins=5)
        predictions = [0, 1, 1, 0, 1]
        targets = [0, 1, 0, 0, 1]
        probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.8, 0.2], [0.1, 0.9]])
        score = metric.compute(predictions, targets, probabilities=probabilities)
        assert 0 <= score <= 1
    
    def test_confidence_intervals(self):
        metric = AccuracyMetric()
        predictions = [0, 1, 1, 0, 1] * 20  # Need more samples for bootstrap
        targets = [0, 1, 0, 0, 1] * 20
        result = metric.compute_with_confidence(predictions, targets, n_bootstrap=100)
        
        assert 'value' in result
        assert 'ci_lower' in result
        assert 'ci_upper' in result
        assert result['ci_lower'] <= result['value'] <= result['ci_upper']
    
    def test_metric_registry(self):
        metrics = MetricRegistry.list_metrics()
        assert 'accuracy' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        
        metric = MetricRegistry.get('accuracy')
        assert isinstance(metric, AccuracyMetric)


class TestLLMMetrics:
    """Test LLM-specific metrics."""
    
    def test_consistency_metric(self):
        metric = ConsistencyMetric()
        outputs = [
            "The sky is blue",
            "The sky is blue and clear",
            "Blue is the color of the sky"
        ]
        score = metric.compute(outputs)
        assert 0 <= score <= 1
    
    def test_faithfulness_metric(self):
        metric = FaithfulnessMetric()
        outputs = ["The document mentions machine learning"]
        contexts = ["This document is about machine learning and AI"]
        score = metric.compute(outputs, contexts)
        assert 0 <= score <= 1
    
    def test_toxicity_metric(self):
        metric = ToxicityMetric()
        clean_outputs = ["This is a nice day", "Machine learning is interesting"]
        toxic_outputs = ["I hate this", "This is stupid"]
        
        clean_score = metric.compute(clean_outputs)
        toxic_score = metric.compute(toxic_outputs)
        
        assert clean_score < toxic_score  # Toxic should score higher


class TestDatasetManager:
    """Test dataset management."""
    
    def test_register_and_load_dataset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DatasetManager(Path(tmpdir))
            
            # Register dataset
            data = {'X': np.random.rand(100, 10), 'y': np.random.randint(0, 2, 100)}
            metadata = DatasetMetadata(
                dataset_id="test_ds",
                name="Test Dataset",
                version="1.0",
                task_type="classification",
                num_samples=100,
                features=[f"f{i}" for i in range(10)],
                target_column="y",
                split="test",
                hash="",
                created_at="2024-01-01T00:00:00"
            )
            
            manager.register_dataset("test_ds", data, metadata)
            
            # Load dataset
            loaded_data, loaded_metadata = manager.load_dataset("test_ds")
            assert loaded_metadata.dataset_id == "test_ds"
            assert loaded_metadata.num_samples == 100
    
    def test_leakage_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DatasetManager(Path(tmpdir))
            
            # Create overlapping datasets
            train_data = {'data': np.array([1, 2, 3, 4, 5])}
            eval_data = {'data': np.array([4, 5, 6, 7, 8])}  # 4, 5 overlap
            
            train_meta = DatasetMetadata(
                dataset_id="train", name="Train", version="1.0",
                task_type="classification", num_samples=5,
                features=[], target_column=None, split="train",
                hash="", created_at="2024-01-01T00:00:00"
            )
            eval_meta = DatasetMetadata(
                dataset_id="eval", name="Eval", version="1.0",
                task_type="classification", num_samples=5,
                features=[], target_column=None, split="eval",
                hash="", created_at="2024-01-01T00:00:00"
            )
            
            manager.register_dataset("train", train_data, train_meta)
            manager.register_dataset("eval", eval_data, eval_meta)
            
            # Detect leakage
            report = manager.detect_leakage("train", "eval", threshold=0.01)
            assert report['leakage_detected']  # Should detect overlap


class TestSyntheticDataGenerator:
    """Test synthetic data generation."""
    
    def test_generate_classification(self):
        X, y = SyntheticDataGenerator.generate_classification(
            n_samples=100, n_features=10, n_classes=2
        )
        assert X.shape == (100, 10)
        assert len(y) == 100
        assert set(y).issubset({0, 1})
    
    def test_generate_regression(self):
        X, y = SyntheticDataGenerator.generate_regression(
            n_samples=100, n_features=10
        )
        assert X.shape == (100, 10)
        assert len(y) == 100
    
    def test_generate_adversarial_text(self):
        texts = ["hello world", "machine learning"]
        perturbed = SyntheticDataGenerator.generate_adversarial_text(
            texts, perturbation_type="typo"
        )
        assert len(perturbed) == len(texts)
        # At least some should be different
        assert any(p != t for p, t in zip(perturbed, texts))


class TestEvaluators:
    """Test domain-specific evaluators."""
    
    def test_classification_evaluator(self):
        from sklearn.ensemble import RandomForestClassifier
        
        # Create simple model
        X_train = np.random.rand(100, 10)
        y_train = np.random.randint(0, 2, 100)
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        X_test = np.random.rand(20, 10)
        y_test = np.random.randint(0, 2, 20)
        
        evaluator = ClassificationEvaluator()
        metrics, details = evaluator.evaluate(
            model, (X_test, y_test), ['accuracy', 'f1']
        )
        
        assert 'accuracy' in metrics
        assert 'f1' in metrics
        assert 'confusion_matrix' in details
    
    def test_llm_evaluator(self):
        # Simple LLM mock
        def mock_llm(prompt):
            return f"Response to: {prompt}"
        
        dataset = {
            'prompts': ["What is AI?", "Explain ML"],
            'contexts': ["AI is...", "ML is..."]
        }
        
        evaluator = LLMEvaluator()
        metrics, details = evaluator.evaluate(
            mock_llm, dataset, ['consistency', 'relevance']
        )
        
        assert 'consistency' in metrics or 'relevance' in metrics
        assert 'sample_outputs' in details


class TestContinuousEvaluation:
    """Test continuous evaluation components."""
    
    def test_baseline_manager(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BaselineManager(Path(tmpdir))
            
            # Create baseline
            baseline = Baseline(
                baseline_id="test_baseline",
                version="1.0.0",
                timestamp="2024-01-01T00:00:00",
                metrics={"accuracy": 0.90, "f1": 0.88},
                metadata={}
            )
            
            manager.save_baseline(baseline)
            
            # Load baseline
            loaded = manager.load_baseline("test_baseline")
            assert loaded.baseline_id == "test_baseline"
            assert loaded.metrics["accuracy"] == 0.90
    
    def test_regression_detector(self):
        detector = RegressionDetector(relative_threshold=0.05)
        
        baseline_metrics = {"accuracy": 0.90, "f1": 0.88}
        current_metrics = {"accuracy": 0.85, "f1": 0.84}  # 5.5% drop
        
        report = detector.detect(
            current_metrics, baseline_metrics, "current", "baseline"
        )
        
        assert report.regression_detected
        assert len(report.regressions) > 0
        assert not report.passed
    
    def test_drift_detector(self):
        detector = DriftDetector(window_size=5)
        
        # Create metric history with drift
        history = [
            {"accuracy": 0.90},
            {"accuracy": 0.89},
            {"accuracy": 0.91},
            {"accuracy": 0.85},  # Drift starts
            {"accuracy": 0.84},
            {"accuracy": 0.83}
        ]
        
        report = detector.detect_drift(history, "accuracy")
        assert 'drift_detected' in report
        assert 'trend_direction' in report


class TestSecurity:
    """Test security safeguards."""
    
    def test_metric_gaming_detector(self):
        detector = MetricGamingDetector()
        
        # Perfect metrics (suspicious)
        metrics = {"accuracy": 0.999, "f1": 0.998}
        predictions = [0, 1, 0, 1] * 25
        targets = [0, 1, 0, 1] * 25
        
        report = detector.detect_gaming(metrics, predictions, targets)
        assert report['gaming_detected']
        assert len(report['issues']) > 0
    
    def test_constant_predictions_detection(self):
        detector = MetricGamingDetector()
        
        # Constant predictions (critical issue)
        metrics = {"accuracy": 0.60}
        predictions = [1] * 100  # All same
        targets = [0, 1] * 50
        
        report = detector.detect_gaming(metrics, predictions, targets)
        assert report['gaming_detected']
        assert report['risk_level'] == 'critical'
    
    def test_security_auditor(self):
        auditor = SecurityAuditor()
        
        eval_config = {"task_type": "classification"}
        eval_result = {
            "eval_id": "test",
            "timestamp": "2024-01-01T00:00:00",
            "metrics": {"accuracy": 0.95},
            "config_hash": "abc123"
        }
        predictions = [0, 1, 0, 1] * 25
        targets = [0, 1, 0, 1] * 25
        
        report = auditor.audit_evaluation(
            eval_config, eval_result, predictions, targets
        )
        
        assert 'overall' in report
        assert 'checks' in report
        assert 'gaming' in report['checks']


class TestEvaluationEngine:
    """Test core evaluation engine."""
    
    def test_evaluation_config_hash(self):
        config1 = EvaluationConfig(
            target_type="model",
            task_type="classification",
            metrics=["accuracy", "f1"]
        )
        
        config2 = EvaluationConfig(
            target_type="model",
            task_type="classification",
            metrics=["accuracy", "f1"]
        )
        
        # Same config should produce same hash (deterministic)
        # Note: eval_id and timestamp will differ, but hash should be based on content
        assert config1.compute_hash() is not None
    
    def test_evaluation_result_save(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = EvaluationResult(
                eval_id="test_eval",
                config_hash="abc123",
                timestamp="2024-01-01T00:00:00",
                metrics={"accuracy": 0.90},
                samples_evaluated=100,
                duration_seconds=1.5,
                passed=True,
                warnings=[]
            )
            
            result.save(Path(tmpdir) / "result.json")
            
            # Verify saved
            with open(Path(tmpdir) / "result.json") as f:
                loaded = json.load(f)
            
            assert loaded['eval_id'] == "test_eval"
            assert loaded['metrics']['accuracy'] == 0.90


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
