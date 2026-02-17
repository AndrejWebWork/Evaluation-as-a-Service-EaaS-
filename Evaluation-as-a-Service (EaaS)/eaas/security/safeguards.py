"""
Security & Anti-Gaming Safeguards
Protect against metric gaming, data leakage, and evaluation manipulation.
"""
import hashlib
import json
from typing import Dict, List, Any, Tuple
import numpy as np
from collections import Counter


class MetricGamingDetector:
    """Detect potential metric gaming or manipulation."""
    
    def detect_gaming(
        self,
        metrics: Dict[str, float],
        predictions: List[Any],
        targets: List[Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Detect suspicious patterns indicating metric gaming.
        
        Returns:
            Report with detected issues
        """
        issues = []
        
        # Check 1: Suspiciously perfect metrics
        perfect_metrics = [k for k, v in metrics.items() if v >= 0.999]
        if perfect_metrics:
            issues.append({
                "type": "perfect_metrics",
                "severity": "high",
                "description": f"Near-perfect metrics detected: {perfect_metrics}",
                "recommendation": "Check for data leakage or overfitting"
            })
        
        # Check 2: Prediction distribution analysis
        pred_distribution = self._analyze_distribution(predictions)
        if pred_distribution['is_suspicious']:
            issues.append({
                "type": "suspicious_distribution",
                "severity": "medium",
                "description": "Unusual prediction distribution detected",
                "details": pred_distribution,
                "recommendation": "Verify model is not memorizing or using shortcuts"
            })
        
        # Check 3: Check for constant predictions
        if len(set(predictions)) == 1:
            issues.append({
                "type": "constant_predictions",
                "severity": "critical",
                "description": "Model produces constant predictions",
                "recommendation": "Model may not be learning properly"
            })
        
        # Check 4: Metric consistency check
        consistency_issues = self._check_metric_consistency(metrics)
        if consistency_issues:
            issues.extend(consistency_issues)
        
        return {
            "gaming_detected": len(issues) > 0,
            "num_issues": len(issues),
            "issues": issues,
            "risk_level": self._compute_risk_level(issues)
        }
    
    def _analyze_distribution(self, predictions: List[Any]) -> Dict[str, Any]:
        """Analyze prediction distribution for anomalies."""
        pred_counts = Counter(predictions)
        total = len(predictions)
        
        # Check for extreme imbalance
        max_freq = max(pred_counts.values()) / total
        
        return {
            "is_suspicious": max_freq > 0.95,  # >95% same prediction
            "max_frequency": max_freq,
            "unique_predictions": len(pred_counts),
            "distribution": dict(pred_counts)
        }
    
    def _check_metric_consistency(self, metrics: Dict[str, float]) -> List[Dict]:
        """Check for inconsistent metric combinations."""
        issues = []
        
        # Example: High accuracy but low F1 suggests class imbalance gaming
        if 'accuracy' in metrics and 'f1' in metrics:
            if metrics['accuracy'] > 0.9 and metrics['f1'] < 0.5:
                issues.append({
                    "type": "metric_inconsistency",
                    "severity": "medium",
                    "description": "High accuracy but low F1 score",
                    "recommendation": "Check for class imbalance exploitation"
                })
        
        return issues
    
    def _compute_risk_level(self, issues: List[Dict]) -> str:
        """Compute overall risk level."""
        if not issues:
            return "none"
        
        severities = [issue['severity'] for issue in issues]
        
        if 'critical' in severities:
            return "critical"
        elif 'high' in severities:
            return "high"
        elif 'medium' in severities:
            return "medium"
        else:
            return "low"


class DataLeakageDetector:
    """Detect potential data leakage in evaluation."""
    
    def detect_leakage(
        self,
        train_data: Any,
        eval_data: Any,
        predictions: List[Any],
        targets: List[Any]
    ) -> Dict[str, Any]:
        """
        Detect data leakage between train and eval sets.
        
        Returns:
            Leakage detection report
        """
        issues = []
        
        # Check 1: Direct overlap
        overlap_report = self._check_direct_overlap(train_data, eval_data)
        if overlap_report['overlap_detected']:
            issues.append({
                "type": "direct_overlap",
                "severity": "critical",
                "description": f"Found {overlap_report['num_overlapping']} overlapping samples",
                "recommendation": "Remove overlapping samples from evaluation set"
            })
        
        # Check 2: Suspiciously high performance
        accuracy = np.mean([p == t for p, t in zip(predictions, targets)])
        if accuracy > 0.99:
            issues.append({
                "type": "suspicious_performance",
                "severity": "high",
                "description": f"Suspiciously high accuracy: {accuracy:.4f}",
                "recommendation": "Verify no leakage between train and eval"
            })
        
        return {
            "leakage_detected": len(issues) > 0,
            "num_issues": len(issues),
            "issues": issues
        }
    
    def _check_direct_overlap(self, train_data: Any, eval_data: Any) -> Dict[str, Any]:
        """Check for direct sample overlap."""
        # Hash samples for comparison
        train_hashes = {self._hash_sample(s) for s in self._extract_samples(train_data)}
        eval_hashes = {self._hash_sample(s) for s in self._extract_samples(eval_data)}
        
        overlap = train_hashes & eval_hashes
        
        return {
            "overlap_detected": len(overlap) > 0,
            "num_overlapping": len(overlap),
            "overlap_ratio": len(overlap) / len(eval_hashes) if eval_hashes else 0
        }
    
    def _extract_samples(self, data: Any) -> List:
        """Extract samples from data."""
        if isinstance(data, (list, tuple)):
            return list(data)
        elif isinstance(data, np.ndarray):
            return list(data)
        else:
            return []
    
    def _hash_sample(self, sample: Any) -> str:
        """Hash individual sample."""
        return hashlib.md5(str(sample).encode()).hexdigest()


class EvaluationIntegrityChecker:
    """Ensure evaluation integrity and reproducibility."""
    
    def verify_integrity(
        self,
        eval_config: Dict[str, Any],
        eval_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Verify evaluation integrity.
        
        Returns:
            Integrity verification report
        """
        issues = []
        
        # Check 1: Config hash matches
        if 'config_hash' in eval_result:
            expected_hash = self._compute_config_hash(eval_config)
            if eval_result['config_hash'] != expected_hash:
                issues.append({
                    "type": "config_mismatch",
                    "severity": "high",
                    "description": "Evaluation config hash mismatch",
                    "recommendation": "Config may have been modified after evaluation"
                })
        
        # Check 2: Timestamp validity
        if 'timestamp' in eval_result:
            # Basic timestamp format check
            try:
                from datetime import datetime
                datetime.fromisoformat(eval_result['timestamp'])
            except ValueError:
                issues.append({
                    "type": "invalid_timestamp",
                    "severity": "low",
                    "description": "Invalid timestamp format"
                })
        
        # Check 3: Metric value ranges
        if 'metrics' in eval_result:
            for metric, value in eval_result['metrics'].items():
                if not (0 <= value <= 1) and 'latency' not in metric.lower():
                    issues.append({
                        "type": "invalid_metric_range",
                        "severity": "medium",
                        "description": f"Metric {metric} has invalid value: {value}",
                        "recommendation": "Check metric computation"
                    })
        
        return {
            "integrity_verified": len(issues) == 0,
            "num_issues": len(issues),
            "issues": issues
        }
    
    def _compute_config_hash(self, config: Dict[str, Any]) -> str:
        """Compute deterministic hash of config."""
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()


class SecurityAuditor:
    """Comprehensive security auditing for evaluations."""
    
    def __init__(self):
        self.gaming_detector = MetricGamingDetector()
        self.leakage_detector = DataLeakageDetector()
        self.integrity_checker = EvaluationIntegrityChecker()
    
    def audit_evaluation(
        self,
        eval_config: Dict[str, Any],
        eval_result: Dict[str, Any],
        predictions: List[Any],
        targets: List[Any],
        train_data: Any = None,
        eval_data: Any = None
    ) -> Dict[str, Any]:
        """
        Perform comprehensive security audit of evaluation.
        
        Returns:
            Complete audit report
        """
        audit_report = {
            "timestamp": eval_result.get('timestamp', ''),
            "eval_id": eval_result.get('eval_id', ''),
            "checks": {}
        }
        
        # Gaming detection
        gaming_report = self.gaming_detector.detect_gaming(
            metrics=eval_result.get('metrics', {}),
            predictions=predictions,
            targets=targets
        )
        audit_report['checks']['gaming'] = gaming_report
        
        # Leakage detection (if train data provided)
        if train_data is not None and eval_data is not None:
            leakage_report = self.leakage_detector.detect_leakage(
                train_data=train_data,
                eval_data=eval_data,
                predictions=predictions,
                targets=targets
            )
            audit_report['checks']['leakage'] = leakage_report
        
        # Integrity verification
        integrity_report = self.integrity_checker.verify_integrity(
            eval_config=eval_config,
            eval_result=eval_result
        )
        audit_report['checks']['integrity'] = integrity_report
        
        # Overall assessment
        all_issues = []
        for check_name, check_result in audit_report['checks'].items():
            if check_result.get('issues'):
                all_issues.extend(check_result['issues'])
        
        audit_report['overall'] = {
            "passed": len(all_issues) == 0,
            "total_issues": len(all_issues),
            "critical_issues": sum(1 for i in all_issues if i['severity'] == 'critical'),
            "high_issues": sum(1 for i in all_issues if i['severity'] == 'high'),
            "recommendation": "BLOCK DEPLOYMENT" if any(i['severity'] == 'critical' for i in all_issues) else "PROCEED WITH CAUTION" if all_issues else "APPROVED"
        }
        
        return audit_report
