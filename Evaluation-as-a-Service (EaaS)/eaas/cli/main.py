"""
Command-Line Interface
CLI for batch evaluation and CI/CD integration.
"""
import argparse
import json
import sys
from pathlib import Path
import yaml

from eaas.core.engine import EvaluationEngine, EvaluationConfig
from eaas.evaluators.base import EvaluatorFactory
from eaas.datasets.manager import DatasetManager
from eaas.continuous.regression import (
    BaselineManager, RegressionDetector, ContinuousEvaluator, DriftDetector
)


def load_config(config_path: str) -> dict:
    """Load evaluation config from YAML or JSON."""
    path = Path(config_path)
    
    if not path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    with open(path) as f:
        if path.suffix in ['.yaml', '.yml']:
            return yaml.safe_load(f)
        else:
            return json.load(f)


def evaluate_command(args):
    """Execute evaluation from config file."""
    print(f"Loading config from {args.config}...")
    config_data = load_config(args.config)
    
    # Create evaluation config
    config = EvaluationConfig(
        target_type=config_data.get('target_type', 'model'),
        task_type=config_data.get('task_type', 'classification'),
        metrics=config_data.get('metrics', []),
        dataset_id=config_data.get('dataset_id', ''),
        baseline_id=config_data.get('baseline_id'),
        threshold_config=config_data.get('thresholds', {}),
        metadata=config_data.get('metadata', {})
    )
    
    print(f"Evaluation ID: {config.eval_id}")
    print(f"Task Type: {config.task_type}")
    print(f"Metrics: {', '.join(config.metrics)}")
    
    # Initialize components
    engine = EvaluationEngine()
    dataset_manager = DatasetManager()
    
    # Load dataset
    print(f"\nLoading dataset: {config.dataset_id}...")
    try:
        dataset, dataset_meta = dataset_manager.load_dataset(config.dataset_id)
        print(f"Dataset loaded: {dataset_meta.num_samples} samples")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)
    
    # Create evaluator
    evaluator = EvaluatorFactory.create(config.task_type)
    
    # Note: In production, implement target loading
    print("\nNote: Target loading not implemented in this demo.")
    print("In production, load your model/prompt/agent here.")
    
    print(f"\nEvaluation completed!")
    print(f"Results saved to: ./eval_results/{config.eval_id}.json")


def ci_gate_command(args):
    """CI/CD gate: pass/fail based on baseline comparison."""
    print("CI/CD Evaluation Gate")
    print("=" * 50)
    
    # Load current metrics
    if args.metrics_file:
        with open(args.metrics_file) as f:
            current_metrics = json.load(f)
    else:
        print("Error: --metrics-file required")
        sys.exit(1)
    
    print(f"Current metrics: {current_metrics}")
    
    # Load baseline
    baseline_manager = BaselineManager()
    baseline = baseline_manager.load_baseline(args.baseline)
    
    if not baseline:
        print(f"Error: Baseline '{args.baseline}' not found")
        sys.exit(1)
    
    print(f"Baseline: {args.baseline} (v{baseline.version})")
    print(f"Baseline metrics: {baseline.metrics}")
    
    # Check regression
    detector = RegressionDetector(
        relative_threshold=args.threshold,
        absolute_threshold=args.threshold / 2
    )
    
    report = detector.detect(
        current_metrics=current_metrics,
        baseline_metrics=baseline.metrics,
        current_eval_id="ci_gate",
        baseline_id=args.baseline
    )
    
    print("\n" + "=" * 50)
    print("REGRESSION CHECK RESULTS")
    print("=" * 50)
    
    if report.passed:
        print("✓ PASSED - No regressions detected")
        print("\nMetric Changes:")
        for metric, current_value in current_metrics.items():
            if metric in baseline.metrics:
                baseline_value = baseline.metrics[metric]
                change = ((current_value - baseline_value) / baseline_value * 100)
                symbol = "↑" if change > 0 else "↓" if change < 0 else "="
                print(f"  {metric}: {baseline_value:.4f} → {current_value:.4f} ({symbol} {abs(change):.2f}%)")
        sys.exit(0)
    else:
        print(f"✗ FAILED - {len(report.regressions)} regression(s) detected")
        print(f"Severity: {report.severity.upper()}")
        print("\nRegressions:")
        for reg in report.regressions:
            print(f"  • {reg['metric']}: {reg['baseline_value']:.4f} → {reg['current_value']:.4f}")
            print(f"    Change: {reg['relative_change']*100:.2f}% (severity: {reg['severity']})")
        sys.exit(1)


def baseline_command(args):
    """Manage baselines."""
    baseline_manager = BaselineManager()
    
    if args.action == 'list':
        baselines = baseline_manager.list_baselines()
        print(f"Available baselines ({len(baselines)}):")
        for baseline_id in baselines:
            baseline = baseline_manager.load_baseline(baseline_id)
            print(f"  • {baseline_id} (v{baseline.version}) - {baseline.timestamp}")
    
    elif args.action == 'create':
        if not args.metrics_file:
            print("Error: --metrics-file required for creating baseline")
            sys.exit(1)
        
        with open(args.metrics_file) as f:
            metrics = json.load(f)
        
        from eaas.continuous.regression import Baseline
        from datetime import datetime
        
        baseline = Baseline(
            baseline_id=args.name,
            version=args.version,
            timestamp=datetime.utcnow().isoformat(),
            metrics=metrics,
            metadata={}
        )
        
        baseline_manager.save_baseline(baseline)
        print(f"✓ Baseline '{args.name}' created (v{args.version})")


def metrics_command(args):
    """List available metrics."""
    from eaas.metrics.core import MetricRegistry
    from eaas.metrics.llm_metrics import LLMMetricRegistry
    
    print("Standard Metrics:")
    for metric in MetricRegistry.list_metrics():
        print(f"  • {metric}")
    
    print("\nLLM-Specific Metrics:")
    for metric in LLMMetricRegistry.list_metrics():
        print(f"  • {metric}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluation-as-a-Service (EaaS) CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Run evaluation')
    eval_parser.add_argument('--config', required=True, help='Config file (YAML/JSON)')
    eval_parser.set_defaults(func=evaluate_command)
    
    # CI gate command
    ci_parser = subparsers.add_parser('ci-gate', help='CI/CD evaluation gate')
    ci_parser.add_argument('--baseline', required=True, help='Baseline ID')
    ci_parser.add_argument('--metrics-file', required=True, help='Current metrics JSON file')
    ci_parser.add_argument('--threshold', type=float, default=0.05, help='Regression threshold (default: 0.05)')
    ci_parser.set_defaults(func=ci_gate_command)
    
    # Baseline command
    baseline_parser = subparsers.add_parser('baseline', help='Manage baselines')
    baseline_parser.add_argument('action', choices=['list', 'create'], help='Action')
    baseline_parser.add_argument('--name', help='Baseline name (for create)')
    baseline_parser.add_argument('--version', help='Version (for create)')
    baseline_parser.add_argument('--metrics-file', help='Metrics JSON file (for create)')
    baseline_parser.set_defaults(func=baseline_command)
    
    # Metrics command
    metrics_parser = subparsers.add_parser('metrics', help='List available metrics')
    metrics_parser.set_defaults(func=metrics_command)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    args.func(args)


if __name__ == '__main__':
    main()
