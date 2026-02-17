# EaaS Usage Guide

## Quick Start

### Installation

```bash
# Clone repository
git clone <repository-url>
cd eaas

# Install dependencies
pip install -r requirements.txt
```

### Basic Evaluation

```python
from eaas.core.engine import EvaluationEngine, EvaluationConfig
from eaas.evaluators.base import EvaluatorFactory
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

# Create synthetic dataset
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
X_train, X_test = X[:800], X[800:]
y_train, y_test = y[:800], y[800:]

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Configure evaluation
config = EvaluationConfig(
    target_type="model",
    task_type="classification",
    metrics=["accuracy", "f1", "roc_auc", "calibration_ece"],
    dataset_id="test_dataset"
)

# Run evaluation
engine = EvaluationEngine()
evaluator = EvaluatorFactory.create("classification")
result = engine.evaluate(
    target=model,
    config=config,
    dataset=(X_test, y_test),
    evaluator=evaluator
)

print(f"Evaluation ID: {result.eval_id}")
print(f"Metrics: {result.metrics}")
print(f"Passed: {result.passed}")
print(f"Warnings: {result.warnings}")
```

## Advanced Usage

### 1. LLM Evaluation

```python
from eaas.evaluators.base import LLMEvaluator
from eaas.core.engine import EvaluationEngine, EvaluationConfig

# Define LLM or prompt template
def my_llm(prompt):
    # Your LLM inference logic
    return f"Response to: {prompt}"

# Prepare evaluation dataset
dataset = {
    'prompts': [
        "What is machine learning?",
        "Explain neural networks",
        "What is deep learning?"
    ],
    'contexts': [
        "ML is a subset of AI...",
        "Neural networks are...",
        "Deep learning uses..."
    ]
}

# Configure evaluation
config = EvaluationConfig(
    target_type="llm",
    task_type="generation",
    metrics=["consistency", "faithfulness", "toxicity", "relevance"]
)

# Evaluate
engine = EvaluationEngine()
evaluator = LLMEvaluator()
result = engine.evaluate(
    target=my_llm,
    config=config,
    dataset=dataset,
    evaluator=evaluator
)

print(f"LLM Metrics: {result.metrics}")
```

### 2. Continuous Evaluation with Baseline

```python
from eaas.continuous.regression import (
    BaselineManager, RegressionDetector, ContinuousEvaluator, DriftDetector
)

# Initialize components
baseline_manager = BaselineManager()
regression_detector = RegressionDetector(relative_threshold=0.05)
drift_detector = DriftDetector(window_size=10)
continuous_eval = ContinuousEvaluator(
    baseline_manager, regression_detector, drift_detector
)

# Create baseline from first evaluation
baseline = continuous_eval.create_baseline_from_current(
    eval_id="baseline_v1",
    metrics={"accuracy": 0.90, "f1": 0.88},
    version="1.0.0"
)

# Evaluate new model version
current_metrics = {"accuracy": 0.87, "f1": 0.85}  # Slight regression

# Check for regressions
report = continuous_eval.evaluate_with_checks(
    current_metrics=current_metrics,
    current_eval_id="eval_v2",
    baseline_id="baseline_v1"
)

print(f"Regression detected: {report['regression_check']['regression_detected']}")
print(f"Severity: {report['regression_check']['severity']}")
print(f"Passed: {report['passed']}")
```

### 3. Dataset Management with Leakage Detection

```python
from eaas.datasets.manager import DatasetManager, DatasetMetadata
from datetime import datetime
import numpy as np

# Initialize manager
manager = DatasetManager()

# Register training dataset
train_data = {'X': np.random.rand(1000, 10), 'y': np.random.randint(0, 2, 1000)}
train_metadata = DatasetMetadata(
    dataset_id="train_v1",
    name="Training Set",
    version="1.0",
    task_type="classification",
    num_samples=1000,
    features=["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10"],
    target_column="y",
    split="train",
    hash="",
    created_at=datetime.utcnow().isoformat()
)
manager.register_dataset("train_v1", train_data, train_metadata)

# Register evaluation dataset
eval_data = {'X': np.random.rand(200, 10), 'y': np.random.randint(0, 2, 200)}
eval_metadata = DatasetMetadata(
    dataset_id="eval_v1",
    name="Evaluation Set",
    version="1.0",
    task_type="classification",
    num_samples=200,
    features=["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10"],
    target_column="y",
    split="eval",
    hash="",
    created_at=datetime.utcnow().isoformat()
)
manager.register_dataset("eval_v1", eval_data, eval_metadata)

# Check for leakage
leakage_report = manager.detect_leakage("train_v1", "eval_v1")
print(f"Leakage detected: {leakage_report['leakage_detected']}")
print(f"Overlap ratio: {leakage_report['overlap_ratio']:.4f}")
```

### 4. Security Audit

```python
from eaas.security.safeguards import SecurityAuditor

# Initialize auditor
auditor = SecurityAuditor()

# Prepare evaluation data
eval_config = {
    "task_type": "classification",
    "metrics": ["accuracy", "f1"]
}

eval_result = {
    "eval_id": "test_eval",
    "timestamp": "2024-01-01T00:00:00",
    "metrics": {"accuracy": 0.95, "f1": 0.93},
    "config_hash": "abc123"
}

predictions = [0, 1, 0, 1, 1, 0, 1, 0]
targets = [0, 1, 0, 1, 1, 0, 1, 0]

# Run audit
audit_report = auditor.audit_evaluation(
    eval_config=eval_config,
    eval_result=eval_result,
    predictions=predictions,
    targets=targets
)

print(f"Audit passed: {audit_report['overall']['passed']}")
print(f"Total issues: {audit_report['overall']['total_issues']}")
print(f"Recommendation: {audit_report['overall']['recommendation']}")
```

## CLI Usage

### Evaluate from Config

```bash
# Create config file (eval_config.yaml)
python -m eaas.cli evaluate --config configs/eval_config.yaml
```

### CI/CD Gate

```bash
# Check if metrics meet baseline requirements
python -m eaas.cli ci-gate \
  --baseline production_v1.0 \
  --metrics-file current_metrics.json \
  --threshold 0.05

# Exit code 0 = passed, 1 = failed
```

### Baseline Management

```bash
# List baselines
python -m eaas.cli baseline list

# Create baseline
python -m eaas.cli baseline create \
  --name production_v1.0 \
  --version 1.0.0 \
  --metrics-file metrics.json
```

### List Metrics

```bash
# Show all available metrics
python -m eaas.cli metrics
```

## API Usage

### Start Server

```bash
# Start API server
python -m eaas.api.server --port 8000

# Or with uvicorn directly
uvicorn eaas.api.server:app --host 0.0.0.0 --port 8000
```

### API Requests

```python
import requests

# List available metrics
response = requests.get("http://localhost:8000/metrics/list")
print(response.json())

# Create baseline
response = requests.post(
    "http://localhost:8000/baselines",
    json={
        "eval_id": "baseline_v1",
        "version": "1.0.0",
        "metrics": {"accuracy": 0.90, "f1": 0.88},
        "metadata": {}
    }
)
print(response.json())

# Check regression
response = requests.post(
    "http://localhost:8000/regression/check",
    json={
        "current_metrics": {"accuracy": 0.87, "f1": 0.85},
        "baseline_id": "baseline_v1"
    }
)
print(response.json())
```

## CI/CD Integration

### GitHub Actions

```yaml
# .github/workflows/eaas_evaluation.yml
name: Model Evaluation

on:
  pull_request:
    branches: [ main ]

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    - uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: pip install -r requirements.txt
    
    - name: Run evaluation
      run: python -m eaas.cli evaluate --config configs/eval_config.yaml
    
    - name: Check regression
      run: |
        python -m eaas.cli ci-gate \
          --baseline production_v1.0 \
          --metrics-file eval_results/latest_metrics.json \
          --threshold 0.05
```

### GitLab CI

```yaml
# .gitlab-ci.yml
stages:
  - evaluate
  - gate

evaluate:
  stage: evaluate
  script:
    - pip install -r requirements.txt
    - python -m eaas.cli evaluate --config configs/eval_config.yaml
  artifacts:
    paths:
      - eval_results/

regression_gate:
  stage: gate
  script:
    - python -m eaas.cli ci-gate 
        --baseline production_v1.0 
        --metrics-file eval_results/latest_metrics.json 
        --threshold 0.05
```

## Best Practices

### 1. Metric Selection

**Classification**:
- Always include: accuracy, F1, calibration
- For imbalanced: F1-macro, per-class metrics
- For ranking: ROC-AUC, precision-recall

**Regression**:
- Always include: RMSE, MAE, R²
- For interpretability: residual analysis
- For robustness: quantile metrics

**LLMs**:
- Always include: consistency, faithfulness
- For safety: toxicity, bias metrics
- For quality: relevance, coherence

### 2. Baseline Management

- Create baseline after thorough validation
- Version baselines with semantic versioning
- Document baseline creation conditions
- Update baselines only after approval

### 3. Threshold Setting

- Start conservative (5% regression threshold)
- Adjust based on business impact
- Different thresholds for different metrics
- Document threshold rationale

### 4. Security

- Always run security audit
- Check for data leakage before deployment
- Monitor for metric gaming patterns
- Regular integrity checks

### 5. Reproducibility

- Pin random seeds
- Version all datasets
- Save complete configs
- Document environment

## Troubleshooting

### Issue: Metrics are suspiciously high

**Solution**: Run security audit to check for data leakage or gaming

```python
from eaas.security.safeguards import SecurityAuditor
auditor = SecurityAuditor()
report = auditor.audit_evaluation(...)
```

### Issue: Evaluation is slow

**Solutions**:
- Reduce bootstrap samples for confidence intervals
- Use smaller evaluation dataset
- Disable confidence interval computation
- Parallelize predictions

### Issue: Baseline not found

**Solution**: Create baseline first

```bash
python -m eaas.cli baseline create \
  --name my_baseline \
  --version 1.0.0 \
  --metrics-file metrics.json
```

### Issue: Config hash mismatch

**Solution**: Config was modified after evaluation. Regenerate evaluation with current config.

## Examples Repository

See `/examples` directory for complete examples:
- `classification_example.py`: Full classification pipeline
- `llm_evaluation_example.py`: LLM evaluation
- `continuous_eval_example.py`: Continuous evaluation setup
- `ci_cd_example.py`: CI/CD integration
