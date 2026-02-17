# Quick Start Guide

## Installation

```bash
# Navigate to project directory
cd "Evaluation-as-a-Service (EaaS)"

# Install package in editable mode
pip install -e .
```

## Run Complete Example

```bash
python examples/complete_example.py
```

**Expected Output**: Full evaluation pipeline demonstrating:
- Dataset preparation
- Model training (baseline v1.0)
- Evaluation with metrics
- Baseline creation
- Improved model (v2.0)
- Regression detection

## Basic Usage

### 1. Python API

```python
from eaas.core.engine import EvaluationEngine, EvaluationConfig
from eaas.evaluators.base import EvaluatorFactory
from sklearn.ensemble import RandomForestClassifier

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Configure evaluation
config = EvaluationConfig(
    task_type="classification",
    metrics=["accuracy", "f1", "roc_auc"]
)

# Evaluate
engine = EvaluationEngine()
evaluator = EvaluatorFactory.create("classification")
result = engine.evaluate(model, config, (X_test, y_test), evaluator)

print(f"Metrics: {result.metrics}")
print(f"Passed: {result.passed}")
```

### 2. CLI

```bash
# Evaluate from config
python -m eaas.cli evaluate --config configs/eval_config.yaml

# CI/CD gate
python -m eaas.cli ci-gate --baseline v1.0 --metrics-file metrics.json

# List metrics
python -m eaas.cli metrics
```

### 3. REST API

```bash
# Start server
python -m eaas.api.server

# In another terminal
curl http://localhost:8000/metrics/list
```

## Project Structure

```
eaas/
├── core/           # Evaluation engine
├── metrics/        # Metrics framework
├── datasets/       # Dataset management
├── evaluators/     # Domain evaluators
├── continuous/     # Regression detection
├── api/            # REST API
├── cli/            # Command-line interface
├── integrations/   # CI/CD connectors
└── security/       # Anti-gaming safeguards
```

## Key Features

✓ Multi-domain evaluation (classification, regression, LLMs, agents)
✓ Confidence intervals on all metrics
✓ Regression detection vs baselines
✓ Data leakage detection
✓ Metric gaming safeguards
✓ Full auditability and reproducibility
✓ 100% free and open-source

## Next Steps

1. Read `docs/ARCHITECTURE.md` for system design
2. Read `docs/USAGE.md` for detailed examples
3. Read `docs/ETHICS.md` for responsible evaluation
4. Check `SUMMARY.md` for complete feature list

## Troubleshooting

**Import Error**: Run `pip install -e .` from project root

**Missing Dependencies**: Run `pip install -r requirements.txt`

**Unicode Errors on Windows**: Already fixed in example code

## Support

- Documentation: `/docs` directory
- Examples: `/examples` directory
- Tests: `/tests` directory
