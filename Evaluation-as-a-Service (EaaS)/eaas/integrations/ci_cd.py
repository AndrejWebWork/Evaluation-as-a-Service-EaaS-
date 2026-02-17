"""
GitHub Actions Integration
Automated evaluation in CI/CD pipelines.
"""
import os
import json
from pathlib import Path


def create_github_action_workflow() -> str:
    """
    Generate GitHub Actions workflow for automated evaluation.
    
    Returns:
        YAML workflow content
    """
    workflow = """name: EaaS Evaluation

on:
  pull_request:
    branches: [ main, develop ]
  push:
    branches: [ main ]

jobs:
  evaluate:
    runs-on: ubuntu-latest
    
    steps:
    - name: Checkout code
      uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    
    - name: Run evaluation
      run: |
        python -m eaas.cli evaluate --config configs/eval_config.yaml
    
    - name: Check regression
      run: |
        python -m eaas.cli ci-gate \\
          --baseline production-v1.0 \\
          --metrics-file eval_results/latest_metrics.json \\
          --threshold 0.05
    
    - name: Upload results
      if: always()
      uses: actions/upload-artifact@v3
      with:
        name: evaluation-results
        path: eval_results/
    
    - name: Comment PR
      if: github.event_name == 'pull_request'
      uses: actions/github-script@v6
      with:
        script: |
          const fs = require('fs');
          const results = JSON.parse(fs.readFileSync('eval_results/latest_metrics.json'));
          
          const comment = `## 🔬 Evaluation Results
          
          | Metric | Value |
          |--------|-------|
          ${Object.entries(results).map(([k, v]) => `| ${k} | ${v.toFixed(4)} |`).join('\\n')}
          
          ✅ All checks passed!`;
          
          github.rest.issues.createComment({
            issue_number: context.issue.number,
            owner: context.repo.owner,
            repo: context.repo.repo,
            body: comment
          });
"""
    return workflow


def create_gitlab_ci_config() -> str:
    """
    Generate GitLab CI configuration for automated evaluation.
    
    Returns:
        YAML CI config content
    """
    config = """stages:
  - evaluate
  - gate

variables:
  BASELINE_ID: "production-v1.0"
  THRESHOLD: "0.05"

evaluate:
  stage: evaluate
  image: python:3.9
  script:
    - pip install -r requirements.txt
    - python -m eaas.cli evaluate --config configs/eval_config.yaml
  artifacts:
    paths:
      - eval_results/
    expire_in: 1 week

regression_gate:
  stage: gate
  image: python:3.9
  script:
    - pip install -r requirements.txt
    - python -m eaas.cli ci-gate 
        --baseline $BASELINE_ID 
        --metrics-file eval_results/latest_metrics.json 
        --threshold $THRESHOLD
  dependencies:
    - evaluate
  only:
    - merge_requests
    - main
"""
    return config


def setup_ci_integration(ci_type: str = "github"):
    """
    Set up CI/CD integration files.
    
    Args:
        ci_type: 'github' or 'gitlab'
    """
    if ci_type == "github":
        workflow_dir = Path(".github/workflows")
        workflow_dir.mkdir(parents=True, exist_ok=True)
        
        workflow_file = workflow_dir / "eaas_evaluation.yml"
        with open(workflow_file, 'w') as f:
            f.write(create_github_action_workflow())
        
        print(f"✓ GitHub Actions workflow created: {workflow_file}")
    
    elif ci_type == "gitlab":
        config_file = Path(".gitlab-ci.yml")
        with open(config_file, 'w') as f:
            f.write(create_gitlab_ci_config())
        
        print(f"✓ GitLab CI config created: {config_file}")
    
    else:
        raise ValueError(f"Unknown CI type: {ci_type}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        ci_type = sys.argv[1]
    else:
        ci_type = "github"
    
    setup_ci_integration(ci_type)
