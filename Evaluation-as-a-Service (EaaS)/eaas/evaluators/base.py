"""
Domain-Specific Evaluators
Evaluators for different ML tasks: classification, regression, LLMs, agents.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import time
import numpy as np


class BaseEvaluator(ABC):
    """Base class for all evaluators."""
    
    @abstractmethod
    def evaluate(
        self,
        target: Any,
        dataset: Any,
        metric_names: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        Evaluate target on dataset.
        
        Returns:
            metrics: Dict of metric values
            details: Additional evaluation details
        """
        pass


class ClassificationEvaluator(BaseEvaluator):
    """Evaluator for classification models."""
    
    def evaluate(
        self,
        model: Any,
        dataset: Any,
        metric_names: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Evaluate classification model."""
        from eaas.metrics.core import compute_metrics
        
        # Extract data
        X, y = self._extract_data(dataset)
        
        # Get predictions
        predictions, probabilities, latencies = self._predict(model, X)
        
        # Compute metrics
        metrics, details = compute_metrics(
            predictions=predictions,
            targets=y,
            metric_names=metric_names,
            probabilities=probabilities,
            latencies=latencies
        )
        
        # Add confusion matrix
        from sklearn.metrics import confusion_matrix
        details['confusion_matrix'] = confusion_matrix(y, predictions).tolist()
        
        return metrics, details
    
    def _extract_data(self, dataset: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Extract features and labels from dataset."""
        if isinstance(dataset, tuple):
            return dataset[0], dataset[1]
        elif isinstance(dataset, dict):
            return dataset['X'], dataset['y']
        elif hasattr(dataset, 'data') and hasattr(dataset, 'target'):
            return dataset.data, dataset.target
        else:
            raise ValueError("Unsupported dataset format")
    
    def _predict(self, model: Any, X: np.ndarray) -> Tuple[List, np.ndarray, List[float]]:
        """Get predictions with timing."""
        predictions = []
        probabilities = []
        latencies = []
        
        for sample in X:
            start = time.time()
            
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba([sample])[0]
                pred = np.argmax(proba)
                probabilities.append(proba)
            else:
                pred = model.predict([sample])[0]
            
            predictions.append(pred)
            latencies.append(time.time() - start)
        
        probabilities = np.array(probabilities) if probabilities else None
        
        return predictions, probabilities, latencies


class RegressionEvaluator(BaseEvaluator):
    """Evaluator for regression models."""
    
    def evaluate(
        self,
        model: Any,
        dataset: Any,
        metric_names: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Evaluate regression model."""
        from eaas.metrics.core import compute_metrics
        
        X, y = self._extract_data(dataset)
        predictions, latencies = self._predict(model, X)
        
        metrics, details = compute_metrics(
            predictions=predictions,
            targets=y,
            metric_names=metric_names,
            latencies=latencies
        )
        
        # Add residual statistics
        residuals = np.array(y) - np.array(predictions)
        details['residuals'] = {
            'mean': float(np.mean(residuals)),
            'std': float(np.std(residuals)),
            'min': float(np.min(residuals)),
            'max': float(np.max(residuals))
        }
        
        return metrics, details
    
    def _extract_data(self, dataset: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Extract features and targets."""
        if isinstance(dataset, tuple):
            return dataset[0], dataset[1]
        elif isinstance(dataset, dict):
            return dataset['X'], dataset['y']
        else:
            raise ValueError("Unsupported dataset format")
    
    def _predict(self, model: Any, X: np.ndarray) -> Tuple[List[float], List[float]]:
        """Get predictions with timing."""
        predictions = []
        latencies = []
        
        for sample in X:
            start = time.time()
            pred = model.predict([sample])[0]
            predictions.append(pred)
            latencies.append(time.time() - start)
        
        return predictions, latencies


class LLMEvaluator(BaseEvaluator):
    """Evaluator for LLMs and prompt templates."""
    
    def evaluate(
        self,
        llm_or_prompt: Any,
        dataset: Any,
        metric_names: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Evaluate LLM or prompt template."""
        from eaas.metrics.llm_metrics import LLMMetricRegistry
        
        # Extract prompts and expected outputs
        prompts, expected_outputs, contexts = self._extract_data(dataset)
        
        # Generate outputs
        outputs = self._generate(llm_or_prompt, prompts)
        
        # Compute LLM-specific metrics
        metrics = {}
        details = {}
        
        for metric_name in metric_names:
            metric = LLMMetricRegistry.get(metric_name)
            
            if metric_name == 'consistency':
                # Generate multiple times for consistency
                multi_outputs = [self._generate(llm_or_prompt, prompts) for _ in range(3)]
                score = metric.compute(multi_outputs)
            
            elif metric_name == 'faithfulness':
                score = metric.compute(outputs, contexts)
            
            elif metric_name == 'toxicity':
                score = metric.compute(outputs)
            
            elif metric_name == 'relevance':
                score = metric.compute(outputs, prompts)
            
            else:
                score = 0.0
            
            metrics[metric_name] = score
        
        details['sample_outputs'] = outputs[:5]  # First 5 for inspection
        
        return metrics, details
    
    def _extract_data(self, dataset: Any) -> Tuple[List[str], List[str], List[str]]:
        """Extract prompts, expected outputs, and contexts."""
        if isinstance(dataset, dict):
            prompts = dataset.get('prompts', [])
            expected = dataset.get('expected_outputs', [])
            contexts = dataset.get('contexts', [''] * len(prompts))
        else:
            prompts = [str(item) for item in dataset]
            expected = []
            contexts = [''] * len(prompts)
        
        return prompts, expected, contexts
    
    def _generate(self, llm_or_prompt: Any, prompts: List[str]) -> List[str]:
        """Generate outputs from LLM or prompt template."""
        outputs = []
        
        for prompt in prompts:
            if callable(llm_or_prompt):
                # LLM is a callable
                output = llm_or_prompt(prompt)
            elif hasattr(llm_or_prompt, 'generate'):
                # LLM has generate method
                output = llm_or_prompt.generate(prompt)
            elif isinstance(llm_or_prompt, str):
                # Prompt template
                output = llm_or_prompt.format(input=prompt)
            else:
                output = str(llm_or_prompt)
            
            outputs.append(output)
        
        return outputs


class AgentEvaluator(BaseEvaluator):
    """Evaluator for agent workflows."""
    
    def evaluate(
        self,
        agent: Any,
        dataset: Any,
        metric_names: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Evaluate agent on tasks."""
        # Extract tasks
        tasks = self._extract_tasks(dataset)
        
        # Execute agent on tasks
        results = []
        latencies = []
        
        for task in tasks:
            start = time.time()
            result = self._execute_agent(agent, task)
            latencies.append(time.time() - start)
            results.append(result)
        
        # Compute success rate
        success_rate = sum(1 for r in results if r.get('success', False)) / len(results)
        
        metrics = {
            'success_rate': success_rate,
            'avg_latency_ms': np.mean(latencies) * 1000,
            'completion_rate': sum(1 for r in results if r.get('completed', False)) / len(results)
        }
        
        details = {
            'task_results': results[:5],
            'latencies': latencies
        }
        
        return metrics, details
    
    def _extract_tasks(self, dataset: Any) -> List[Dict]:
        """Extract agent tasks from dataset."""
        if isinstance(dataset, list):
            return dataset
        elif isinstance(dataset, dict):
            return dataset.get('tasks', [])
        else:
            return []
    
    def _execute_agent(self, agent: Any, task: Dict) -> Dict:
        """Execute agent on single task."""
        try:
            if hasattr(agent, 'run'):
                result = agent.run(task)
            elif callable(agent):
                result = agent(task)
            else:
                result = {'success': False, 'error': 'Agent not callable'}
            
            return result if isinstance(result, dict) else {'success': True, 'result': result}
        
        except Exception as e:
            return {'success': False, 'error': str(e)}


class EvaluatorFactory:
    """Factory for creating appropriate evaluators."""
    
    _evaluators = {
        'classification': ClassificationEvaluator,
        'regression': RegressionEvaluator,
        'llm': LLMEvaluator,
        'generation': LLMEvaluator,
        'agent': AgentEvaluator,
    }
    
    @classmethod
    def create(cls, task_type: str) -> BaseEvaluator:
        """Create evaluator for task type."""
        if task_type not in cls._evaluators:
            raise ValueError(f"Unknown task type: {task_type}")
        return cls._evaluators[task_type]()
