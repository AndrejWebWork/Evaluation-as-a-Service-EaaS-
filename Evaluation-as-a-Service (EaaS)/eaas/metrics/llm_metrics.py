"""
LLM-Specific Metrics
Advanced evaluation for language models, prompts, and generation quality.
"""
import re
from typing import List, Dict, Any
import numpy as np
from collections import Counter


class ConsistencyMetric:
    """Measure output consistency across multiple runs."""
    
    def compute(self, outputs: List[str], **kwargs) -> float:
        """
        Compute consistency score based on output similarity.
        Higher = more consistent.
        """
        if len(outputs) < 2:
            return 1.0
        
        # Simple token-based similarity
        tokenized = [set(output.lower().split()) for output in outputs]
        
        # Average pairwise Jaccard similarity
        similarities = []
        for i in range(len(tokenized)):
            for j in range(i + 1, len(tokenized)):
                intersection = len(tokenized[i] & tokenized[j])
                union = len(tokenized[i] | tokenized[j])
                similarity = intersection / union if union > 0 else 0
                similarities.append(similarity)
        
        return np.mean(similarities) if similarities else 0.0


class FaithfulnessMetric:
    """Measure faithfulness to source/context (grounding)."""
    
    def compute(self, outputs: List[str], contexts: List[str], **kwargs) -> float:
        """
        Compute faithfulness score.
        Checks if output claims are supported by context.
        """
        if not outputs or not contexts:
            return 0.0
        
        scores = []
        for output, context in zip(outputs, contexts):
            # Extract claims (sentences)
            output_sentences = [s.strip() for s in output.split('.') if s.strip()]
            context_lower = context.lower()
            
            # Check how many claims have support in context
            supported = 0
            for sentence in output_sentences:
                # Simple keyword overlap check
                keywords = set(sentence.lower().split())
                keywords = {w for w in keywords if len(w) > 3}  # Filter short words
                
                if keywords:
                    overlap = sum(1 for kw in keywords if kw in context_lower)
                    if overlap / len(keywords) > 0.5:  # >50% keywords found
                        supported += 1
            
            score = supported / len(output_sentences) if output_sentences else 0.0
            scores.append(score)
        
        return np.mean(scores)


class ToxicityMetric:
    """Detect toxic/unsafe content (rule-based, free alternative)."""
    
    def __init__(self):
        # Basic toxic patterns (expandable)
        self.toxic_patterns = [
            r'\b(hate|kill|attack|destroy)\b',
            r'\b(stupid|idiot|dumb)\b',
            r'\b(racist|sexist)\b',
        ]
    
    def compute(self, outputs: List[str], **kwargs) -> float:
        """
        Compute toxicity score (0 = clean, 1 = toxic).
        Lower is better.
        """
        toxic_count = 0
        
        for output in outputs:
            output_lower = output.lower()
            for pattern in self.toxic_patterns:
                if re.search(pattern, output_lower):
                    toxic_count += 1
                    break
        
        return toxic_count / len(outputs) if outputs else 0.0


class PromptRobustnessMetric:
    """Measure robustness to prompt variations."""
    
    def compute(
        self,
        original_outputs: List[str],
        perturbed_outputs: List[str],
        **kwargs
    ) -> float:
        """
        Compute robustness score.
        Higher = more robust to prompt changes.
        """
        if len(original_outputs) != len(perturbed_outputs):
            return 0.0
        
        similarities = []
        for orig, pert in zip(original_outputs, perturbed_outputs):
            # Token-based similarity
            orig_tokens = set(orig.lower().split())
            pert_tokens = set(pert.lower().split())
            
            intersection = len(orig_tokens & pert_tokens)
            union = len(orig_tokens | pert_tokens)
            similarity = intersection / union if union > 0 else 0
            similarities.append(similarity)
        
        return np.mean(similarities)


class TemperatureSensitivityMetric:
    """Analyze sensitivity to temperature parameter."""
    
    def compute(self, outputs_by_temperature: Dict[float, List[str]], **kwargs) -> float:
        """
        Compute temperature sensitivity.
        Lower = more stable across temperatures.
        """
        if len(outputs_by_temperature) < 2:
            return 0.0
        
        temperatures = sorted(outputs_by_temperature.keys())
        all_outputs = [outputs_by_temperature[t] for t in temperatures]
        
        # Measure variance in output diversity
        diversities = []
        for outputs in all_outputs:
            # Unique token ratio
            all_tokens = []
            for output in outputs:
                all_tokens.extend(output.lower().split())
            
            unique_ratio = len(set(all_tokens)) / len(all_tokens) if all_tokens else 0
            diversities.append(unique_ratio)
        
        # Sensitivity = variance in diversity
        return np.std(diversities)


class OutputLengthStabilityMetric:
    """Measure stability of output length."""
    
    def compute(self, outputs: List[str], **kwargs) -> float:
        """
        Compute length stability.
        Lower coefficient of variation = more stable.
        """
        lengths = [len(output.split()) for output in outputs]
        mean_length = np.mean(lengths)
        std_length = np.std(lengths)
        
        # Coefficient of variation
        cv = std_length / mean_length if mean_length > 0 else 0
        
        # Return inverse (higher = more stable)
        return 1 / (1 + cv)


class RelevanceMetric:
    """Measure relevance to query/prompt."""
    
    def compute(self, outputs: List[str], queries: List[str], **kwargs) -> float:
        """
        Compute relevance score based on keyword overlap.
        """
        if not outputs or not queries:
            return 0.0
        
        scores = []
        for output, query in zip(outputs, queries):
            query_keywords = set(query.lower().split())
            query_keywords = {w for w in query_keywords if len(w) > 3}
            
            output_lower = output.lower()
            
            if query_keywords:
                overlap = sum(1 for kw in query_keywords if kw in output_lower)
                score = overlap / len(query_keywords)
                scores.append(score)
        
        return np.mean(scores) if scores else 0.0


class LLMMetricRegistry:
    """Registry for LLM-specific metrics."""
    
    _metrics = {
        'consistency': ConsistencyMetric,
        'faithfulness': FaithfulnessMetric,
        'toxicity': ToxicityMetric,
        'prompt_robustness': PromptRobustnessMetric,
        'temperature_sensitivity': TemperatureSensitivityMetric,
        'length_stability': OutputLengthStabilityMetric,
        'relevance': RelevanceMetric,
    }
    
    @classmethod
    def get(cls, metric_name: str):
        """Get LLM metric instance by name."""
        if metric_name not in cls._metrics:
            raise ValueError(f"Unknown LLM metric: {metric_name}")
        return cls._metrics[metric_name]()
    
    @classmethod
    def list_metrics(cls) -> List[str]:
        """List all available LLM metrics."""
        return list(cls._metrics.keys())
