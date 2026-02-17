"""
Dataset Management
Versioned datasets with leakage detection and synthetic generation.
"""
import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class DatasetMetadata:
    """Metadata for versioned datasets."""
    dataset_id: str
    name: str
    version: str
    task_type: str
    num_samples: int
    features: List[str]
    target_column: Optional[str]
    split: str  # train, val, test
    hash: str
    created_at: str
    source: str = "unknown"
    
    def to_dict(self) -> Dict:
        return asdict(self)


class DatasetManager:
    """Manage evaluation datasets with versioning."""
    
    def __init__(self, datasets_dir: Path = Path("./datasets")):
        self.datasets_dir = datasets_dir
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.datasets_dir / "metadata.json"
        self._load_metadata()
    
    def _load_metadata(self):
        """Load dataset metadata registry."""
        if self.metadata_file.exists():
            with open(self.metadata_file) as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}
    
    def _save_metadata(self):
        """Save dataset metadata registry."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def register_dataset(
        self,
        dataset_id: str,
        data: Any,
        metadata: DatasetMetadata
    ):
        """Register a new dataset version."""
        # Compute hash for integrity
        data_hash = self._compute_hash(data)
        metadata.hash = data_hash
        
        # Save dataset
        dataset_path = self.datasets_dir / f"{dataset_id}.npz"
        if isinstance(data, dict):
            np.savez(dataset_path, **data)
        else:
            np.savez(dataset_path, data=data)
        
        # Update metadata
        self.metadata[dataset_id] = metadata.to_dict()
        self._save_metadata()
    
    def load_dataset(self, dataset_id: str) -> Tuple[Any, DatasetMetadata]:
        """Load dataset by ID."""
        if dataset_id not in self.metadata:
            raise ValueError(f"Dataset {dataset_id} not found")
        
        dataset_path = self.datasets_dir / f"{dataset_id}.npz"
        data = np.load(dataset_path, allow_pickle=True)
        
        metadata = DatasetMetadata(**self.metadata[dataset_id])
        
        return data, metadata
    
    def _compute_hash(self, data: Any) -> str:
        """Compute deterministic hash of dataset."""
        if isinstance(data, dict):
            data_str = json.dumps({k: str(v) for k, v in data.items()}, sort_keys=True)
        else:
            data_str = str(data)
        return hashlib.sha256(data_str.encode()).hexdigest()[:16]
    
    def detect_leakage(
        self,
        train_dataset_id: str,
        eval_dataset_id: str,
        threshold: float = 0.01
    ) -> Dict[str, Any]:
        """
        Detect potential data leakage between train and eval sets.
        
        Returns:
            Report with leakage statistics
        """
        train_data, _ = self.load_dataset(train_dataset_id)
        eval_data, _ = self.load_dataset(eval_dataset_id)
        
        # Extract samples
        train_samples = self._extract_samples(train_data)
        eval_samples = self._extract_samples(eval_data)
        
        # Find overlaps
        train_hashes = {self._hash_sample(s) for s in train_samples}
        eval_hashes = {self._hash_sample(s) for s in eval_samples}
        
        overlap = train_hashes & eval_hashes
        overlap_ratio = len(overlap) / len(eval_hashes) if eval_hashes else 0
        
        report = {
            "train_samples": len(train_samples),
            "eval_samples": len(eval_samples),
            "overlapping_samples": len(overlap),
            "overlap_ratio": overlap_ratio,
            "leakage_detected": overlap_ratio > threshold,
            "severity": "high" if overlap_ratio > 0.1 else "medium" if overlap_ratio > threshold else "low"
        }
        
        return report
    
    def _extract_samples(self, data: Any) -> List:
        """Extract samples from dataset."""
        if isinstance(data, np.lib.npyio.NpzFile):
            # Get first array
            key = list(data.keys())[0]
            return list(data[key])
        return list(data)
    
    def _hash_sample(self, sample: Any) -> str:
        """Hash individual sample."""
        return hashlib.md5(str(sample).encode()).hexdigest()


class SyntheticDataGenerator:
    """Generate synthetic evaluation data for edge cases."""
    
    @staticmethod
    def generate_classification(
        n_samples: int = 100,
        n_features: int = 10,
        n_classes: int = 2,
        noise_level: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic classification data."""
        from sklearn.datasets import make_classification
        
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            n_informative=max(2, n_features // 2),
            n_redundant=n_features // 4,
            flip_y=noise_level,
            random_state=42
        )
        
        return X, y
    
    @staticmethod
    def generate_regression(
        n_samples: int = 100,
        n_features: int = 10,
        noise_level: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic regression data."""
        from sklearn.datasets import make_regression
        
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(2, n_features // 2),
            noise=noise_level * 10,
            random_state=42
        )
        
        return X, y
    
    @staticmethod
    def generate_adversarial_text(
        base_texts: List[str],
        perturbation_type: str = "typo"
    ) -> List[str]:
        """Generate adversarial text examples."""
        perturbed = []
        
        for text in base_texts:
            if perturbation_type == "typo":
                # Random character swap
                if len(text) > 2:
                    idx = np.random.randint(0, len(text) - 1)
                    text_list = list(text)
                    text_list[idx], text_list[idx + 1] = text_list[idx + 1], text_list[idx]
                    perturbed.append(''.join(text_list))
                else:
                    perturbed.append(text)
            
            elif perturbation_type == "case":
                # Random case change
                perturbed.append(text.swapcase())
            
            elif perturbation_type == "whitespace":
                # Add/remove whitespace
                perturbed.append(text.replace(" ", "  "))
            
            else:
                perturbed.append(text)
        
        return perturbed
    
    @staticmethod
    def generate_edge_cases(
        task_type: str,
        n_samples: int = 50
    ) -> List[Dict[str, Any]]:
        """Generate edge case test samples."""
        edge_cases = []
        
        if task_type == "text_classification":
            edge_cases = [
                {"text": "", "label": "empty"},
                {"text": "a" * 1000, "label": "very_long"},
                {"text": "!@#$%^&*()", "label": "special_chars"},
                {"text": "   ", "label": "whitespace"},
                {"text": "123456789", "label": "numbers_only"},
            ]
        
        elif task_type == "regression":
            edge_cases = [
                {"features": [0] * 10, "target": 0},
                {"features": [1e6] * 10, "target": 1e6},
                {"features": [-1e6] * 10, "target": -1e6},
                {"features": [np.nan] * 10, "target": 0},
            ]
        
        # Replicate to reach n_samples
        while len(edge_cases) < n_samples:
            edge_cases.extend(edge_cases[:min(len(edge_cases), n_samples - len(edge_cases))])
        
        return edge_cases[:n_samples]
