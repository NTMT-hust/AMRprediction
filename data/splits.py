"""Leakage-resistant site split requested for the DRIAMS experiment."""

import numpy as np

TRAIN_SITES = ("DRIAMS-A",)
VALIDATION_SITES = ("DRIAMS-D", "DRIAMS-C")
TEST_SITES = ("DRIAMS-B",)


def split_sites(sites):
    """Return sample/edge indices by source site."""
    train = [i for i, site in enumerate(sites) if site in TRAIN_SITES]
    validation = [i for i, site in enumerate(sites) if site in VALIDATION_SITES]
    test = [i for i, site in enumerate(sites) if site in TEST_SITES]
    return train, validation, test


def split_random(total_samples, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    """
    Randomly split data into train/val/test sets with specified ratios.
    
    Args:
        total_samples: Total number of samples
        train_ratio: Proportion for training (default: 0.7)
        val_ratio: Proportion for validation (default: 0.2)
        test_ratio: Proportion for testing (default: 0.1)
        seed: Random seed for reproducibility
        
    Returns:
        train_indices, val_indices, test_indices
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    rng = np.random.RandomState(seed)
    indices = np.arange(total_samples)
    rng.shuffle(indices)
    
    train_size = int(total_samples * train_ratio)
    val_size = int(total_samples * val_ratio)
    
    train_indices = indices[:train_size].tolist()
    val_indices = indices[train_size:train_size + val_size].tolist()
    test_indices = indices[train_size + val_size:].tolist()
    
    return train_indices, val_indices, test_indices
