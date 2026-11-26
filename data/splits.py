"""Leakage-resistant site split requested for the DRIAMS experiment."""

import numpy as np

TRAIN_SITES = ("DRIAMS-A",)
VALIDATION_SITES = ("DRIAMS-D", "DRIAMS-C")
TEST_SITES = ("DRIAMS-B",)

TRAIN_YEARS = (2015, 2016)
VALIDATION_YEARS = (2017,)
TEST_YEARS = (2018,)


def split_sites(sites):
    """Return sample/edge indices by source site."""
    train = [i for i, site in enumerate(sites) if site in TRAIN_SITES]
    validation = [i for i, site in enumerate(sites) if site in VALIDATION_SITES]
    test = [i for i, site in enumerate(sites) if site in TEST_SITES]
    return train, validation, test


def split_years(
    years,
    sites=None,
    train_years=TRAIN_YEARS,
    val_years=VALIDATION_YEARS,
    test_years=TEST_YEARS,
    site_filter=None,
):
    """Return sample/edge indices partitioned temporally by collection year."""
    train_set = {str(y).strip() for y in train_years}
    val_set = {str(y).strip() for y in val_years}
    test_set = {str(y).strip() for y in test_years}
    allowed_sites = (
        {str(s).strip() for s in site_filter} if site_filter is not None else None
    )

    train, validation, test = [], [], []
    for i, year in enumerate(years):
        if allowed_sites is not None and sites is not None:
            if str(sites[i]).strip() not in allowed_sites:
                continue
        y_str = str(year).strip()
        if y_str in train_set:
            train.append(i)
        elif y_str in val_set:
            validation.append(i)
        elif y_str in test_set:
            test.append(i)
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
