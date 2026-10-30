"""Utility functions for drug model training."""
import pandas as pd
from pathlib import Path


def get_site_unique_drugs(site_name, comparison_csv_path):
    """Extract drugs unique to a specific site.
    
    Args:
        site_name: Name of the site (e.g., 'DRIAMS-A')
        comparison_csv_path: Path to the antibiotics comparison CSV file
        
    Returns:
        List of drug names that are unique to the specified site
    """
    df = pd.read_csv(comparison_csv_path)
    
    # Validate required columns
    required_sites = ['DRIAMS-A', 'DRIAMS-B', 'DRIAMS-C', 'DRIAMS-D']
    if 'Antibiotic' not in df.columns:
        raise ValueError(f"CSV must contain 'Antibiotic' column")
    
    missing_sites = [s for s in required_sites if s not in df.columns]
    if missing_sites:
        raise ValueError(f"CSV missing site columns: {missing_sites}")
    
    if site_name not in required_sites:
        raise ValueError(f"site_name must be one of {required_sites}")
    
    # Find drugs where the specified site has "Yes" and all other sites have "No"
    other_sites = [s for s in required_sites if s != site_name]
    
    mask = (df[site_name] == 'Yes')
    for other_site in other_sites:
        mask &= (df[other_site] == 'No')
    
    unique_drugs = df.loc[mask, 'Antibiotic'].tolist()
    
    return unique_drugs
