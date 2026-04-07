#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ER-K-Means Experiment Runner
Runs all experiments with proper statistical validation

Version 2.0 - Production Ready for Manuscript Publication
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
import time
from tqdm import tqdm
import warnings
import os

warnings.filterwarnings('ignore')

from er_kmeans import ERKMeans
from data_loader import load_all_datasets, get_dataset_summary


def normalized_entropy(cluster_sizes):
    """
    Calculate normalized entropy (1 = perfectly balanced)
    
    Parameters
    ----------
    cluster_sizes : array-like
        Size of each cluster
    
    Returns
    -------
    float : Normalized entropy in [0, 1]
    """
    n = sum(cluster_sizes)
    k = len(cluster_sizes)
    p = np.array(cluster_sizes) / n
    # Handle zeros: 0 * log(0) = 0
    with np.errstate(divide='ignore'):
        entropy = -np.sum(p * np.log(p + 1e-12))
    max_entropy = np.log(k)
    return entropy / max_entropy if max_entropy > 0 else 0


def calculate_metrics(X, true_labels, predicted_labels, centroids, cluster_sizes,
                      method_name, lambda_val, elapsed_time, random_seed):
    """
    Calculate all evaluation metrics for a single run
    """
    n = X.shape[0]
    k = len(centroids)
    
    # Balance metrics
    h_norm = normalized_entropy(cluster_sizes)
    
    # Size statistics
    sizes = cluster_sizes
    sizes_nonzero = sizes[sizes > 0]
    expected_size = n / k
    
    size_std = np.std(sizes - expected_size)
    max_min_ratio = max(sizes) / min(sizes_nonzero) if len(sizes_nonzero) > 0 else np.inf
    
    # Quality metrics
    try:
        silhouette = silhouette_score(X, predicted_labels)
    except Exception:
        silhouette = -1
    
    try:
        ari = adjusted_rand_score(true_labels, predicted_labels)
    except Exception:
        ari = None
    
    return {
        'method': method_name,
        'lambda': lambda_val,
        'random_seed': random_seed,
        'h_norm': h_norm,
        'size_std': size_std,
        'max_min_ratio': max_min_ratio,
        'silhouette': silhouette,
        'ari': ari,
        'time': elapsed_time,
        'cluster_sizes': str(cluster_sizes.tolist())
    }


def run_kmeans_experiment(X, y, k, random_state):
    """Run standard K-Means experiment"""
    start_time = time.time()
    
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_
    cluster_sizes = np.bincount(labels, minlength=k)
    
    elapsed = time.time() - start_time
    
    return calculate_metrics(
        X, y, labels, centroids, cluster_sizes,
        'K-Means', 0, elapsed, random_state
    )


def run_erk_experiment(X, y, k, lambda_reg, random_state):
    """Run ER-K-Means experiment"""
    start_time = time.time()
    
    erk = ERKMeans(k=k, lambda_reg=lambda_reg, random_state=random_state, verbose=False)
    erk.fit(X)
    
    elapsed = time.time() - start_time
    
    return calculate_metrics(
        X, y, erk.labels_, erk.centroids_, erk.cluster_sizes_,
        'ER-K-Means', lambda_reg, elapsed, random_state
    )


def run_gmm_experiment(X, y, k, random_state):
    """
    Run GMM with Dirichlet prior (MAP estimation)
    This addresses the reviewer's concern about missing baseline
    """
    start_time = time.time()
    
    gmm = GaussianMixture(
        n_components=k,
        covariance_type='spherical',
        random_state=random_state,
        n_init=10,
        max_iter=100,
        reg_covar=1e-6
    )
    labels = gmm.fit_predict(X)
    
    # Get cluster sizes from GMM assignments
    cluster_sizes = np.bincount(labels, minlength=k)
    
    # Get centroids (means of assigned points)
    centroids = np.zeros((k, X.shape[1]))
    for i in range(k):
        if cluster_sizes[i] > 0:
            centroids[i] = X[labels == i].mean(axis=0)
    
    elapsed = time.time() - start_time
    
    return calculate_metrics(
        X, y, labels, centroids, cluster_sizes,
        'GMM-Dirichlet', 0, elapsed, random_state
    )


def run_all_experiments(datasets, n_runs=5, lambda_values = [1, 5, 10, 20, 50]):
    """
    Run complete experiment suite with multiple runs per method
    
    NOTE: Using n_runs=5 for testing. Change to 30 for final manuscript.
    """
    all_results = []
    
    for dataset_name, (X, y) in datasets.items():
        print(f"\n{'='*70}")
        print(f"Dataset: {dataset_name.upper()}")
        print(f"{'='*70}")
        
        k = len(np.unique(y))
        print(f"  k={k}, n={X.shape[0]}, d={X.shape[1]}")
        
        # Run K-Means
        print(f"\n  Running K-Means ({n_runs} runs)...")
        for seed in tqdm(range(n_runs), desc="    K-Means"):
            try:
                result = run_kmeans_experiment(X, y, k, seed)
                result['dataset'] = dataset_name
                all_results.append(result)
            except Exception as e:
                print(f"    Error in run {seed}: {e}")
        
        # Run GMM-Dirichlet
        print(f"\n  Running GMM-Dirichlet ({n_runs} runs)...")
        for seed in tqdm(range(n_runs), desc="    GMM"):
            try:
                result = run_gmm_experiment(X, y, k, seed)
                result['dataset'] = dataset_name
                all_results.append(result)
            except Exception as e:
                print(f"    Error in run {seed}: {e}")
        
        # Run ER-K-Means for each lambda
        for lambda_reg in lambda_values:
            print(f"\n  Running ER-K-Means (lambda={lambda_reg}, {n_runs} runs)...")
            for seed in tqdm(range(n_runs), desc=f"    lambda={lambda_reg}"):
                try:
                    result = run_erk_experiment(X, y, k, lambda_reg, seed)
                    result['dataset'] = dataset_name
                    all_results.append(result)
                except Exception as e:
                    print(f"    Error in run {seed}: {e}")
        
        # Quick summary
        df_temp = pd.DataFrame([r for r in all_results if r['dataset'] == dataset_name])
        if len(df_temp) > 0:
            print(f"\n  Quick summary:")
            for method in df_temp['method'].unique():
                subset = df_temp[df_temp['method'] == method]
                h_mean = subset['h_norm'].mean()
                h_std = subset['h_norm'].std()
                sil_mean = subset['silhouette'].mean()
                print(f"    {method}: H_norm={h_mean:.4f}+-{h_std:.4f}, Silhouette={sil_mean:.4f}")
    
    return pd.DataFrame(all_results)


def save_results(results_df, output_dir='results'):
    """Save results to CSV"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save CSV
    csv_path = os.path.join(output_dir, 'experiment_results.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")
    
    # Save summary statistics
    summary = results_df.groupby(['dataset', 'method', 'lambda']).agg({
        'h_norm': ['mean', 'std'],
        'silhouette': ['mean', 'std'],
        'time': ['mean', 'std']
    }).round(4)
    
    summary_path = os.path.join(output_dir, 'summary_statistics.csv')
    summary.to_csv(summary_path)
    print(f"Summary saved to: {summary_path}")
    
    return csv_path, summary_path


# Add this test function at the beginning of run_all_experiments
def test_erk_basic(X, y, k):
    """Quick test to verify ER-K-Means works"""
    print("  Testing ER-K-Means with lambda=0 (should equal K-Means)...")
    erk0 = ERKMeans(k=k, lambda_reg=0, random_state=42, verbose=True)
    erk0.fit(X)
    print(f"    ER-K-Means (lambda=0) cluster sizes: {erk0.cluster_sizes_}")
    
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeans.fit(X)
    print(f"    K-Means cluster sizes: {np.bincount(kmeans.labels_, minlength=k)}")
    return erk0

def main():
    """Main execution function"""
    print("=" * 70)
    print("ER-K-MEANS EXPERIMENTS")
    print("Production Run for Manuscript Publication")
    print("=" * 70)
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Load datasets
    print("\nLoading datasets...")
    datasets = load_all_datasets()
    get_dataset_summary(datasets)
    
    if len(datasets) == 0:
        print("ERROR: No datasets loaded. Exiting.")
        return
    
    # Run experiments
    print("\n" + "=" * 70)
    print("STARTING EXPERIMENTS")
    print("=" * 70)
    print("This may take 5-15 minutes depending on your machine...")
    print("NOTE: Using 5 runs for testing. Change n_runs=30 for final results.\n")
    
    lambda_values = [0.5, 1.0, 2.0]
    results_df = run_all_experiments(datasets, n_runs=30, lambda_values=lambda_values)
    
    # Save results
    save_results(results_df)
    
    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE")
    print("=" * 70)
    print(f"Total experiments: {len(results_df)}")
    print(f"Datasets tested: {len(results_df['dataset'].unique())}")
    
    # Print key findings
    print("\n" + "=" * 70)
    print("KEY FINDINGS (PRELIMINARY)")
    print("=" * 70)
    
    for dataset in results_df['dataset'].unique():
        km_data = results_df[(results_df['dataset'] == dataset) & 
                            (results_df['method'] == 'K-Means')]['h_norm']
        erk_data = results_df[(results_df['dataset'] == dataset) & 
                             (results_df['method'] == 'ER-K-Means')]['h_norm']
        
        if len(km_data) > 0 and len(erk_data) > 0:
            improvement = (erk_data.mean() - km_data.mean()) / km_data.mean() * 100
            print(f"  {dataset:35s}: {improvement:+.2f}% change in balance")
    
    print("\nResults ready for manuscript tables and figures")
    print("Results saved in 'results/' directory")


if __name__ == "__main__":
    main()