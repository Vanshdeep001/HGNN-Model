import os
import time
import json
from datetime import datetime
import argparse
from experiment_hyperparameters import HyperparameterExperiment
from experiment_architectures import ArchitectureExperiment
from experiment_datasets import DatasetExperiment

def run_hyperparameter_experiments(n_experiments=20, max_epochs=50, search_type='random'):
    """Run hyperparameter optimization experiments"""
    print("="*80)
    print("HYPERPARAMETER OPTIMIZATION EXPERIMENTS")
    print("="*80)
    
    experiment = HyperparameterExperiment()
    results = experiment.run_experiments(
        search_type=search_type,
        n_experiments=n_experiments,
        max_epochs=max_epochs
    )
    
    filename = experiment.save_results()
    experiment.print_summary()
    
    return results, filename

def run_architecture_experiments(max_epochs=50, architectures=None):
    """Run architecture comparison experiments"""
    print("="*80)
    print("ARCHITECTURE COMPARISON EXPERIMENTS")
    print("="*80)
    
    experiment = ArchitectureExperiment()
    results = experiment.run_architecture_experiments(
        max_epochs=max_epochs,
        architectures=architectures
    )
    
    filename = experiment.save_results()
    experiment.print_summary()
    
    return results, filename

def run_dataset_experiments(max_epochs=50, experiment_type='all'):
    """Run dataset and feature experiments"""
    print("="*80)
    print("DATASET AND FEATURE EXPERIMENTS")
    print("="*80)
    
    experiment = DatasetExperiment()
    
    if experiment_type == 'features':
        results = experiment.run_feature_ablation_study(max_epochs=max_epochs)
    elif experiment_type == 'hypergraph':
        results = experiment.run_hypergraph_ablation_study(max_epochs=max_epochs)
    else:  # 'all'
        results = experiment.run_dataset_experiments(max_epochs=max_epochs)
    
    filename = experiment.save_results()
    experiment.print_summary()
    
    return results, filename

def create_comprehensive_report(hyperparameter_results=None, architecture_results=None, dataset_results=None):
    """Create a comprehensive report combining all experiment results"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"comprehensive_experiment_report_{timestamp}.md"
    
    with open(report_filename, 'w') as f:
        f.write("# HGNN Comprehensive Experiment Report\n\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Executive Summary
        f.write("## Executive Summary\n\n")
        
        best_results = []
        if hyperparameter_results:
            best_hp = max(hyperparameter_results, key=lambda x: x['best_accuracy'])
            best_results.append(('Hyperparameter Optimization', best_hp['best_accuracy'], best_hp['experiment_id']))
        
        if architecture_results:
            best_arch = max(architecture_results, key=lambda x: x['best_accuracy'])
            best_results.append(('Architecture Comparison', best_arch['best_accuracy'], best_arch['architecture_name']))
        
        if dataset_results:
            best_dataset = max(dataset_results, key=lambda x: x['best_accuracy'])
            best_results.append(('Dataset Configuration', best_dataset['best_accuracy'], best_dataset['experiment_name']))
        
        if best_results:
            overall_best = max(best_results, key=lambda x: x[1])
            f.write(f"**Overall Best Performance:** {overall_best[1]:.4f} accuracy\n")
            f.write(f"**Best Experiment Type:** {overall_best[0]}\n")
            f.write(f"**Best Configuration:** {overall_best[2]}\n\n")
        
        # Hyperparameter Results
        if hyperparameter_results:
            f.write("## Hyperparameter Optimization Results\n\n")
            f.write(f"Total experiments: {len(hyperparameter_results)}\n\n")
            
            sorted_hp = sorted(hyperparameter_results, key=lambda x: x['best_accuracy'], reverse=True)
            f.write("### Top 5 Hyperparameter Configurations\n\n")
            f.write("| Rank | Accuracy | Learning Rate | Hidden Size | Dropout | Weight Decay |\n")
            f.write("|------|----------|---------------|-------------|---------|--------------|\n")
            
            for i, result in enumerate(sorted_hp[:5]):
                cfg = result['config']
                f.write(f"| {i+1} | {result['best_accuracy']:.4f} | {cfg['lr']:.4f} | "
                       f"{cfg['n_hid']} | {cfg['drop_out']:.1f} | {cfg['weight_decay']:.4f} |\n")
            f.write("\n")
        
        # Architecture Results
        if architecture_results:
            f.write("## Architecture Comparison Results\n\n")
            f.write(f"Total experiments: {len(architecture_results)}\n\n")
            
            sorted_arch = sorted(architecture_results, key=lambda x: x['best_accuracy'], reverse=True)
            f.write("### Architecture Performance Comparison\n\n")
            f.write("| Rank | Architecture | Accuracy | Parameters | Training Time (s) |\n")
            f.write("|------|--------------|----------|------------|-------------------|\n")
            
            for i, result in enumerate(sorted_arch):
                f.write(f"| {i+1} | {result['architecture_name']} | {result['best_accuracy']:.4f} | "
                       f"{result['total_parameters']:,} | {result['training_time']:.1f} |\n")
            f.write("\n")
        
        # Dataset Results
        if dataset_results:
            f.write("## Dataset Configuration Results\n\n")
            f.write(f"Total experiments: {len(dataset_results)}\n\n")
            
            sorted_dataset = sorted(dataset_results, key=lambda x: x['best_accuracy'], reverse=True)
            f.write("### Top 5 Dataset Configurations\n\n")
            f.write("| Rank | Configuration | Accuracy | Features | Graph Config |\n")
            f.write("|------|---------------|----------|----------|-------------|\n")
            
            for i, result in enumerate(sorted_dataset[:5]):
                cfg = result['config']
                features = f"MVCNN:{cfg['use_mvcnn_feature']},GVCNN:{cfg['use_gvcnn_feature']}"
                graph = f"K:{cfg['K_neigs']},m:{cfg['m_prob']}"
                f.write(f"| {i+1} | {result['experiment_name']} | {result['best_accuracy']:.4f} | "
                       f"{features} | {graph} |\n")
            f.write("\n")
        
        # Recommendations
        f.write("## Recommendations\n\n")
        f.write("Based on the experimental results, the following recommendations are made:\n\n")
        
        if hyperparameter_results:
            best_hp = max(hyperparameter_results, key=lambda x: x['best_accuracy'])
            f.write("### Hyperparameter Recommendations\n")
            f.write(f"- **Best Learning Rate:** {best_hp['config']['lr']:.4f}\n")
            f.write(f"- **Best Hidden Size:** {best_hp['config']['n_hid']}\n")
            f.write(f"- **Best Dropout:** {best_hp['config']['drop_out']:.1f}\n")
            f.write(f"- **Best Weight Decay:** {best_hp['config']['weight_decay']:.4f}\n\n")
        
        if architecture_results:
            best_arch = max(architecture_results, key=lambda x: x['best_accuracy'])
            f.write("### Architecture Recommendations\n")
            f.write(f"- **Best Architecture:** {best_arch['architecture_name']}\n")
            f.write(f"- **Parameter Count:** {best_arch['total_parameters']:,}\n")
            f.write(f"- **Training Efficiency:** {best_arch['training_time']:.1f}s\n\n")
        
        if dataset_results:
            best_dataset = max(dataset_results, key=lambda x: x['best_accuracy'])
            f.write("### Dataset Configuration Recommendations\n")
            cfg = best_dataset['config']
            f.write(f"- **Best Feature Combination:** MVCNN:{cfg['use_mvcnn_feature']}, GVCNN:{cfg['use_gvcnn_feature']}\n")
            f.write(f"- **Best Graph Configuration:** K:{cfg['K_neigs']}, m_prob:{cfg['m_prob']}\n\n")
    
    print(f"Comprehensive report saved to {report_filename}")
    return report_filename

def main():
    parser = argparse.ArgumentParser(description='Run comprehensive HGNN experiments')
    parser.add_argument('--experiments', nargs='+', 
                       choices=['hyperparameters', 'architectures', 'datasets', 'all'],
                       default=['all'],
                       help='Which experiments to run')
    parser.add_argument('--max_epochs', type=int, default=50,
                       help='Maximum epochs per experiment')
    parser.add_argument('--n_hp_experiments', type=int, default=20,
                       help='Number of hyperparameter experiments')
    parser.add_argument('--hp_search_type', choices=['grid', 'random', 'bayesian'], 
                       default='random',
                       help='Hyperparameter search type')
    parser.add_argument('--dataset_experiment_type', 
                       choices=['all', 'features', 'hypergraph'],
                       default='all',
                       help='Type of dataset experiments to run')
    
    args = parser.parse_args()
    
    print("Starting Comprehensive HGNN Experiments")
    print("="*80)
    print(f"Experiments to run: {args.experiments}")
    print(f"Max epochs per experiment: {args.max_epochs}")
    print(f"Hyperparameter experiments: {args.n_hp_experiments}")
    print(f"Hyperparameter search type: {args.hp_search_type}")
    print("="*80)
    
    hyperparameter_results = None
    architecture_results = None
    dataset_results = None
    
    start_time = time.time()
    
    # Run experiments based on arguments
    if 'all' in args.experiments or 'hyperparameters' in args.experiments:
        hyperparameter_results, _ = run_hyperparameter_experiments(
            n_experiments=args.n_hp_experiments,
            max_epochs=args.max_epochs,
            search_type=args.hp_search_type
        )
    
    if 'all' in args.experiments or 'architectures' in args.experiments:
        architecture_results, _ = run_architecture_experiments(
            max_epochs=args.max_epochs
        )
    
    if 'all' in args.experiments or 'datasets' in args.experiments:
        dataset_results, _ = run_dataset_experiments(
            max_epochs=args.max_epochs,
            experiment_type=args.dataset_experiment_type
        )
    
    # Create comprehensive report
    report_filename = create_comprehensive_report(
        hyperparameter_results=hyperparameter_results,
        architecture_results=architecture_results,
        dataset_results=dataset_results
    )
    
    total_time = time.time() - start_time
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    print(f"Total experiment time: {total_time/60:.1f} minutes")
    print(f"Comprehensive report: {report_filename}")
    
    if hyperparameter_results:
        best_hp = max(hyperparameter_results, key=lambda x: x['best_accuracy'])
        print(f"Best hyperparameter accuracy: {best_hp['best_accuracy']:.4f}")
    
    if architecture_results:
        best_arch = max(architecture_results, key=lambda x: x['best_accuracy'])
        print(f"Best architecture accuracy: {best_arch['best_accuracy']:.4f}")
    
    if dataset_results:
        best_dataset = max(dataset_results, key=lambda x: x['best_accuracy'])
        print(f"Best dataset configuration accuracy: {best_dataset['best_accuracy']:.4f}")

if __name__ == '__main__':
    main()
