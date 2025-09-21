"""
Example usage of the extended HGNN models and experimentation framework.

This script demonstrates how to use the new architectures and run experiments.
"""

import torch
import torch.optim as optim
from models import HGNN, DeepHGNN, ResidualHGNN, AttentionHGNN, WideHGNN, AdaptiveHGNN
from config import get_config
from datasets import load_feature_construct_H
import utils.hypergraph_utils as hgut

def load_sample_data():
    """Load sample data for demonstration"""
    cfg = get_config('config/config.yaml')
    
    # Load data
    data_dir = cfg['modelnet40_ft'] if cfg['on_dataset'] == 'ModelNet40' \
        else cfg['ntu2012_ft']
    
    fts, lbls, idx_train, idx_test, H = \
        load_feature_construct_H(data_dir,
                               m_prob=cfg['m_prob'],
                               K_neigs=cfg['K_neigs'],
                               is_probH=cfg['is_probH'],
                               use_mvcnn_feature=cfg['use_mvcnn_feature'],
                               use_gvcnn_feature=cfg['use_gvcnn_feature'],
                               use_mvcnn_feature_for_structure=cfg['use_mvcnn_feature_for_structure'],
                               use_gvcnn_feature_for_structure=cfg['use_gvcnn_feature_for_structure'])
    
    G = hgut.generate_G_from_H(H)
    n_class = int(lbls.max()) + 1
    
    # Convert to tensors
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    fts = torch.Tensor(fts).to(device)
    lbls = torch.Tensor(lbls).squeeze().long().to(device)
    G = torch.Tensor(G).to(device)
    idx_train = torch.Tensor(idx_train).long().to(device)
    idx_test = torch.Tensor(idx_test).long().to(device)
    
    return fts, lbls, G, idx_train, idx_test, n_class, device

def demonstrate_architectures():
    """Demonstrate different HGNN architectures"""
    print("="*60)
    print("HGNN ARCHITECTURE DEMONSTRATION")
    print("="*60)
    
    # Load sample data
    fts, lbls, G, idx_train, idx_test, n_class, device = load_sample_data()
    
    print(f"Data loaded successfully:")
    print(f"  Feature shape: {fts.shape}")
    print(f"  Graph shape: {G.shape}")
    print(f"  Number of classes: {n_class}")
    print(f"  Device: {device}")
    
    # Define architectures to test
    architectures = {
        'Original HGNN': HGNN(in_ch=fts.shape[1], n_class=n_class, n_hid=128, dropout=0.5),
        'Deep HGNN (3 layers)': DeepHGNN(in_ch=fts.shape[1], n_class=n_class, n_hid=128, dropout=0.5, num_layers=3),
        'Deep HGNN (4 layers)': DeepHGNN(in_ch=fts.shape[1], n_class=n_class, n_hid=128, dropout=0.5, num_layers=4),
        'Residual HGNN (4 layers)': ResidualHGNN(in_ch=fts.shape[1], n_class=n_class, n_hid=128, dropout=0.5, num_layers=4),
        'Attention HGNN (3 layers)': AttentionHGNN(in_ch=fts.shape[1], n_class=n_class, n_hid=128, dropout=0.5, num_layers=3, num_heads=4),
        'Wide HGNN (3 branches)': WideHGNN(in_ch=fts.shape[1], n_class=n_class, n_hid=128, dropout=0.5, num_branches=3),
        'Adaptive HGNN (4 layers)': AdaptiveHGNN(in_ch=fts.shape[1], n_class=n_class, n_hid=128, dropout=0.5, num_layers=4)
    }
    
    print(f"\nArchitecture Comparison:")
    print(f"{'Architecture':<25} {'Parameters':<12} {'Forward Pass':<12}")
    print("-" * 50)
    
    for name, model in architectures.items():
        model = model.to(device)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        
        # Test forward pass
        model.eval()
        with torch.no_grad():
            try:
                start_time = torch.cuda.Event(enable_timing=True)
                end_time = torch.cuda.Event(enable_timing=True)
                
                start_time.record()
                output = model(fts, G)
                end_time.record()
                
                torch.cuda.synchronize()
                forward_time = start_time.elapsed_time(end_time)
                
                print(f"{name:<25} {total_params:<12,} {forward_time:<12.2f}ms")
                
            except Exception as e:
                print(f"{name:<25} {total_params:<12,} {'ERROR':<12}")

def demonstrate_hyperparameter_experiments():
    """Demonstrate hyperparameter experimentation"""
    print("\n" + "="*60)
    print("HYPERPARAMETER EXPERIMENTATION DEMO")
    print("="*60)
    
    from experiment_hyperparameters import HyperparameterExperiment
    
    # Create experiment instance
    experiment = HyperparameterExperiment()
    
    # Define a small hyperparameter space for demo
    demo_params = {
        'lr': [0.001, 0.005],
        'n_hid': [64, 128],
        'drop_out': [0.3, 0.5],
        'weight_decay': [0.0005, 0.001]
    }
    
    print("Demo hyperparameter space:")
    for key, values in demo_params.items():
        print(f"  {key}: {values}")
    
    print(f"\nTotal combinations: {len(demo_params['lr']) * len(demo_params['n_hid']) * len(demo_params['drop_out']) * len(demo_params['weight_decay'])}")

def demonstrate_dataset_experiments():
    """Demonstrate dataset experimentation"""
    print("\n" + "="*60)
    print("DATASET EXPERIMENTATION DEMO")
    print("="*60)
    
    from experiment_datasets import DatasetExperiment
    
    # Create experiment instance
    experiment = DatasetExperiment()
    
    # Show dataset configurations
    dataset_configs = experiment.define_dataset_configurations()
    print("Available dataset configurations:")
    for name, config in dataset_configs.items():
        print(f"  {name}: {config['description']}")
    
    # Show hypergraph configurations
    hypergraph_configs = experiment.define_hypergraph_configurations()
    print(f"\nAvailable hypergraph configurations:")
    for name, config in hypergraph_configs.items():
        print(f"  {name}: {config['description']}")
    
    total_experiments = len(dataset_configs) * len(hypergraph_configs)
    print(f"\nTotal dataset experiments: {total_experiments}")

def demonstrate_architecture_experiments():
    """Demonstrate architecture experimentation"""
    print("\n" + "="*60)
    print("ARCHITECTURE EXPERIMENTATION DEMO")
    print("="*60)
    
    from experiment_architectures import ArchitectureExperiment
    
    # Create experiment instance
    experiment = ArchitectureExperiment()
    
    # Show available architectures
    architectures = experiment.define_architectures()
    print("Available architectures:")
    for name, config in architectures.items():
        print(f"  {name}: {config['model_class'].__name__}")
    
    print(f"\nTotal architecture experiments: {len(architectures)}")

def main():
    """Main demonstration function"""
    print("HGNN Extension Demonstration")
    print("="*60)
    
    try:
        # Demonstrate architectures
        demonstrate_architectures()
        
        # Demonstrate experimentation frameworks
        demonstrate_hyperparameter_experiments()
        demonstrate_dataset_experiments()
        demonstrate_architecture_experiments()
        
        print("\n" + "="*60)
        print("DEMONSTRATION COMPLETE")
        print("="*60)
        print("\nTo run actual experiments, use:")
        print("  python run_all_experiments.py --experiments all")
        print("  python experiment_hyperparameters.py")
        print("  python experiment_architectures.py")
        print("  python experiment_datasets.py")
        
    except Exception as e:
        print(f"Error during demonstration: {e}")
        print("Make sure you have the required data files and dependencies installed.")

if __name__ == '__main__':
    main()
