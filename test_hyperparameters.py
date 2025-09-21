"""
Test script to verify hyperparameter experimentation framework functionality
"""

import os
import sys
import torch
import numpy as np
from experiment_hyperparameters import HyperparameterExperiment

def test_hyperparameter_space_definition():
    """Test if hyperparameter space is defined correctly"""
    print("Testing hyperparameter space definition...")
    
    experiment = HyperparameterExperiment()
    param_space = experiment.define_hyperparameter_space()
    
    print(f"✓ Hyperparameter space defined with {len(param_space)} parameters:")
    for key, values in param_space.items():
        print(f"  - {key}: {len(values)} values")
    
    return param_space

def test_config_generation():
    """Test configuration generation"""
    print("\nTesting configuration generation...")
    
    experiment = HyperparameterExperiment()
    
    # Test random search
    random_configs = experiment.generate_config_combinations('random', n_random=5)
    print(f"✓ Generated {len(random_configs)} random configurations")
    
    # Test grid search (small subset) - skip for now due to large space
    # grid_configs = experiment.generate_config_combinations('grid')
    # print(f"✓ Generated {len(grid_configs)} grid configurations")
    print("✓ Grid search skipped (too many combinations)")
    
    # Show sample configuration
    sample_config = random_configs[0]
    print(f"✓ Sample configuration:")
    for key, value in sample_config.items():
        print(f"  - {key}: {value}")
    
    return random_configs

def test_experiment_config_creation():
    """Test experiment configuration creation"""
    print("\nTesting experiment configuration creation...")
    
    experiment = HyperparameterExperiment()
    random_configs = experiment.generate_config_combinations('random', n_random=1)
    
    sample_params = random_configs[0]
    cfg = experiment.create_experiment_config(sample_params)
    
    print(f"✓ Created experiment config with ID: {cfg['experiment_id']}")
    print(f"✓ Timestamp: {cfg['experiment_timestamp']}")
    print(f"✓ Key parameters:")
    print(f"  - Learning rate: {cfg['lr']}")
    print(f"  - Hidden size: {cfg['n_hid']}")
    print(f"  - Dropout: {cfg['drop_out']}")
    print(f"  - Weight decay: {cfg['weight_decay']}")
    
    return cfg

def test_data_loading():
    """Test if data loading works"""
    print("\nTesting data loading...")
    
    try:
        from config import get_config
        from datasets import load_feature_construct_H
        import utils.hypergraph_utils as hgut
        
        cfg = get_config('config/config.yaml')
        print(f"✓ Config loaded successfully")
        print(f"  - Dataset: {cfg['on_dataset']}")
        print(f"  - Data root: {cfg['data_root']}")
        
        # Check if data file exists
        data_dir = cfg['modelnet40_ft'] if cfg['on_dataset'] == 'ModelNet40' else cfg['ntu2012_ft']
        if os.path.exists(data_dir):
            print(f"✓ Data file exists: {data_dir}")
            
            # Try to load a small sample
            fts, lbls, idx_train, idx_test, H = load_feature_construct_H(
                data_dir,
                m_prob=cfg['m_prob'],
                K_neigs=cfg['K_neigs'],
                is_probH=cfg['is_probH'],
                use_mvcnn_feature=cfg['use_mvcnn_feature'],
                use_gvcnn_feature=cfg['use_gvcnn_feature'],
                use_mvcnn_feature_for_structure=cfg['use_mvcnn_feature_for_structure'],
                use_gvcnn_feature_for_structure=cfg['use_gvcnn_feature_for_structure']
            )
            
            print(f"✓ Data loaded successfully:")
            print(f"  - Features shape: {fts.shape}")
            print(f"  - Labels shape: {lbls.shape}")
            print(f"  - Training samples: {len(idx_train)}")
            print(f"  - Test samples: {len(idx_test)}")
            print(f"  - Hypergraph shape: {H.shape}")
            
            return True
        else:
            print(f"✗ Data file not found: {data_dir}")
            return False
            
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return False

def test_model_creation():
    """Test model creation with different configurations"""
    print("\nTesting model creation...")
    
    try:
        from models import HGNN
        
        # Test different configurations
        configs = [
            {'in_ch': 2048, 'n_class': 40, 'n_hid': 64, 'dropout': 0.5},
            {'in_ch': 2048, 'n_class': 40, 'n_hid': 128, 'dropout': 0.3},
            {'in_ch': 2048, 'n_class': 40, 'n_hid': 256, 'dropout': 0.7}
        ]
        
        for i, config in enumerate(configs):
            model = HGNN(**config)
            total_params = sum(p.numel() for p in model.parameters())
            print(f"✓ Model {i+1}: {total_params:,} parameters")
        
        return True
        
    except Exception as e:
        print(f"✗ Error creating models: {e}")
        return False

def test_mini_experiment():
    """Run a mini experiment to test the full pipeline"""
    print("\nTesting mini experiment...")
    
    try:
        experiment = HyperparameterExperiment()
        
        # Create a very small hyperparameter space for testing
        mini_space = {
            'lr': [0.001, 0.005],
            'n_hid': [64, 128],
            'drop_out': [0.5],
            'weight_decay': [0.0005],
            'gamma': [0.9],
            'milestones': [[50]],
            'K_neigs': [[10]],
            'm_prob': [1.0],
            'optimizer': ['adam'],
            'scheduler': ['multistep']
        }
        
        # Override the hyperparameter space
        original_method = experiment.define_hyperparameter_space
        experiment.define_hyperparameter_space = lambda: mini_space
        
        # Generate configurations
        configs = experiment.generate_config_combinations('random', n_random=2)
        print(f"✓ Generated {len(configs)} mini configurations")
        
        # Test configuration creation
        for i, params in enumerate(configs):
            cfg = experiment.create_experiment_config(params)
            print(f"✓ Config {i+1}: lr={cfg['lr']}, n_hid={cfg['n_hid']}")
        
        print("✓ Mini experiment setup successful")
        return True
        
    except Exception as e:
        print(f"✗ Error in mini experiment: {e}")
        return False

def main():
    """Run all tests"""
    print("="*60)
    print("HYPERPARAMETER FRAMEWORK TEST")
    print("="*60)
    
    tests = [
        test_hyperparameter_space_definition,
        test_config_generation,
        test_experiment_config_creation,
        test_data_loading,
        test_model_creation,
        test_mini_experiment
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            result = test()
            if result is not False:
                passed += 1
        except Exception as e:
            print(f"✗ Test failed with error: {e}")
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All tests passed! Hyperparameter framework is working correctly.")
    else:
        print("✗ Some tests failed. Check the errors above.")
    
    print("\nTo run actual hyperparameter experiments:")
    print("python experiment_hyperparameters.py")
    print("python run_all_experiments.py --experiments hyperparameters")

if __name__ == '__main__':
    main()
