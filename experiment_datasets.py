import os
import time
import copy
import torch
import torch.optim as optim
import numpy as np
import json
from datetime import datetime
import pprint as pp
import utils.hypergraph_utils as hgut
from models import HGNN
from config import get_config
from datasets import load_feature_construct_H

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

class DatasetExperiment:
    def __init__(self, base_config_path='config/config.yaml'):
        self.base_cfg = get_config(base_config_path)
        self.results = []
        self.best_result = None
        
    def define_dataset_configurations(self):
        """Define different dataset and feature configurations to test"""
        return {
            'mvcnn_only': {
                'use_mvcnn_feature': True,
                'use_gvcnn_feature': False,
                'use_mvcnn_feature_for_structure': True,
                'use_gvcnn_feature_for_structure': False,
                'description': 'MVCNN features only'
            },
            'gvcnn_only': {
                'use_mvcnn_feature': False,
                'use_gvcnn_feature': True,
                'use_mvcnn_feature_for_structure': False,
                'use_gvcnn_feature_for_structure': True,
                'description': 'GVCNN features only'
            },
            'mvcnn_gvcnn_combined': {
                'use_mvcnn_feature': True,
                'use_gvcnn_feature': True,
                'use_mvcnn_feature_for_structure': True,
                'use_gvcnn_feature_for_structure': True,
                'description': 'Both MVCNN and GVCNN features'
            },
            'mvcnn_feature_gvcnn_structure': {
                'use_mvcnn_feature': True,
                'use_gvcnn_feature': False,
                'use_mvcnn_feature_for_structure': False,
                'use_gvcnn_feature_for_structure': True,
                'description': 'MVCNN for features, GVCNN for structure'
            },
            'gvcnn_feature_mvcnn_structure': {
                'use_mvcnn_feature': False,
                'use_gvcnn_feature': True,
                'use_mvcnn_feature_for_structure': True,
                'use_gvcnn_feature_for_structure': False,
                'description': 'GVCNN for features, MVCNN for structure'
            }
        }
    
    def define_hypergraph_configurations(self):
        """Define different hypergraph construction parameters"""
        return {
            'sparse_graph': {
                'K_neigs': [5],
                'm_prob': 0.8,
                'description': 'Sparse hypergraph (K=5, m_prob=0.8)'
            },
            'dense_graph': {
                'K_neigs': [20],
                'm_prob': 1.0,
                'description': 'Dense hypergraph (K=20, m_prob=1.0)'
            },
            'multi_scale_graph': {
                'K_neigs': [5, 10, 15],
                'm_prob': 1.0,
                'description': 'Multi-scale hypergraph (K=[5,10,15])'
            },
            'adaptive_graph': {
                'K_neigs': [10],
                'm_prob': 0.9,
                'description': 'Adaptive hypergraph (K=10, m_prob=0.9)'
            },
            'very_sparse_graph': {
                'K_neigs': [3],
                'm_prob': 0.7,
                'description': 'Very sparse hypergraph (K=3, m_prob=0.7)'
            }
        }
    
    def create_experiment_config(self, dataset_config, hypergraph_config, config_name):
        """Create a configuration for a single dataset experiment"""
        cfg = copy.deepcopy(self.base_cfg)
        
        # Update dataset configuration
        cfg.update(dataset_config)
        
        # Update hypergraph configuration
        cfg.update(hypergraph_config)
        
        # Add experiment metadata
        cfg['experiment_name'] = config_name
        cfg['experiment_id'] = f"dataset_{config_name}_{int(time.time())}"
        cfg['experiment_timestamp'] = datetime.now().isoformat()
        
        return cfg
    
    def train_single_dataset_config(self, cfg, max_epochs=100, print_freq=25):
        """Train a single dataset configuration and return results"""
        config_name = cfg['experiment_name']
        
        print(f"\n{'='*60}")
        print(f"Testing Dataset Configuration: {config_name}")
        print(f"{'='*60}")
        
        # Load data
        data_dir = cfg['modelnet40_ft'] if cfg['on_dataset'] == 'ModelNet40' \
            else cfg['ntu2012_ft']
        
        try:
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
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            
            # Transform data to device
            fts = torch.Tensor(fts).to(device)
            lbls = torch.Tensor(lbls).squeeze().long().to(device)
            G = torch.Tensor(G).to(device)
            idx_train = torch.Tensor(idx_train).long().to(device)
            idx_test = torch.Tensor(idx_test).long().to(device)
            
            print(f"Feature shape: {fts.shape}")
            print(f"Graph shape: {G.shape}")
            print(f"Number of classes: {n_class}")
            print(f"Training samples: {len(idx_train)}")
            print(f"Test samples: {len(idx_test)}")
            
        except Exception as e:
            print(f"Error loading data for {config_name}: {e}")
            return None
        
        # Create model
        model = HGNN(in_ch=fts.shape[1],
                    n_class=n_class,
                    n_hid=cfg['n_hid'],
                    dropout=cfg['drop_out'])
        model = model.to(device)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        
        # Create optimizer
        optimizer = optim.Adam(model.parameters(), lr=cfg['lr'],
                             weight_decay=cfg['weight_decay'])
        
        # Create scheduler
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                 milestones=cfg['milestones'],
                                                 gamma=cfg['gamma'])
        
        criterion = torch.nn.CrossEntropyLoss()
        
        # Training loop
        best_acc = 0.0
        best_model_wts = copy.deepcopy(model.state_dict())
        train_losses = []
        val_accuracies = []
        
        start_time = time.time()
        
        for epoch in range(max_epochs):
            # Training phase
            model.train()
            optimizer.zero_grad()
            
            outputs = model(fts, G)
            loss = criterion(outputs[idx_train], lbls[idx_train])
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            train_losses.append(loss.item())
            
            # Validation phase
            if epoch % print_freq == 0 or epoch == max_epochs - 1:
                model.eval()
                with torch.no_grad():
                    outputs = model(fts, G)
                    _, preds = torch.max(outputs, 1)
                    val_acc = torch.sum(preds[idx_test] == lbls.data[idx_test]).double() / len(idx_test)
                    val_accuracies.append(val_acc.item())
                    
                    if val_acc > best_acc:
                        best_acc = val_acc.item()
                        best_model_wts = copy.deepcopy(model.state_dict())
                    
                    print(f'Epoch {epoch:3d}/{max_epochs-1:3d} | '
                          f'Loss: {loss.item():.4f} | '
                          f'Val Acc: {val_acc:.4f} | '
                          f'Best Acc: {best_acc:.4f}')
        
        training_time = time.time() - start_time
        
        # Final evaluation
        model.load_state_dict(best_model_wts)
        model.eval()
        with torch.no_grad():
            outputs = model(fts, G)
            _, preds = torch.max(outputs, 1)
            final_acc = torch.sum(preds[idx_test] == lbls.data[idx_test]).double() / len(idx_test)
        
        result = {
            'experiment_name': config_name,
            'experiment_id': cfg['experiment_id'],
            'config': cfg,
            'best_accuracy': best_acc,
            'final_accuracy': final_acc.item(),
            'training_time': training_time,
            'train_losses': train_losses,
            'val_accuracies': val_accuracies,
            'total_epochs': max_epochs,
            'total_parameters': total_params,
            'feature_shape': fts.shape,
            'graph_shape': G.shape,
            'n_classes': n_class,
            'n_train_samples': len(idx_train),
            'n_test_samples': len(idx_test),
            'success': True
        }
        
        return result
    
    def run_dataset_experiments(self, max_epochs=100, dataset_configs=None, hypergraph_configs=None):
        """Run experiments for different dataset configurations"""
        if dataset_configs is None:
            dataset_configs = self.define_dataset_configurations()
        if hypergraph_configs is None:
            hypergraph_configs = self.define_hypergraph_configurations()
        
        print(f"Starting dataset experiments...")
        print(f"Dataset configurations: {len(dataset_configs)}")
        print(f"Hypergraph configurations: {len(hypergraph_configs)}")
        print(f"Total experiments: {len(dataset_configs) * len(hypergraph_configs)}")
        print(f"Max epochs per experiment: {max_epochs}")
        
        experiment_count = 0
        total_experiments = len(dataset_configs) * len(hypergraph_configs)
        
        for dataset_name, dataset_config in dataset_configs.items():
            for hypergraph_name, hypergraph_config in hypergraph_configs.items():
                experiment_count += 1
                config_name = f"{dataset_name}_{hypergraph_name}"
                
                print(f"\nProgress: {experiment_count}/{total_experiments}")
                
                cfg = self.create_experiment_config(dataset_config, hypergraph_config, config_name)
                result = self.train_single_dataset_config(cfg, max_epochs)
                
                if result is not None:
                    self.results.append(result)
                    
                    # Update best result
                    if self.best_result is None or result['best_accuracy'] > self.best_result['best_accuracy']:
                        self.best_result = result
                    
                    print(f"Configuration {config_name} completed. Best accuracy: {result['best_accuracy']:.4f}")
                else:
                    print(f"Configuration {config_name} failed.")
        
        return self.results
    
    def run_feature_ablation_study(self, max_epochs=100):
        """Run a focused ablation study on feature combinations"""
        # Focus on the most promising configurations
        dataset_configs = {
            'mvcnn_only': self.define_dataset_configurations()['mvcnn_only'],
            'gvcnn_only': self.define_dataset_configurations()['gvcnn_only'],
            'mvcnn_gvcnn_combined': self.define_dataset_configurations()['mvcnn_gvcnn_combined']
        }
        
        # Use standard hypergraph configuration
        hypergraph_configs = {
            'standard': {
                'K_neigs': [10],
                'm_prob': 1.0,
                'description': 'Standard hypergraph'
            }
        }
        
        return self.run_dataset_experiments(max_epochs, dataset_configs, hypergraph_configs)
    
    def run_hypergraph_ablation_study(self, max_epochs=100):
        """Run a focused ablation study on hypergraph construction"""
        # Use standard feature configuration
        dataset_configs = {
            'standard': {
                'use_mvcnn_feature': False,
                'use_gvcnn_feature': True,
                'use_mvcnn_feature_for_structure': True,
                'use_gvcnn_feature_for_structure': True,
                'description': 'Standard features'
            }
        }
        
        hypergraph_configs = self.define_hypergraph_configurations()
        
        return self.run_dataset_experiments(max_epochs, dataset_configs, hypergraph_configs)
    
    def save_results(self, filename=None):
        """Save experiment results to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"dataset_results_{timestamp}.json"
        
        # Convert numpy arrays to lists for JSON serialization
        results_to_save = []
        for result in self.results:
            result_copy = copy.deepcopy(result)
            result_copy['train_losses'] = [float(x) for x in result_copy['train_losses']]
            result_copy['val_accuracies'] = [float(x) for x in result_copy['val_accuracies']]
            results_to_save.append(result_copy)
        
        with open(filename, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        
        print(f"Results saved to {filename}")
        return filename
    
    def print_summary(self):
        """Print a summary of all dataset experiments"""
        if not self.results:
            print("No experiments completed yet.")
            return
        
        print(f"\n{'='*100}")
        print("DATASET EXPERIMENT SUMMARY")
        print(f"{'='*100}")
        
        # Sort results by accuracy
        sorted_results = sorted(self.results, key=lambda x: x['best_accuracy'], reverse=True)
        
        print(f"Total experiments: {len(self.results)}")
        print(f"Best accuracy: {self.best_result['best_accuracy']:.4f}")
        print(f"Best configuration: {self.best_result['experiment_name']}")
        
        print(f"\nConfiguration Comparison:")
        print(f"{'Rank':<4} {'Configuration':<30} {'Accuracy':<10} {'Features':<15} {'Graph':<15}")
        print("-" * 80)
        
        for i, result in enumerate(sorted_results):
            config = result['config']
            features = f"MVCNN:{config['use_mvcnn_feature']},GVCNN:{config['use_gvcnn_feature']}"
            graph = f"K:{config['K_neigs']},m:{config['m_prob']}"
            
            print(f"{i+1:<4} {result['experiment_name']:<30} "
                  f"{result['best_accuracy']:<10.4f} "
                  f"{features:<15} "
                  f"{graph:<15}")
        
        # Feature analysis
        print(f"\nFeature Analysis:")
        feature_results = {}
        for result in self.results:
            config = result['config']
            feature_key = f"MVCNN:{config['use_mvcnn_feature']},GVCNN:{config['use_gvcnn_feature']}"
            if feature_key not in feature_results:
                feature_results[feature_key] = []
            feature_results[feature_key].append(result['best_accuracy'])
        
        print(f"{'Feature Combination':<30} {'Avg Accuracy':<12} {'Max Accuracy':<12} {'Count':<6}")
        print("-" * 65)
        
        for feature_key, accuracies in feature_results.items():
            avg_acc = np.mean(accuracies)
            max_acc = np.max(accuracies)
            count = len(accuracies)
            print(f"{feature_key:<30} {avg_acc:<12.4f} {max_acc:<12.4f} {count:<6}")
        
        # Hypergraph analysis
        print(f"\nHypergraph Analysis:")
        graph_results = {}
        for result in self.results:
            config = result['config']
            graph_key = f"K:{config['K_neigs']},m:{config['m_prob']}"
            if graph_key not in graph_results:
                graph_results[graph_key] = []
            graph_results[graph_key].append(result['best_accuracy'])
        
        print(f"{'Graph Configuration':<25} {'Avg Accuracy':<12} {'Max Accuracy':<12} {'Count':<6}")
        print("-" * 60)
        
        for graph_key, accuracies in graph_results.items():
            avg_acc = np.mean(accuracies)
            max_acc = np.max(accuracies)
            count = len(accuracies)
            print(f"{graph_key:<25} {avg_acc:<12.4f} {max_acc:<12.4f} {count:<6}")


def main():
    """Main function to run dataset experiments"""
    experiment = DatasetExperiment()
    
    # Run different types of experiments
    print("Running feature ablation study...")
    experiment.run_feature_ablation_study(max_epochs=50)
    
    print("\nRunning hypergraph ablation study...")
    experiment.run_hypergraph_ablation_study(max_epochs=50)
    
    # Save and display results
    experiment.save_results()
    experiment.print_summary()


if __name__ == '__main__':
    main()
