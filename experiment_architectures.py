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
from models.deep_hgnn import DeepHGNN, ResidualHGNN, AttentionHGNN, WideHGNN, AdaptiveHGNN
from config import get_config
from datasets import load_feature_construct_H

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

class ArchitectureExperiment:
    def __init__(self, base_config_path='config/config.yaml'):
        self.base_cfg = get_config(base_config_path)
        self.results = []
        self.best_result = None
        
    def define_architectures(self):
        """Define different architecture configurations to test"""
        return {
            'original_hgnn': {
                'model_class': HGNN,
                'params': {'dropout': 0.5}
            },
            'deep_hgnn_3': {
                'model_class': DeepHGNN,
                'params': {'dropout': 0.5, 'num_layers': 3}
            },
            'deep_hgnn_4': {
                'model_class': DeepHGNN,
                'params': {'dropout': 0.5, 'num_layers': 4}
            },
            'deep_hgnn_5': {
                'model_class': DeepHGNN,
                'params': {'dropout': 0.5, 'num_layers': 5}
            },
            'residual_hgnn_4': {
                'model_class': ResidualHGNN,
                'params': {'dropout': 0.5, 'num_layers': 4}
            },
            'residual_hgnn_6': {
                'model_class': ResidualHGNN,
                'params': {'dropout': 0.5, 'num_layers': 6}
            },
            'attention_hgnn_3': {
                'model_class': AttentionHGNN,
                'params': {'dropout': 0.5, 'num_layers': 3, 'num_heads': 4}
            },
            'attention_hgnn_4': {
                'model_class': AttentionHGNN,
                'params': {'dropout': 0.5, 'num_layers': 4, 'num_heads': 8}
            },
            'wide_hgnn_3': {
                'model_class': WideHGNN,
                'params': {'dropout': 0.5, 'num_branches': 3}
            },
            'wide_hgnn_4': {
                'model_class': WideHGNN,
                'params': {'dropout': 0.5, 'num_branches': 4}
            },
            'adaptive_hgnn_4': {
                'model_class': AdaptiveHGNN,
                'params': {'dropout': 0.5, 'num_layers': 4}
            },
            'adaptive_hgnn_5': {
                'model_class': AdaptiveHGNN,
                'params': {'dropout': 0.5, 'num_layers': 5}
            }
        }
    
    def create_experiment_config(self, arch_name, arch_config):
        """Create a configuration for a single architecture experiment"""
        cfg = copy.deepcopy(self.base_cfg)
        
        # Add architecture metadata
        cfg['architecture_name'] = arch_name
        cfg['architecture_config'] = arch_config
        cfg['experiment_id'] = f"arch_{arch_name}_{int(time.time())}"
        cfg['experiment_timestamp'] = datetime.now().isoformat()
        
        return cfg
    
    def train_single_architecture(self, cfg, max_epochs=100, print_freq=25):
        """Train a single architecture and return results"""
        arch_name = cfg['architecture_name']
        arch_config = cfg['architecture_config']
        
        print(f"\n{'='*60}")
        print(f"Testing Architecture: {arch_name}")
        print(f"{'='*60}")
        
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
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # Transform data to device
        fts = torch.Tensor(fts).to(device)
        lbls = torch.Tensor(lbls).squeeze().long().to(device)
        G = torch.Tensor(G).to(device)
        idx_train = torch.Tensor(idx_train).long().to(device)
        idx_test = torch.Tensor(idx_test).long().to(device)
        
        # Create model
        model_class = arch_config['model_class']
        model_params = arch_config['params'].copy()
        model_params.update({
            'in_ch': fts.shape[1],
            'n_class': n_class,
            'n_hid': cfg['n_hid']
        })
        
        try:
            model = model_class(**model_params)
            model = model.to(device)
            
            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
        except Exception as e:
            print(f"Error creating model {arch_name}: {e}")
            return None
        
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
            
            try:
                outputs = model(fts, G)
                loss = criterion(outputs[idx_train], lbls[idx_train])
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                train_losses.append(loss.item())
                
            except Exception as e:
                print(f"Error during training epoch {epoch}: {e}")
                break
            
            # Validation phase
            if epoch % print_freq == 0 or epoch == max_epochs - 1:
                model.eval()
                with torch.no_grad():
                    try:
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
                        
                    except Exception as e:
                        print(f"Error during validation epoch {epoch}: {e}")
                        break
        
        training_time = time.time() - start_time
        
        # Final evaluation
        model.load_state_dict(best_model_wts)
        model.eval()
        with torch.no_grad():
            try:
                outputs = model(fts, G)
                _, preds = torch.max(outputs, 1)
                final_acc = torch.sum(preds[idx_test] == lbls.data[idx_test]).double() / len(idx_test)
            except Exception as e:
                print(f"Error during final evaluation: {e}")
                final_acc = 0.0
        
        result = {
            'architecture_name': arch_name,
            'architecture_config': arch_config,
            'experiment_id': cfg['experiment_id'],
            'config': cfg,
            'best_accuracy': best_acc,
            'final_accuracy': final_acc.item(),
            'training_time': training_time,
            'train_losses': train_losses,
            'val_accuracies': val_accuracies,
            'total_epochs': max_epochs,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'success': True
        }
        
        return result
    
    def run_architecture_experiments(self, max_epochs=100, architectures=None):
        """Run experiments for different architectures"""
        if architectures is None:
            architectures = self.define_architectures()
        
        print(f"Starting architecture experiments...")
        print(f"Number of architectures: {len(architectures)}")
        print(f"Max epochs per experiment: {max_epochs}")
        
        for i, (arch_name, arch_config) in enumerate(architectures.items()):
            print(f"\nProgress: {i+1}/{len(architectures)}")
            
            cfg = self.create_experiment_config(arch_name, arch_config)
            result = self.train_single_architecture(cfg, max_epochs)
            
            if result is not None:
                self.results.append(result)
                
                # Update best result
                if self.best_result is None or result['best_accuracy'] > self.best_result['best_accuracy']:
                    self.best_result = result
                
                print(f"Architecture {arch_name} completed. Best accuracy: {result['best_accuracy']:.4f}")
                print(f"Parameters: {result['total_parameters']:,}")
            else:
                print(f"Architecture {arch_name} failed.")
        
        return self.results
    
    def save_results(self, filename=None):
        """Save experiment results to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"architecture_results_{timestamp}.json"
        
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
        """Print a summary of all architecture experiments"""
        if not self.results:
            print("No experiments completed yet.")
            return
        
        print(f"\n{'='*100}")
        print("ARCHITECTURE EXPERIMENT SUMMARY")
        print(f"{'='*100}")
        
        # Sort results by accuracy
        sorted_results = sorted(self.results, key=lambda x: x['best_accuracy'], reverse=True)
        
        print(f"Total experiments: {len(self.results)}")
        print(f"Best accuracy: {self.best_result['best_accuracy']:.4f}")
        print(f"Best architecture: {self.best_result['architecture_name']}")
        
        print(f"\nArchitecture Comparison:")
        print(f"{'Rank':<4} {'Architecture':<20} {'Accuracy':<10} {'Parameters':<12} {'Time (s)':<10}")
        print("-" * 70)
        
        for i, result in enumerate(sorted_results):
            print(f"{i+1:<4} {result['architecture_name']:<20} "
                  f"{result['best_accuracy']:<10.4f} "
                  f"{result['total_parameters']:<12,} "
                  f"{result['training_time']:<10.1f}")
        
        print(f"\nBest architecture details:")
        print(f"Architecture: {self.best_result['architecture_name']}")
        print(f"Configuration: {self.best_result['architecture_config']}")
        print(f"Parameters: {self.best_result['total_parameters']:,}")
        print(f"Training time: {self.best_result['training_time']:.1f}s")
        
        # Parameter efficiency analysis
        print(f"\nParameter Efficiency Analysis:")
        print(f"{'Architecture':<20} {'Accuracy':<10} {'Params':<12} {'Efficiency':<12}")
        print("-" * 60)
        
        for result in sorted_results:
            efficiency = result['best_accuracy'] / (result['total_parameters'] / 1000)  # accuracy per 1K params
            print(f"{result['architecture_name']:<20} "
                  f"{result['best_accuracy']:<10.4f} "
                  f"{result['total_parameters']:<12,} "
                  f"{efficiency:<12.6f}")


def main():
    """Main function to run architecture experiments"""
    experiment = ArchitectureExperiment()
    
    # Run experiments
    results = experiment.run_architecture_experiments(
        max_epochs=50,  # Reduced for faster experimentation
        architectures=None  # Test all architectures
    )
    
    # Save and display results
    experiment.save_results()
    experiment.print_summary()


if __name__ == '__main__':
    main()
