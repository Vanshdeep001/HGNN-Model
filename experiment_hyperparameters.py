import os
import time
import copy
import torch
import torch.optim as optim
import numpy as np
import itertools
import json
import random
from datetime import datetime
import pprint as pp
import utils.hypergraph_utils as hgut
from models import HGNN
from config import get_config
from datasets import load_feature_construct_H

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

class HyperparameterExperiment:
    def __init__(self, base_config_path='config/config.yaml'):
        self.base_cfg = get_config(base_config_path)
        self.results = []
        self.best_result = None
        
    def define_hyperparameter_space(self):
        """Define the hyperparameter search space"""
        return {
            'lr': [0.0001, 0.0005, 0.001, 0.005, 0.01],
            'n_hid': [64, 128, 256, 512],
            'drop_out': [0.3, 0.5, 0.7],
            'weight_decay': [0.0001, 0.0005, 0.001, 0.005],
            'gamma': [0.7, 0.8, 0.9, 0.95],
            'milestones': [[50], [100], [150], [100, 200], [50, 150, 250]],
            'K_neigs': [[5], [10], [15], [20], [10, 15]],
            'm_prob': [0.8, 0.9, 1.0],
            'optimizer': ['adam', 'sgd', 'adamw'],
            'scheduler': ['multistep', 'cosine', 'exponential']
        }
    
    def generate_config_combinations(self, search_type='grid', n_random=50):
        """Generate hyperparameter combinations for experimentation"""
        param_space = self.define_hyperparameter_space()
        
        if search_type == 'grid':
            # Grid search - all combinations (be careful with large spaces)
            keys = list(param_space.keys())
            values = list(param_space.values())
            combinations = list(itertools.product(*values))
            return [dict(zip(keys, combo)) for combo in combinations]
        
        elif search_type == 'random':
            # Random search
            combinations = []
            for _ in range(n_random):
                combo = {}
                for key, values in param_space.items():
                    if key in ['milestones', 'K_neigs']:
                        # Handle list parameters specially since they contain lists
                        combo[key] = random.choice(values)
                    else:
                        combo[key] = random.choice(values)
                combinations.append(combo)
            return combinations
        
        elif search_type == 'bayesian':
            # Simplified Bayesian optimization (random for now)
            return self.generate_config_combinations('random', n_random)
    
    def create_experiment_config(self, params):
        """Create a configuration for a single experiment"""
        cfg = copy.deepcopy(self.base_cfg)
        
        # Update hyperparameters
        cfg['lr'] = params['lr']
        cfg['n_hid'] = params['n_hid']
        cfg['drop_out'] = params['drop_out']
        cfg['weight_decay'] = params['weight_decay']
        cfg['gamma'] = params['gamma']
        cfg['milestones'] = params['milestones']
        cfg['K_neigs'] = params['K_neigs']
        cfg['m_prob'] = params['m_prob']
        
        # Add experiment metadata
        cfg['experiment_id'] = f"exp_{int(time.time())}"
        cfg['experiment_timestamp'] = datetime.now().isoformat()
        
        return cfg
    
    def train_single_experiment(self, cfg, max_epochs=100, print_freq=25):
        """Train a single experiment and return results"""
        print(f"\n{'='*60}")
        print(f"Starting Experiment: {cfg['experiment_id']}")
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
        model = HGNN(in_ch=fts.shape[1],
                    n_class=n_class,
                    n_hid=cfg['n_hid'],
                    dropout=cfg['drop_out'])
        model = model.to(device)
        
        # Create optimizer
        if cfg.get('optimizer', 'adam') == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=cfg['lr'],
                                 weight_decay=cfg['weight_decay'])
        elif cfg.get('optimizer') == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=cfg['lr'],
                                weight_decay=cfg['weight_decay'], momentum=0.9)
        elif cfg.get('optimizer') == 'adamw':
            optimizer = optim.AdamW(model.parameters(), lr=cfg['lr'],
                                  weight_decay=cfg['weight_decay'])
        
        # Create scheduler
        if cfg.get('scheduler', 'multistep') == 'multistep':
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                     milestones=cfg['milestones'],
                                                     gamma=cfg['gamma'])
        elif cfg.get('scheduler') == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        elif cfg.get('scheduler') == 'exponential':
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg['gamma'])
        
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
            'experiment_id': cfg['experiment_id'],
            'config': cfg,
            'best_accuracy': best_acc,
            'final_accuracy': final_acc.item(),
            'training_time': training_time,
            'train_losses': train_losses,
            'val_accuracies': val_accuracies,
            'total_epochs': max_epochs
        }
        
        return result
    
    def run_experiments(self, search_type='random', n_experiments=20, max_epochs=100):
        """Run multiple hyperparameter experiments"""
        print(f"Starting hyperparameter experiments...")
        print(f"Search type: {search_type}")
        print(f"Number of experiments: {n_experiments}")
        print(f"Max epochs per experiment: {max_epochs}")
        
        combinations = self.generate_config_combinations(search_type, n_experiments)
        
        for i, params in enumerate(combinations[:n_experiments]):
            print(f"\nProgress: {i+1}/{n_experiments}")
            
            cfg = self.create_experiment_config(params)
            result = self.train_single_experiment(cfg, max_epochs)
            
            self.results.append(result)
            
            # Update best result
            if self.best_result is None or result['best_accuracy'] > self.best_result['best_accuracy']:
                self.best_result = result
            
            print(f"Experiment completed. Best accuracy: {result['best_accuracy']:.4f}")
        
        return self.results
    
    def save_results(self, filename=None):
        """Save experiment results to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"hyperparameter_results_{timestamp}.json"
        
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
        """Print a summary of all experiments"""
        if not self.results:
            print("No experiments completed yet.")
            return
        
        print(f"\n{'='*80}")
        print("HYPERPARAMETER EXPERIMENT SUMMARY")
        print(f"{'='*80}")
        
        # Sort results by accuracy
        sorted_results = sorted(self.results, key=lambda x: x['best_accuracy'], reverse=True)
        
        print(f"Total experiments: {len(self.results)}")
        print(f"Best accuracy: {self.best_result['best_accuracy']:.4f}")
        print(f"Best experiment ID: {self.best_result['experiment_id']}")
        
        print(f"\nTop 5 configurations:")
        print(f"{'Rank':<4} {'Accuracy':<10} {'LR':<8} {'Hidden':<8} {'Dropout':<8} {'Weight Decay':<12}")
        print("-" * 60)
        
        for i, result in enumerate(sorted_results[:5]):
            cfg = result['config']
            print(f"{i+1:<4} {result['best_accuracy']:<10.4f} "
                  f"{cfg['lr']:<8.4f} {cfg['n_hid']:<8} "
                  f"{cfg['drop_out']:<8.1f} {cfg['weight_decay']:<12.4f}")
        
        print(f"\nBest configuration details:")
        pp.pprint(self.best_result['config'])


def main():
    """Main function to run hyperparameter experiments"""
    experiment = HyperparameterExperiment()
    
    # Run experiments
    results = experiment.run_experiments(
        search_type='random',  # 'grid', 'random', or 'bayesian'
        n_experiments=10,     # Number of experiments to run
        max_epochs=50         # Epochs per experiment (reduced for faster experimentation)
    )
    
    # Save and display results
    experiment.save_results()
    experiment.print_summary()


if __name__ == '__main__':
    main()
