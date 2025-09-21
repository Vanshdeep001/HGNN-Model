# HGNN Model Extensions

This document describes the comprehensive extensions made to the original HGNN model, including hyperparameter optimization, deeper architectures, dataset experimentation, and advanced model variants.

## Overview

The extensions provide a complete experimentation framework for:
1. **Hyperparameter Optimization** - Systematic search for optimal hyperparameters
2. **Architecture Experiments** - Testing deeper and more sophisticated network architectures
3. **Dataset Experiments** - Exploring different feature combinations and hypergraph constructions
4. **Advanced Architectures** - Residual connections, attention mechanisms, and adaptive layers

## New Files Created

### Core Extensions
- `models/deep_hgnn.py` - Advanced HGNN architectures
- `experiment_hyperparameters.py` - Hyperparameter optimization framework
- `experiment_architectures.py` - Architecture comparison framework
- `experiment_datasets.py` - Dataset and feature experimentation
- `run_all_experiments.py` - Comprehensive experiment runner
- `example_usage.py` - Usage examples and demonstrations

## New Architectures

### 1. DeepHGNN
```python
# Configurable depth HGNN
model = DeepHGNN(in_ch=features.shape[1], n_class=n_classes, n_hid=128, dropout=0.5, num_layers=4)
```
- Supports 3, 4, 5+ layers
- Configurable dropout
- Maintains original HGNN structure but deeper

### 2. ResidualHGNN
```python
# HGNN with residual connections
model = ResidualHGNN(in_ch=features.shape[1], n_class=n_classes, n_hid=128, dropout=0.5, num_layers=4)
```
- Residual connections between layers
- Helps with gradient flow in deeper networks
- Prevents vanishing gradient problems

### 3. AttentionHGNN
```python
# HGNN with multi-head attention
model = AttentionHGNN(in_ch=features.shape[1], n_class=n_classes, n_hid=128, dropout=0.5, num_layers=3, num_heads=4)
```
- Multi-head attention mechanism
- Self-attention for node relationships
- Configurable number of attention heads

### 4. WideHGNN
```python
# HGNN with parallel branches
model = WideHGNN(in_ch=features.shape[1], n_class=n_classes, n_hid=128, dropout=0.5, num_branches=3)
```
- Multiple parallel processing branches
- Feature fusion at the end
- Wider network architecture

### 5. AdaptiveHGNN
```python
# HGNN with adaptive connections
model = AdaptiveHGNN(in_ch=features.shape[1], n_class=n_classes, n_hid=128, dropout=0.5, num_layers=4)
```
- Adaptive gating mechanism
- Learns to skip or use connections
- Dynamic architecture based on input

## Hyperparameter Optimization

### Search Strategies
- **Grid Search** - Exhaustive search over parameter space
- **Random Search** - Random sampling of parameter combinations
- **Bayesian Optimization** - Intelligent search (simplified implementation)

### Parameter Space
```python
hyperparameter_space = {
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
```

### Usage
```python
from experiment_hyperparameters import HyperparameterExperiment

experiment = HyperparameterExperiment()
results = experiment.run_experiments(
    search_type='random',
    n_experiments=20,
    max_epochs=100
)
experiment.save_results()
experiment.print_summary()
```

## Dataset Experiments

### Feature Combinations
- **MVCNN Only** - Multi-view CNN features only
- **GVCNN Only** - Global view CNN features only
- **Combined Features** - Both MVCNN and GVCNN
- **Cross Features** - MVCNN for features, GVCNN for structure (and vice versa)

### Hypergraph Configurations
- **Sparse Graph** - K=5, m_prob=0.8
- **Dense Graph** - K=20, m_prob=1.0
- **Multi-scale Graph** - K=[5,10,15]
- **Adaptive Graph** - K=10, m_prob=0.9
- **Very Sparse Graph** - K=3, m_prob=0.7

### Usage
```python
from experiment_datasets import DatasetExperiment

experiment = DatasetExperiment()
results = experiment.run_feature_ablation_study(max_epochs=100)
experiment.save_results()
experiment.print_summary()
```

## Architecture Experiments

### Available Architectures
1. Original HGNN (baseline)
2. Deep HGNN (3, 4, 5 layers)
3. Residual HGNN (4, 6 layers)
4. Attention HGNN (3, 4 layers)
5. Wide HGNN (3, 4 branches)
6. Adaptive HGNN (4, 5 layers)

### Usage
```python
from experiment_architectures import ArchitectureExperiment

experiment = ArchitectureExperiment()
results = experiment.run_architecture_experiments(max_epochs=100)
experiment.save_results()
experiment.print_summary()
```

## Comprehensive Experiment Runner

### Run All Experiments
```bash
python run_all_experiments.py --experiments all --max_epochs 100
```

### Run Specific Experiments
```bash
# Hyperparameter optimization only
python run_all_experiments.py --experiments hyperparameters --n_hp_experiments 50

# Architecture comparison only
python run_all_experiments.py --experiments architectures --max_epochs 50

# Dataset experiments only
python run_all_experiments.py --experiments datasets --dataset_experiment_type features
```

### Command Line Options
- `--experiments`: Choose which experiments to run (hyperparameters, architectures, datasets, all)
- `--max_epochs`: Maximum epochs per experiment
- `--n_hp_experiments`: Number of hyperparameter experiments
- `--hp_search_type`: Hyperparameter search type (grid, random, bayesian)
- `--dataset_experiment_type`: Dataset experiment type (all, features, hypergraph)

## Results and Reporting

### Automatic Result Saving
- All experiments automatically save results to JSON files
- Timestamps included in filenames
- Comprehensive experiment metadata preserved

### Comprehensive Report Generation
- Markdown report combining all experiment results
- Performance comparisons across different approaches
- Recommendations based on results
- Executive summary with best configurations

### Example Output Files
- `hyperparameter_results_YYYYMMDD_HHMMSS.json`
- `architecture_results_YYYYMMDD_HHMMSS.json`
- `dataset_results_YYYYMMDD_HHMMSS.json`
- `comprehensive_experiment_report_YYYYMMDD_HHMMSS.md`

## Usage Examples

### Quick Start
```python
# Test new architectures
python example_usage.py

# Run comprehensive experiments
python run_all_experiments.py --experiments all --max_epochs 50

# Run specific experiment type
python experiment_hyperparameters.py
```

### Custom Experiments
```python
from models.deep_hgnn import ResidualHGNN
from experiment_hyperparameters import HyperparameterExperiment

# Create custom model
model = ResidualHGNN(in_ch=2048, n_class=40, n_hid=256, dropout=0.3, num_layers=5)

# Run custom hyperparameter search
experiment = HyperparameterExperiment()
# Modify experiment.define_hyperparameter_space() for custom parameters
results = experiment.run_experiments(search_type='random', n_experiments=30)
```

## Performance Considerations

### Memory Usage
- Deeper architectures require more GPU memory
- Attention mechanisms increase memory usage significantly
- Wide architectures with multiple branches use more memory

### Training Time
- Deeper networks take longer to train
- Attention mechanisms add computational overhead
- Hyperparameter search multiplies training time

### Recommendations
- Start with smaller experiments (fewer epochs) for initial exploration
- Use GPU acceleration for all experiments
- Monitor memory usage with deeper architectures
- Consider using mixed precision training for large models

## Dependencies

### Required Packages
- torch >= 1.8.0
- numpy
- scipy
- pyyaml
- matplotlib (for visualization)

### Optional Packages
- tensorboard (for advanced logging)
- wandb (for experiment tracking)
- optuna (for advanced hyperparameter optimization)

## Future Extensions

### Potential Improvements
1. **Advanced Optimizers** - AdamW, RAdam, Lookahead
2. **Regularization Techniques** - DropConnect, Spectral Normalization
3. **Data Augmentation** - Feature augmentation, graph augmentation
4. **Ensemble Methods** - Model averaging, stacking
5. **Transfer Learning** - Pre-trained feature extractors
6. **Multi-task Learning** - Joint classification and reconstruction

### Integration Opportunities
1. **AutoML Integration** - Integration with AutoML frameworks
2. **Distributed Training** - Multi-GPU training support
3. **Model Compression** - Pruning, quantization, distillation
4. **Real-time Inference** - Optimization for deployment

## Troubleshooting

### Common Issues
1. **CUDA Out of Memory** - Reduce batch size or model size
2. **Import Errors** - Ensure all dependencies are installed
3. **Data Loading Issues** - Check data paths in config files
4. **Training Instability** - Reduce learning rate or add gradient clipping

### Performance Tips
1. Use appropriate batch sizes for your GPU memory
2. Monitor training curves for overfitting
3. Use early stopping for hyperparameter experiments
4. Save model checkpoints regularly
5. Use mixed precision training for large models

## Contributing

To extend the framework further:
1. Add new architectures in `models/deep_hgnn.py`
2. Extend hyperparameter spaces in experiment files
3. Add new dataset configurations
4. Implement additional optimization strategies
5. Add visualization utilities for results

## License

This extension maintains the same license as the original HGNN implementation.
