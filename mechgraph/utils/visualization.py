"""
Visualization utilities for MechGraph training.
"""

import re
from typing import Tuple, List, Dict


def parse_training_log(log_file: str = "training.log") -> Tuple[List[int], List[int], List[float]]:
    """
    Parse the training log and extract loss values.
    
    Args:
        log_file: Path to the training log file
        
    Returns:
        Tuple of (epochs, steps, losses)
    """
    epochs = []
    steps = []
    losses = []
    
    with open(log_file, 'r') as f:
        for line in f:
            match = re.search(r'Epoch (\d+), Step (\d+), Loss: ([\d.]+)', line)
            if match:
                epoch = int(match.group(1))
                step = int(match.group(2))
                loss = float(match.group(3))
                epochs.append(epoch)
                steps.append(step)
                losses.append(loss)
    
    return epochs, steps, losses


def plot_training_progress(
    log_file: str = "training.log", 
    output_file: str = "training_progress.png"
) -> Dict[str, float]:
    """
    Create a plot of training loss over time.
    
    Args:
        log_file: Path to the training log file
        output_file: Path to save the output plot
        
    Returns:
        Dictionary with training statistics
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("ERROR: matplotlib not installed. Install with: pip install matplotlib")
        return {}
    
    epochs, steps, losses = parse_training_log(log_file)
    
    if not losses:
        print("No training data found in log file!")
        return {}
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Loss over steps
    ax1.plot(range(len(losses)), losses, marker='o', markersize=3, linewidth=1)
    ax1.set_xlabel('Training Step')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Over Steps')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Loss by epoch
    epoch_losses: Dict[int, List[float]] = {}
    for epoch, loss in zip(epochs, losses):
        if epoch not in epoch_losses:
            epoch_losses[epoch] = []
        epoch_losses[epoch].append(loss)
    
    avg_epoch_losses = [
        sum(epoch_losses[e]) / len(epoch_losses[e]) 
        for e in sorted(epoch_losses.keys())
    ]
    ax2.bar(sorted(epoch_losses.keys()), avg_epoch_losses, alpha=0.7, color='steelblue')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Average Loss')
    ax2.set_title('Average Loss Per Epoch')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Training progress plot saved to {output_file}")
    
    # Calculate and return statistics
    stats = {
        'total_steps': len(losses),
        'epochs_completed': max(epochs) + 1,
        'initial_loss': losses[0],
        'final_loss': losses[-1],
        'loss_reduction': losses[0] - losses[-1],
        'loss_reduction_pct': (1 - losses[-1] / losses[0]) * 100,
        'average_loss': sum(losses) / len(losses)
    }
    
    print(f"\n📊 Training Summary:")
    print(f"   Total steps: {stats['total_steps']}")
    print(f"   Epochs completed: {stats['epochs_completed']}")
    print(f"   Initial loss: {stats['initial_loss']:.4f}")
    print(f"   Final loss: {stats['final_loss']:.4f}")
    print(f"   Loss reduction: {stats['loss_reduction']:.4f} ({stats['loss_reduction_pct']:.2f}%)")
    print(f"   Average loss: {stats['average_loss']:.4f}")
    
    return stats


if __name__ == "__main__":
    try:
        plot_training_progress()
    except FileNotFoundError:
        print("ERROR: training.log not found. Make sure you've run training first.")
