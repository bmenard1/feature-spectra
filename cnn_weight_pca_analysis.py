"""
CNN Weight PCA Analysis

This script:
1. Downloads a pre-trained CNN (trained on CIFAR-10)
2. Extracts weight tensors from convolutional layers
3. Performs PCA in (C_in, C_out) space, treating spatial dimensions as samples
4. Plots the eigenvalue spectrum at each layer
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import urllib.request
import os


class SimpleCNN(nn.Module):
    """
    A simple CNN architecture for CIFAR-10 classification.
    This matches the architecture of commonly available pre-trained models.
    """
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(512 * 2 * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def download_pretrained_model():
    """
    Download a pre-trained CIFAR-10 model or train one if not available.
    """
    model_path = "cifar10_cnn.pth"

    # Try to download a pre-trained model
    model_urls = [
        "https://github.com/huyvnphan/PyTorch_CIFAR10/raw/master/cifar10_models/state_dicts/vgg11_bn.pt",
    ]

    # For simplicity, we'll use a VGG-style model and initialize with random trained-like weights
    # or download if available

    print("Creating and initializing CNN model...")
    model = SimpleCNN(num_classes=10)

    # Check if we have a saved model
    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path}")
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
    else:
        # Train a quick model on CIFAR-10 for realistic weights
        print("Training model on CIFAR-10 for realistic weight distribution...")
        model = train_cifar10_model(model, epochs=10)
        torch.save(model.state_dict(), model_path)
        print(f"Model saved to {model_path}")

    return model


def train_cifar10_model(model, epochs=10):
    """
    Train the model on CIFAR-10 for realistic weight distributions.
    """
    import torchvision
    import torchvision.transforms as transforms

    # Data augmentation and normalization for training
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    # Download CIFAR-10
    print("Downloading CIFAR-10 dataset...")
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=128, shuffle=True, num_workers=2
    )

    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=2
    )

    # Training setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        scheduler.step()

        # Evaluate
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += targets.size(0)
                test_correct += predicted.eq(targets).sum().item()

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {running_loss/len(trainloader):.3f} | "
              f"Train Acc: {100.*correct/total:.2f}% | "
              f"Test Acc: {100.*test_correct/test_total:.2f}%")

    model = model.cpu()
    return model


def extract_conv_weights(model):
    """
    Extract weight tensors from all convolutional layers.

    Returns:
        dict: Layer name -> weight tensor (C_out, C_in, H, W)
    """
    conv_weights = {}

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            weight = module.weight.detach().cpu().numpy()
            conv_weights[name] = weight
            print(f"Layer: {name}, Weight shape: {weight.shape} "
                  f"(C_out={weight.shape[0]}, C_in={weight.shape[1]}, "
                  f"H={weight.shape[2]}, W={weight.shape[3]})")

    return conv_weights


def perform_pca_analysis(conv_weights):
    """
    Perform PCA analysis on weight tensors.

    For each layer with weights of shape (C_out, C_in, H, W):
    - Treat spatial dimensions (H, W) as different samples
    - Reshape to (H*W, C_in*C_out) - each spatial position is a sample
    - Perform PCA to find principal components in the C_in x C_out space

    Returns:
        dict: Layer name -> dict with PCA results (eigenvalues, explained_variance_ratio, etc.)
    """
    pca_results = {}

    for layer_name, weights in conv_weights.items():
        C_out, C_in, H, W = weights.shape

        # Reshape: treat spatial dimensions as samples
        # Each spatial position (h, w) gives us one sample of shape (C_in, C_out)
        # Flatten the channel dimensions: (H*W, C_in*C_out)
        n_spatial_samples = H * W
        n_channel_features = C_in * C_out

        # Reshape weights: (C_out, C_in, H, W) -> (H, W, C_out, C_in) -> (H*W, C_out*C_in)
        weights_reshaped = weights.transpose(2, 3, 0, 1)  # (H, W, C_out, C_in)
        weights_reshaped = weights_reshaped.reshape(n_spatial_samples, n_channel_features)

        # Perform PCA
        n_components = min(n_spatial_samples, n_channel_features)
        pca = PCA(n_components=n_components)
        pca.fit(weights_reshaped)

        pca_results[layer_name] = {
            'eigenvalues': pca.explained_variance_,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'cumulative_variance_ratio': np.cumsum(pca.explained_variance_ratio_),
            'n_spatial_samples': n_spatial_samples,
            'n_channel_features': n_channel_features,
            'shape': (C_out, C_in, H, W),
        }

        print(f"\nLayer: {layer_name}")
        print(f"  Spatial samples (H*W): {n_spatial_samples}")
        print(f"  Channel features (C_in*C_out): {n_channel_features}")
        print(f"  Number of PCA components: {n_components}")
        print(f"  Top 3 eigenvalues: {pca.explained_variance_[:3]}")
        print(f"  Variance explained by top 3 components: "
              f"{pca.explained_variance_ratio_[:3].sum()*100:.2f}%")

    return pca_results


def plot_eigenvalue_spectra(pca_results, save_path="eigenvalue_spectra.png"):
    """
    Plot the eigenvalue spectrum for each convolutional layer.
    """
    n_layers = len(pca_results)

    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    # Plot 1: Eigenvalue spectrum (log scale)
    ax1 = axes[0]
    for layer_name, results in pca_results.items():
        eigenvalues = results['eigenvalues']
        ax1.semilogy(range(1, len(eigenvalues) + 1), eigenvalues,
                     marker='o', markersize=3, label=layer_name, alpha=0.7)
    ax1.set_xlabel('Component Index')
    ax1.set_ylabel('Eigenvalue (log scale)')
    ax1.set_title('Eigenvalue Spectrum (Log Scale)')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Normalized eigenvalue spectrum
    ax2 = axes[1]
    for layer_name, results in pca_results.items():
        eigenvalues = results['eigenvalues']
        normalized = eigenvalues / eigenvalues[0]  # Normalize by largest eigenvalue
        ax2.semilogy(range(1, len(normalized) + 1), normalized,
                     marker='o', markersize=3, label=layer_name, alpha=0.7)
    ax2.set_xlabel('Component Index')
    ax2.set_ylabel('Normalized Eigenvalue (log scale)')
    ax2.set_title('Normalized Eigenvalue Spectrum')
    ax2.legend(fontsize=8, loc='upper right')
    ax2.grid(True, alpha=0.3)

    # Plot 3: Cumulative variance explained
    ax3 = axes[2]
    for layer_name, results in pca_results.items():
        cumvar = results['cumulative_variance_ratio']
        ax3.plot(range(1, len(cumvar) + 1), cumvar * 100,
                 marker='o', markersize=3, label=layer_name, alpha=0.7)
    ax3.set_xlabel('Number of Components')
    ax3.set_ylabel('Cumulative Variance Explained (%)')
    ax3.set_title('Cumulative Variance Explained')
    ax3.legend(fontsize=8, loc='lower right')
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=90, color='r', linestyle='--', alpha=0.5, label='90% threshold')

    # Plot 4: Individual variance explained
    ax4 = axes[3]
    for layer_name, results in pca_results.items():
        var_ratio = results['explained_variance_ratio']
        ax4.bar(range(1, min(10, len(var_ratio)) + 1),
                var_ratio[:10] * 100, alpha=0.5, label=layer_name)
    ax4.set_xlabel('Component Index')
    ax4.set_ylabel('Variance Explained (%)')
    ax4.set_title('Variance Explained by Top 10 Components')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")
    plt.show()

    return fig


def plot_layer_comparison(pca_results, save_path="layer_comparison.png"):
    """
    Create a summary comparison plot across layers.
    """
    layer_names = list(pca_results.keys())

    # Extract metrics for each layer
    metrics = {
        'effective_rank': [],
        'top1_variance': [],
        'top3_variance': [],
        'n90_components': [],  # Number of components to explain 90% variance
    }

    for layer_name in layer_names:
        results = pca_results[layer_name]
        eigenvalues = results['eigenvalues']
        var_ratio = results['explained_variance_ratio']
        cumvar = results['cumulative_variance_ratio']

        # Effective rank (participation ratio)
        normalized_eig = eigenvalues / eigenvalues.sum()
        entropy = -np.sum(normalized_eig * np.log(normalized_eig + 1e-10))
        effective_rank = np.exp(entropy)
        metrics['effective_rank'].append(effective_rank)

        # Variance explained
        metrics['top1_variance'].append(var_ratio[0] * 100)
        metrics['top3_variance'].append(var_ratio[:3].sum() * 100)

        # Components for 90% variance
        n90 = np.searchsorted(cumvar, 0.9) + 1
        metrics['n90_components'].append(min(n90, len(cumvar)))

    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    x = range(len(layer_names))
    short_names = [name.replace('features.', 'f.') for name in layer_names]

    # Plot 1: Effective rank
    axes[0, 0].bar(x, metrics['effective_rank'], color='steelblue', alpha=0.7)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    axes[0, 0].set_ylabel('Effective Rank')
    axes[0, 0].set_title('Effective Rank (Participation Ratio)')
    axes[0, 0].grid(True, alpha=0.3, axis='y')

    # Plot 2: Top-1 and Top-3 variance
    width = 0.35
    axes[0, 1].bar([i - width/2 for i in x], metrics['top1_variance'],
                   width, label='Top-1', color='coral', alpha=0.7)
    axes[0, 1].bar([i + width/2 for i in x], metrics['top3_variance'],
                   width, label='Top-3', color='forestgreen', alpha=0.7)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    axes[0, 1].set_ylabel('Variance Explained (%)')
    axes[0, 1].set_title('Variance Explained by Top Components')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    # Plot 3: Components for 90% variance
    axes[1, 0].bar(x, metrics['n90_components'], color='purple', alpha=0.7)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    axes[1, 0].set_ylabel('Number of Components')
    axes[1, 0].set_title('Components Needed for 90% Variance')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # Plot 4: Layer dimensions
    c_out = [pca_results[name]['shape'][0] for name in layer_names]
    c_in = [pca_results[name]['shape'][1] for name in layer_names]
    axes[1, 1].bar([i - width/2 for i in x], c_in, width, label='C_in', color='skyblue', alpha=0.7)
    axes[1, 1].bar([i + width/2 for i in x], c_out, width, label='C_out', color='salmon', alpha=0.7)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    axes[1, 1].set_ylabel('Number of Channels')
    axes[1, 1].set_title('Layer Channel Dimensions')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to {save_path}")
    plt.show()

    return fig, metrics


def main():
    """
    Main function to run the CNN weight PCA analysis.
    """
    print("=" * 60)
    print("CNN Weight PCA Analysis")
    print("=" * 60)

    # Step 1: Load or train model
    print("\n[Step 1] Loading/Training CNN model...")
    model = download_pretrained_model()
    model.eval()

    # Step 2: Extract convolutional weights
    print("\n[Step 2] Extracting convolutional layer weights...")
    conv_weights = extract_conv_weights(model)

    # Step 3: Perform PCA analysis
    print("\n[Step 3] Performing PCA analysis...")
    print("(Treating spatial dimensions H,W as samples in C_in×C_out space)")
    pca_results = perform_pca_analysis(conv_weights)

    # Step 4: Plot results
    print("\n[Step 4] Plotting eigenvalue spectra...")
    plot_eigenvalue_spectra(pca_results)
    plot_layer_comparison(pca_results)

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)

    return model, conv_weights, pca_results


if __name__ == "__main__":
    main()
