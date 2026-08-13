# Adversarial Examples in Neural Networks: Reproducing FGSM

This repository implements the Fast Gradient Sign Method (FGSM) adversarial attack on a PyTorch Convolutional Neural Network (CNN) trained on the MNIST dataset. It demonstrates how easily neural networks can be fooled by visually imperceptible noise and implements Adversarial Training to build robust defenses against such attacks.

## Tech Stack
- **Deep Learning Framework**: PyTorch, TorchVision
- **Programming Language**: Python 3
- **Data Visualization**: Matplotlib, NumPy
- **Environment**: Jupyter Notebook

## System Architecture

### 1. SimpleCNN Architecture
```mermaid
graph TD
    classDef input fill:#e1f5fe,stroke:#039be5,stroke-width:2px;
    classDef conv fill:#e8f5e9,stroke:#43a047,stroke-width:2px;
    classDef pool fill:#fff3e0,stroke:#fb8c00,stroke-width:2px;
    classDef dense fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px;
    classDef output fill:#ffebee,stroke:#e53935,stroke-width:2px;

    A(["Input Image (1x28x28)"]):::input
    B["Conv2d 3x3 + ReLU (32 Channels)"]:::conv
    C[("MaxPool2d (2x2)")]:::pool
    D["Conv2d 3x3 + ReLU (64 Channels)"]:::conv
    E[("MaxPool2d (2x2)")]:::pool
    F>"Flatten (3136 Features)"]
    G{{"Linear + ReLU (128 Units)"}}:::dense
    H(["Output Logits (10 Classes)"]):::output

    A ==> B
    B -.-> C
    C ==> D
    D -.-> E
    E ==> F
    F ==> G
    G -.-> H
```

### 2. FGSM Attack & Adversarial Training Pipeline
```mermaid
graph LR
    classDef data fill:#e3f2fd,stroke:#1e88e5,stroke-width:2px;
    classDef process fill:#f5f5f5,stroke:#616161,stroke-width:2px;
    classDef attack fill:#ffebee,stroke:#e53935,stroke-width:2px;
    classDef loss fill:#fff3e0,stroke:#fb8c00,stroke-width:2px;
    classDef update fill:#e8f5e9,stroke:#43a047,stroke-width:2px;

    subgraph "1. FGSM Attack Generation"
        direction LR
        A(["Clean Image"]):::data ==> B("Forward Pass"):::process
        B --> C{"Compute Loss"}:::loss
        C --> D("Backward Pass"):::process
        D ==> E[/"Extract Gradients"/]:::attack
        E --> F["Add Epsilon * Sign"]:::attack
        F ==> G(["Adversarial Image"]):::data
    end

    subgraph "2. Adversarial Training Loop"
        direction LR
        A -.-> H("Clean Forward Pass"):::process
        G -.-> I("Adv Forward Pass"):::process
        H --> J{"Clean Loss"}:::loss
        I --> K{"Adversarial Loss"}:::loss
        J ==> L(("Mixed Loss")):::loss
        K ==> L
        L ==> M("Backprop & Update Weights"):::update
    end
```

## Results & Metrics

### 1. Neural Network Vulnerability (The Attack)
The model was initially trained to a **98.45% baseline accuracy** on clean MNIST test data. 
By applying the FGSM attack, we systematically perturbed the input images. As the perturbation strength (`epsilon`) increased, the model's classification accuracy degraded drastically, plunging to **8.62%** at `epsilon=0.30`.

![FGSM Attack Accuracy Drop](fgsm_accuracy.png)

### 2. Model Resilience (The Defense)
To fortify the model, we implemented a state-safe **Adversarial Training Loop**, mixing clean and adversarial examples during the training process. 
This allowed the model to recover its robustness, surging the adversarial accuracy back up to **96.15%** under an `epsilon=0.20` attack, while successfully preserving a **99.08% precision** on standard, clean workloads.

![Robustness Comparison](robustness_comparison.png)