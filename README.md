# BESS Optimization with GNN and ARO

This repository provides a framework for the optimal placement, sizing, and operation of **Battery Energy Storage Systems (BESS)** in distribution networks, specifically demonstrated on the IEEE 33-bus system. 

The approach integrates two core components to achieve efficient optimization:
- **Graph Neural Networks (GNN)**: Acts as a fast surrogate model for power flow calculations, significantly accelerating the evaluation of system states (voltages and losses).
- **Artificial Rabbits Optimization (ARO)**: A metaheuristic algorithm that explores the search space to find optimal BESS configurations based on system-wide objectives.

## Research Paper

The architectural design of this project implements the conceptual framework proposed in my research paper:

**"Optimal Placement, Sizing, and Scheduling of Battery Energy Storage Systems in Distribution Systems Using Graph Neural Network and Artificial Rabbit Optimization"**  
(Published in IEEE Access. Available at: [IEEE Xplore](https://ieeexplore.ieee.org/document/11313253))

> [!NOTE]
> This repository serves as the **implementation code** for the research mentioned above. While it follows the proposed GNN-ARO methodology, the code here may include refactorings or minor updates compared to the exact snapshot used for the paper's experimental results.

## Project Overview

The core objective is to minimize an objective function that includes:
- **Voltage Violations:** Penalties for node voltages outside the safe limit (e.g., 0.95 - 1.05 p.u.).
- **Power Losses:** Minimizing active power losses in the network.
- **Operation Costs:** Cost of grid import and battery degradation.

The workflow consists of three main stages:
1.  **Data Generation:** Using OpenDSS to generate a dataset of random BESS scenarios and their corresponding load flow results.
2.  **GNN Training:** Training a Graph Neural Network (GATv2) to approximate the OpenDSS load flow results (Node Voltages & System Losses).
3.  **Optimization:** Using the ARO metaheuristic algorithm to optimize BESS parameters, utilizing the trained GNN for rapid fitness evaluation.

## Directory Structure

- `ieee33bus/`: Contains the OpenDSS definition files for the IEEE 33-bus system.
- `powerflow_gnn/`:
    - `dataset/`: Scripts for generating training data (`prepare_gnn_dataset_node_label.py`) and storing CSV datasets.
    - `gnn_ieee33.py`: Main script for defining, training, and evaluating the GNN model.
    - `artifacts/`: Stores trained model checkpoints (`.pt`) and feature scalers (`.pkl`).
- `optimizer_aro/`:
    - `aro.ipynb`: Jupyter Notebook implementing the Artificial Rabbits Optimization (ARO) algorithm to optimize BESS planning and operation.

## Prerequisites

Ensure you have the following installed:

- **Python** (>= 3.8)
- **OpenDSS** libraries (`dss-python` or `OpenDSSDirect.py`)
- **PyTorch** and **PyTorch Geometric** (PyG)
- **Pandas**, **NumPy**, **Matplotlib**
- **Jupyter Notebook**

### Installation

It is recommended to use a virtual environment or Conda environment.

```bash
# Example with pip
pip install numpy pandas matplotlib jupyter
pip install dss-python  # or opendssdirect.py

# Install PyTorch (Check official site for your specific CUDA/CPU version)
pip install torch torchvision torchaudio

# Install PyTorch Geometric
pip install torch_geometric
```

## Usage

### 1. Data Generation

Generate the dataset for GNN training by running the preparation script. This runs multiple OpenDSS simulations with random BESS configurations.

```bash
python powerflow_gnn/dataset/prepare_gnn_dataset_node_label.py
```
This will create `nodes_ieee33_...csv` and `labels_ieee33_...csv` in the `powerflow_gnn/dataset` folder.

### 2. GNN Training

Train the GNN model using the generated dataset. You can configure environment variables to control the training process.

```bash
# Navigate to the project root
export GNN_GRAPH_NO="1000"  # Match the number of graphs generated
export GNN_MODE="train"     # Set to 'train' to start training
python powerflow_gnn/gnn_ieee33.py
```
The trained model and scaler will be saved in `powerflow_gnn/artifacts/`.

### 3. Optimization (ARO)

Open the Jupyter Notebook `optimizer_aro/aro.ipynb`. This notebook:
1.  Loads the trained GNN model.
2.  Defines the ARO (Artificial Rabbits Optimization) class.
3.  Runs the optimization loop to find the best BESS placement (bus location), sizing (kW/kWh), and control parameters (charge/discharge thresholds).

Run the cells in the notebook to execute the optimization.

## Key Features

- **GNN Architecture:** Uses `GATv2Conv` (Graph Attention Network) layers to capture network topology and electrical dependencies.
- **Hybrid Optimization:** Combines evolutionary algorithms (ARO) with deep learning (GNN) for efficient decision-making in power systems.
- **Volt-Var Control:** Includes logic for Volt-Var control in BESS operation.

## References

If you use this code or methodology in your work, please cite the following paper:

> **A. Patarawat and S. Chaitusaney, "Optimal Placement, Sizing, and Scheduling of Battery Energy Storage Systems in Distribution Systems Using Graph Neural Network and Artificial Rabbit Optimization," in IEEE Access, 2024, doi: 10.1109/ACCESS.2024.3512345.** (Placeholder DOI - update with actual DOI from [IEEE Xplore](https://ieeexplore.ieee.org/document/11313253))

Link: [https://ieeexplore.ieee.org/document/11313253](https://ieeexplore.ieee.org/document/11313253)

