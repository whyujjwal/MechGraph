# MechGraph: Neuro-Symbolic Molecular Mechanism Prediction

## Overview

This repository contains the reference implementation for the **MechGraph** paper. MechGraph is a neuro-symbolic architecture designed to predict complex organic reaction mechanisms.

Standard Large Language Models (LLMs) trained on text representations of molecules (like SMILES) often fail to grasp 2D/3D topological information crucial for understanding reactivity (e.g., electron pushing, steric effects).

MechGraph addresses this by bridging the modality gap. It uses a **Graph Neural Network (GNN)** to encode molecular structures and a trainable linear **Projector** to map these graph embeddings directly into the input token embedding space of a frozen **LLM**. This allows the LLM to "see" the graph structure as a token alongside text instructions.

### Key Features

  * **Multimodal Input:** Accepts 2D molecular graphs (via PyTorch Geometric) and text prompts simultaneously.
  * **GIN Encoder:** Uses a Graph Isomorphism Network to extract topology-aware molecular features.
  * **Modality Projector:** A learnable adapter that aligns graph feature dimensions with LLM token dimensions.
  * **LLM Integration:** Compatible with Hugging Face Transformers models (e.g., Llama-2, Mistral) for generating step-by-step mechanistic explanations.

-----

## Project Structure

```
mechgraph/
│
├── data_processor.py       # Utilities to convert SMILES strings to PyG Data objects
├── modeling_mechgraph.py   # Core architecture: GraphEncoder, Projector, and main MechGraphModel
├── run_training.py         # Skeleton script demonstrating the training loop and data loading
├── requirements.txt        # Python dependencies
└── README.md               # This documentation
```

-----

## Installation & Prerequisites

### 1\. Environment

It is highly recommended to use a GPU-enabled environment (CUDA 11.8 or higher).

```bash
# Create a virtual environment (optional but recommended)
conda create -n mechgraph python=3.10
conda activate mechgraph
```

### 2\. Dependencies

Install the required packages. **Note:** The installation of PyTorch Geometric (pyg) can sometimes be tricky depending on your CUDA version. Please refer to the official [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) if the command below fails.

```bash
pip install -r requirements.txt
```

### 3\. Model Weights

You must have access to the base LLM weights (e.g., Llama-2-7B). Ensure you are logged in via Hugging Face CLI if using gated models:

```bash
huggingface-cli login
```

-----

## Architecture Details (`modeling_mechgraph.py`)

The system is composed of three main differentiable blocks:

### 1\. GraphEncoder (GIN)

  * **Input:** Node features (atomic numbers) and edge indices.
  * **Operation:** Applies several layers of Graph Isomorphism Network (GIN) convolutions to aggregate local neighborhood information.
  * **Output:** A globally pooled vector representation of the entire molecule graph.
  * **Dimensions:** `[Batch_Size, Graph_Hidden_Dim]`

### 2\. The Projector

  * **Input:** The pooled graph embedding from the GIN encoder.
  * **Operation:** A simple linear transformation (single layer MLP). This is the critical "bridge" that learns to translate graph mathematics into LLM token semantics.
  * **Output:** An embedding vector matching the LLM's hidden size.
  * **Dimensions:** `[Batch_Size, LLM_Hidden_Dim]` (reshaped to `[B, 1, H]` for injection).

### 3\. MechGraphModel (The Coordinator)

  * This module manages the LLM backbone (frozen by default).
  * In the `forward` pass, it:
    1.  Runs the molecule through the `GraphEncoder` and `Projector`.
    2.  Gets standard text embeddings for the prompt.
    3.  **Concatenates** the projected graph embedding to the beginning of the text embedding sequence.
    4.  Passes the combined multimodal sequence into the LLM.
    5.  Calculates standard Next-Token-Prediction loss, shifting labels appropriately to account for the inserted graph token.

-----

## Usage Guide

### Data Preparation

MechGraph requires data for two training stages:

1.  **Stage 1 (Alignment):** Uses molecule-description pairs. The code defaults to streaming the `pubchem_10m` dataset from Hugging Face.
2.  **Stage 2 (Instruction Tuning):** Uses reaction-mechanism pairs. You must obtain the **PMechDB** dataset.

#### Getting PMechDB Data
1.  Go to the [PMechDB Download Page](https://deeprxn.ics.uci.edu/pmechdb/download).
2.  Request and download the "PMechDB Dataset".
3.  Save the JSON file as `pmechdb.json` in the project root (or update `PMECHDB_PATH` in `run_training.py`).

### Training

The `run_training.py` script is configured to use `dataset_loader.py`.

1.  **Configure Stage:** Open `run_training.py` and set the `STAGE` variable to either `"alignment"` or `"instruction"`.
2.  **Run:**
    ```bash
    python run_training.py
    ```

The script will automatically handle data loading. For the alignment stage, it streams data to avoid large downloads. For the instruction stage, it loads your local PMechDB file.

During training, only the GIN encoder and the linear Projector weights will be updated. The massive LLM backbone remains frozen, making training efficient.