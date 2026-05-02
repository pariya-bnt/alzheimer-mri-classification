# alzheimer-mri-classification

# X_Modul is a modular Multi-Branch CNN architecture with attention layer and learnable activation function

This Architecture is a custom-designed convolutional neural network architecture that combines
multi-branch feature extraction, residual learning, and attention mechanisms
into a reusable and modular CNN backbone.

This repository focuses **only on the architectural design** of the network.
Application-specific training pipelines, datasets, and preprocessing strategies
are intentionally omitted.

# Architectural Ideas Behind X_Modul

X_Modul is built based on the following design principles:

- Multi-branch convolutional modules for diverse feature extraction
- Residual blocks for stable deep learning in deeper networks
- Attention mechanism for feature refinement
- Intermediate supervision strategy for improved gradient flow
- Fully modular structure for research and reuse in other projects

# High-Level Architecture

The network consists of:

1. Loads standardized 2D MRI slices
2. Initial convolutional stem
3. Attention layer for adaptive feature weighting
4. Stacked X-Modules 
5. Residual convolutional blocks (R-Blocks)
6. Auxiliary Classifier
7. Final classification head

This design enables the model to capture both local and global patterns efficiently.


# Project Structure

models
-  custom_layers.py
-  attention.py
-  r_block.py
-  modules.py
-  X_Modul_architecture.py



Each file represents an independent, reusable architectural component.

---

# Implementation Details

The model is implemented using **TensorFlow / Keras Functional API** with a strong
emphasis on modularity, readability, and research-oriented design.

All components can be reused independently in other architectures.

# Design Goals

X_Modul was designed to explore a novel deep learning architecture inspired by
state-of-the-art networks such as GoogLeNet and residual blocks, while
integrating several newly designed components.

Key design principles include:

- Adoption of shortcut connections to facilitate gradient flow
- Learnable activation functions instead of traditional ones for more adaptive feature learning
- Attention mechanisms to emphasize important features
- Modular and multi-branch design for robust feature extraction

While originally applied to early detection of Alzheimer’s disease,
X_Modul is a **general-purpose architecture** that can be utilized for
other image classification, pattern recognition, and feature extraction tasks.
This makes it a flexible backbone for a wide range of research projects.

# Notes

The training pipeline, dataset configuration, and preprocessing techniques are
not included, as this repository is intended to present the architectural design only.

# Author

Designed and implemented by Pariya Banitaghiyan as part of a research-driven deep learning project.

# License

This project is released for research and educational purpose
