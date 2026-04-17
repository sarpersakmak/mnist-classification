# MNIST Classification: Decision Trees vs. Multilayer Perceptron (MLP)

This repository contains the implementation of **CMPE 442 Programming Assignment-2** at TED University. The project compares traditional Machine Learning (Decision Trees) with Deep Learning (MLP) approaches using a subset of the MNIST-784 dataset.

## Author
- **Name:** Sarper Sakmak
- **Student ID:** 14008175400
- **Department:** Software Engineering, TED University

## Project Overview
The goal of this project is to classify handwritten digits (0-9) from the MNIST dataset. It follows a full machine learning pipeline including:
1.  **Data Preparation:** Selecting a stratified subset of 10,000 samples using a deterministic seed (Student ID % 200).
2.  **Normalization:** Scaling pixel values to the [0, 1] range.
3.  **Decision Trees:** Training both pre-pruned (max_depth=5) and unconstrained models to analyze overfitting and the bias-variance tradeoff.
4.  **Multilayer Perceptrons (MLP):** Building neural networks with PyTorch using **ReLU** and **Tanh** activation functions to compare convergence speed and accuracy.
5.  **Evaluation:** Final testing using Accuracy, Precision, Recall, and F1-Score.

## Project Structure
- `main.py`: The central orchestrator that runs the entire pipeline.
- `data_utils.py`: Contains functions for fetching data from OpenML, stratified splitting (70% Train, 15% Val, 15% Test), and normalization.
- `decision_tree.py`: Implements and evaluates Scikit-learn Decision Tree classifiers.
- `mlp_model.py`: Implements PyTorch MLP models, training loops, and visualization of loss/accuracy curves.
- `report/`: (Generated automatically) Contains PNG plots for loss and accuracy curves.

## Requirements
To run this project, you need Python 3.8+ and the following libraries:
- **NumPy**: For numerical operations.
- **Scikit-learn**: For Decision Tree implementation and data splitting.
- **PyTorch**: For building and training MLP models.
- **Matplotlib**: For plotting training histories.

## How to Run (PyCharm)
1.  **Clone the repository** to your local machine.
2.  **Open the project in PyCharm**.
3.  **Configure a Python Interpreter** (Python 3.8 or higher is recommended).
4.  **Install the dependencies** via terminal:
    ```bash
    pip install numpy scikit-learn torch matplotlib
    ```
5.  **Run `main.py`**. The results will be displayed in the console, and loss curves will be saved in the `report/` folder.

## Results Summary
Based on the execution, the **MLP (ReLU)** model achieved the highest performance (~93.8% accuracy), significantly outperforming the Decision Trees. The unconstrained Decision Tree showed clear signs of **overfitting** with 100% training accuracy but lower validation results.

---
[cite_start]*Developed as part of the Introduction to Machine Learning course (CMPE 442)[cite: 1].*
