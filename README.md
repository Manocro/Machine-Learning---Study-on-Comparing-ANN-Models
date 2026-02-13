## Neural Network Spiral Classification
This repository contains a comparative analysis and implementation of various neural network architectures designed to classify complex, non-linear spiral datasets. The project explores the impact of network depth, width, and regularization (Dropout) on both quantitative accuracy and the linear separability of latent feature spaces.

## Project Overview
The goal of this project was to identify the most reliable neural network configuration to classify a 2D spiral dataset. The experimentation process involved:


Model Selection: Testing four different architectures over multiple runs to ensure stability. 


Latent Space Visualization: Using Principal Component Analysis (PCA) to visualize how the model transforms non-linear input data into a linearly separable space in the final hidden layer. 
+1


Regularization Analysis: Investigating the "visual vs. actual" performance trade-offs when using Dropout layers. 
+1

## Model Configurations
The following architectures were evaluated based on their Average Validation Accuracy (3-run average): 

Model	Architecture	Avg. Accuracy	Notes
Model 1	Shallow (8 nodes)	59.25%	
Too simple for non-linear shapes. 

Model 2	Deep (16/8 nodes)	90.40%	
Improved but unstable; prone to local minima. 

Model 3	Wider & Deeper (32/16 nodes)	99.82%	

Clear winner; highly stable and accurate. 
+1

Model 4	Dropout (32/16 nodes)	97.05%	
Consistently good, but slightly lower accuracy. 

## Key Findings: The "Cleanliness" Illusion
An additional analysis was conducted comparing Model 3 (No Dropout) and Model 4 (with Dropout). 


Visual Representation: Model 4 produced a "cleaner" and more compact PCA-reduced plot of the last hidden layer. 


Quantitative Reality: Despite the tidier plot, Model 4 made 31 errors compared to Model 3’s 3 errors. 


Lesson Learned: Highly aggressive regularization (Dropout) can lead a model to "give up" on complex boundary points to achieve tighter clustering, proving that quantitative metrics must prioritize visual intuition. 

## Files in this Repository
DeLaRosaModesto_Manuel_a3_report.pdf: Detailed project report including performance metrics, confusion matrices, and PCA visualizations.

DeLaRosaModesto_Manuel_a3_selection.py: Script used for the initial model selection and validation experiments.

DeLaRosaModesto_Manuel_a3_evaluation.py: Script for training the final selected model on the full dataset and generating latent space plots.

## Requirements
Python 3.x

NumPy

Matplotlib

Scikit-learn

TensorFlow/Keras

## Usage
Model Selection:
Run the selection script to view the validation performance of different architectures:

Bash
python DeLaRosaModesto_Manuel_a3_selection.py
Final Evaluation:
Run the evaluation script to train the final model and generate PCA visualizations:

Bash
python DeLaRosaModesto_Manuel_a3_evaluation.py
