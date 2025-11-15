#Manuel Edwardo De La Rosa Modesto

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout

# --- Starter Code Functions ---

def plot_data(A, y, title=None, filename=None):
    '''
    You can use this function to plot the data in the original attribute space or in the latent
    space given by the outputs of the last hidden layer. If you want to plot the output of a 
    hidden layer that has >2 dimensions, you need to first run the output through the PCA function.    
    
    arguments:
    ----------
    A: 2-dimensional attributes of the dataset; could be original X or latent attributes given by a hidden layer. 
    y: class labels for A.
    filename: If provided, saves the plot to this file instead of showing it.
    '''
    # Create a list of color names depending on class label.
    colors = ['blue' if label==0 else 'orange' for label in y]
    
    A_class_0 = A[y==0]
    A_class_1 = A[y==1]
    
    # Plot the observations of each class with distinct colors.
    plt.figure(figsize=(6,6))
    plt.scatter(A_class_0[:, 0], A_class_0[:, 1], c='orange', s=10, label='class 0')
    plt.scatter(A_class_1[:, 0], A_class_1[:, 1], c='blue', s=10, label='class 1')
    plt.legend()
    
    if title is not None:
        plt.title(title)
    
    # --- MODIFIED SECTION ---
    # Save the plot to a file if a filename is given, otherwise show it
    if filename is not None:
        plt.savefig(filename)
        print(f"Plot saved to {filename}")
    else:
        plt.show()
    
    plt.close()
    
    
def load_dataset(fname):
    data = np.load(fname)
    X = data[:, :2]
    y = data[:, -1]
    return X, y
    
    
def PCA_2d(A):
    '''
    arguments:
    ----------
    A: a matrix with any number of columns (i.f., attributes).
    
    This function will return a dimensionally reduced version of A with 2 dimensions. 
    '''
    pca = PCA(n_components=2)
    A_2d = pca.fit_transform(A)
    
    return A_2d

# --- Helper Function for Final Model ---

def build_best_model():
    # This is Model 3: Wider & Deeper (32, 16 nodes)
    #model = Sequential([
    #    Dense(32, activation='relu', input_shape=(2,)),
    #    Dense(16, activation='relu', name='last_hidden_layer'), # Named this layer
    #    Dense(1, activation='sigmoid')
    #])
    
    #model.compile(optimizer='adam',
    #              loss='binary_crossentropy',
    #              metrics=['accuracy'])
    #return model

    # This is Model 4: Deeper network with dropout (explanation on why I chose to end up evaluating both on the report.)
    model = Sequential([
        Dense(32, activation='relu', input_shape=(2,)),
        Dropout(0.2),  # Dropout layer
        Dense(16, activation='relu', name = 'last_hidden_layer'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy'])
    return model

# --- Main Program Logic ---

if __name__ == '__main__':
    # 1. Train a neural network on the full training data
    X_train, y_train = load_dataset('spiral_data_train.npy')
    
    print("Training best model (Model 3: 32, 16 nodes) on full training dataset...")
    final_model = build_best_model()
    final_model.fit(X_train, y_train, epochs=100, verbose=1)
    print("Training complete.")
    print("-" * 30)
    
    # 2. Load the test data
    X_test, y_test = load_dataset('spiral_data_test.npy')
    
    # Get model's predictions for the test data
    y_pred_prob = final_model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten() # Convert probabilities to 0 or 1 labels
    
    # 3. Get performance measures on the test data
    print("Test Data Performance Metrics:")
    print(f"  Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"  F1 Score: {f1_score(y_test, y_pred):.4f}")
    print("\n  Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("-" * 30)

    # 4. Plot the original test data
    print("Generating plots...")
    plot_data(X_test, y_test, 
              title='Original Test Data', 
              filename='plot_test_data.png')
    
    # 4. Plot the output of the last hidden layer
    
    # Create a new model to output the last hidden layer
    try:
        hidden_layer_model = Model(inputs=final_model.inputs,
                                   outputs=final_model.get_layer('last_hidden_layer').output)
    except ValueError:
        print("\nError: Could not find 'last_hidden_layer'.")
        print("Please name your last hidden layer: Dense(..., name='last_hidden_layer')")
        exit()
        
    hidden_output = hidden_layer_model.predict(X_test)
    
    # Check if we need to use PCA
    if hidden_output.shape[1] > 2:
        hidden_output_2d = PCA_2d(hidden_output)
        plot_title = f'Last Hidden Layer Output (PCA-reduced to 2D)'
    else:
        hidden_output_2d = hidden_output
        plot_title = f'Last Hidden Layer Output'

    plot_data(hidden_output_2d, y_test, 
              title=plot_title, 
              filename='plot_hidden_layer.png')

    print("All plots saved.")