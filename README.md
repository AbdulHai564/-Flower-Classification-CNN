Flower Classification using PyTorch CNN

A deep learning project that uses a Convolutional Neural Network (CNN) built from scratch with PyTorch to classify flower images into different categories.

The project focuses on understanding the complete image-classification workflow, including data preprocessing, CNN architecture, model training, loss calculation, optimization, evaluation, and techniques for reducing overfitting.

Project Overview

The model takes flower images as input and predicts which flower category they belong to.

The project was developed as a hands-on implementation of a CNN using PyTorch, with additional experiments to understand overfitting and improve generalization.

Technologies Used

- Python
- PyTorch
- Torchvision
- Google Colab
- Jupyter Notebook

Dataset

The project uses a multi-class flower image dataset organized into separate folders for each flower category.

The dataset is loaded using PyTorch's "ImageFolder".

Images are resized to:

128 × 128 pixels

The dataset is divided into training and validation sets.

Data Preprocessing

The images are converted into PyTorch tensors and augmented during training.

The augmentation techniques used include:

- Random horizontal flipping
- Random rotation
- Conversion to tensors

Data augmentation helps expose the model to variations of the training images and can reduce overfitting.

CNN Architecture

The model was built from scratch using three convolutional layers.

Architecture

Input Image
     ↓
Convolution Layer 1
     ↓
ReLU
     ↓
Max Pooling
     ↓
Convolution Layer 2
     ↓
ReLU
     ↓
Max Pooling
     ↓
Convolution Layer 3
     ↓
ReLU
     ↓
Max Pooling
     ↓
Flatten
     ↓
Fully Connected Layer
     ↓
ReLU
     ↓
Dropout
     ↓
Fully Connected Layer
     ↓
Output Classes

Convolution Layers

The convolution layers learn visual features from the images.

Earlier layers can learn simpler features such as edges, shapes, and textures, while deeper layers can combine these into more complex patterns.

Max Pooling

Max pooling reduces the spatial dimensions of feature maps while retaining important features.

This reduces the amount of computation and allows the network to focus on stronger features.

ReLU

ReLU introduces non-linearity into the network, allowing it to learn more complex relationships in the image data.

Flattening

After the convolution and pooling layers, the feature maps are flattened before being passed to the fully connected layers.

Dropout

Dropout was added to reduce overfitting by randomly disabling some neurons during training.

nn.Dropout(0.5)

Loss Function

The model uses CrossEntropyLoss:

criterion = nn.CrossEntropyLoss()

The loss measures how different the model's predictions are from the correct labels.

During training, the objective is to reduce this loss by updating the model's weights.

Optimizer

The model uses the Adam optimizer with a learning rate of "0.001":

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

The optimizer uses the gradients calculated during backpropagation to update the model's weights.

Training Process

The model was trained for 15 epochs.

For every batch:

1. Previous gradients are cleared using "optimizer.zero_grad()".
2. Images are passed through the CNN.
3. The model generates predictions.
4. Predictions are compared with the correct labels.
5. Cross-entropy loss is calculated.
6. "loss.backward()" calculates the gradients.
7. "optimizer.step()" updates the model's weights.
8. Training loss and accuracy are tracked.

The process can be summarized as:

Clear Gradients
      ↓
Make Predictions
      ↓
Calculate Loss
      ↓
Calculate Gradients
      ↓
Update Weights
      ↓
Next Batch

The process is repeated for every batch and every epoch.

Model Evaluation

After training, the model is switched to evaluation mode:

model.eval()

Gradient calculation is disabled during evaluation:

with torch.no_grad():

The validation dataset is then passed through the model.

Predictions are compared with the actual labels to calculate validation accuracy.

Correct Predictions
─────────────────── × 100
Total Predictions

Overfitting Experiment

The initial CNN achieved approximately:

Training Accuracy:   100%
Validation Accuracy: 64%

The large difference between training and validation performance suggested that the model was overfitting. The model was performing extremely well on the training data but was not generalizing as effectively to unseen images.

Improvements

To reduce overfitting, the model was modified by introducing:

- Data augmentation
- Dropout

The improved model achieved approximately:

Training Accuracy:   79–82%
Validation Accuracy: 71–73%

The exact results can vary slightly between runs because dropout and random data augmentation introduce randomness during training.

Before vs After

Model| Training Accuracy| Validation Accuracy
Baseline CNN| ~100%| ~64%
CNN + Dropout + Augmentation| ~79–82%| ~71–73%

The improved model has a substantially smaller training-validation gap.

Baseline:
100% training ───────────── 64% validation
        36 percentage-point gap

Improved:
~82% training ─── ~71% validation
        ~11 percentage-point gap

The lower training accuracy is not necessarily a disadvantage. In this case, the reduced gap and improved validation accuracy indicate better generalization.

Training Runtime

Training runtime was also measured during the experiment.

The exact runtime can vary depending on the hardware and resources provided by Google Colab.

Key Concepts

This project demonstrates the following deep learning concepts:

- Image classification
- Convolutional neural networks
- Feature extraction
- Convolution layers
- Max pooling
- ReLU activation
- Fully connected layers
- Flattening feature maps
- Cross-entropy loss
- Gradient calculation
- Backpropagation
- Adam optimization
- Learning rate
- Batch training
- Epochs
- Training accuracy
- Validation accuracy
- Model evaluation
- Overfitting
- Data augmentation
- Dropout
- Generalization

Project Structure

Flower-Classification-CNN/
│
├── Flower_Classification.ipynb
└── README.md

The dataset is not included in the repository.

How to Run

The project was developed using Google Colab.

1. Open the notebook in Google Colab.
2. Download or provide the flower dataset.
3. Update the dataset path if necessary.
4. Run the notebook cells in order.
5. Train the CNN.
6. Evaluate the model on the validation dataset.


Conclusion

This project demonstrates a complete CNN image-classification workflow using PyTorch.

The initial model achieved high training accuracy but showed significant overfitting. Adding data augmentation and dropout reduced the training-validation gap and improved validation accuracy from approximately 64% to 71–73%.

The project demonstrates not only how to build and train a CNN, but also how to evaluate model behavior, identify overfitting, and use experimentation to improve generalization to unseen data.
