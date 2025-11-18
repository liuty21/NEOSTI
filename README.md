# NEOSTI - A Neuromorphic Electronic-Opto Spatial-Temporal Hybrid Image Sensor

This is a sample code for training NEOSTI model on a demo dataset, UnityEyes dataset.

## Requirements
* Python 3.7+
* numpy >= 1.21.0
* torch >= 1.1.0
* torchvision >= 0.3.0
* pillow >= 9.1.0
* scipy >= 1.3.0

## Instructions
1. Enter the ./code directory.
2. Run the demo script main.py.
`python main.py`

## Output
The demo script is expected to:
1. Print the loss and accuracy during the training process.
2. Save the current optimal model parameters in `./results/best_model.pth` during the training process.
3. Print the accuracy and convolution kernel parameters of the best model after training.

## License
This project is licensed under the MIT License.
