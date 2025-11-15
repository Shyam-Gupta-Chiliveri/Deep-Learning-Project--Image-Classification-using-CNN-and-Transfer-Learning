# CIFAR-10 Image Classification with CNN and Transfer Learning

A comprehensive deep learning project implementing multiple CNN architectures and transfer learning approaches for CIFAR-10 image classification, achieving high accuracy through data augmentation, regularization techniques, and state-of-the-art pretrained models.

## 📋 Project Overview

This project explores various approaches to image classification on the CIFAR-10 dataset, ranging from custom CNN architectures to transfer learning with pretrained models. The implementation demonstrates how to overcome overfitting through data augmentation, proper regularization, and leveraging powerful pretrained networks.

### Dataset

**CIFAR-10** consists of 60,000 32x32 color images across 10 classes:
- Training set: 50,000 images
- Test set: 10,000 images
- Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## 🎯 Key Features

### 1. Custom CNN Models
- **Simple CNN**: Lightweight architecture with optimized dropout rates
- **Deep CNN**: More complex architecture with progressive dropout strategy
- Both models include L2 regularization and batch normalization

### 2. Transfer Learning Models
Four state-of-the-art pretrained architectures fine-tuned for CIFAR-10:
- **MobileNetV2**: Efficient mobile-optimized architecture
- **ResNet50**: Deep residual network with skip connections
- **EfficientNetB0**: Compound scaling for optimal efficiency
- **DenseNet121**: Dense connections for feature reuse

### 3. Advanced Techniques
- **Data Augmentation**: Random flips, rotations, zoom, and shifts
- **Regularization**: Dropout layers and L2 weight decay
- **Learning Rate Scheduling**: Cosine annealing and ReduceLROnPlateau
- **Early Stopping**: Prevents overfitting with patience-based monitoring
- **Two-Phase Training**: Feature extraction followed by fine-tuning

## 🚀 Getting Started

### Prerequisites

```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn
```

### Running the Notebook

1. Open the notebook in Google Colab or Jupyter
2. Mount Google Drive (if using Colab):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Execute cells sequentially to:
   - Load and explore the CIFAR-10 dataset
   - Preprocess and augment data
   - Train custom CNN models
   - Implement transfer learning
   - Compare model performance

## 🏗️ Model Architectures

### Custom CNN (Simple)
```
Conv2D (32 filters) → BatchNorm → MaxPool → Dropout(0.25)
Conv2D (64 filters) → BatchNorm → MaxPool → Dropout(0.25)
Flatten
Dense (256 units) → Dropout(0.5)
Dense (10 units, softmax)
```

### Custom CNN (Deep)
```
Conv2D (64 filters) → BatchNorm → Conv2D → MaxPool → Dropout(0.2)
Conv2D (128 filters) → BatchNorm → Conv2D → MaxPool → Dropout(0.3)
Conv2D (256 filters) → BatchNorm → Conv2D → MaxPool → Dropout(0.4)
Flatten
Dense (512 units) → Dropout(0.5)
Dense (10 units, softmax)
```

### Transfer Learning Architecture
```
Pretrained Base (frozen) → Feature Extraction
GlobalAveragePooling2D
Dense (256 units) → Dropout(0.5)
Dense (10 units, softmax)

[Fine-tuning Phase: Unfreeze top layers]
```

## 📊 Training Strategy

### Phase 1: Custom CNNs
- **Optimizer**: Adam
- **Learning Rate**: 0.001 with cosine annealing
- **Batch Size**: 64
- **Epochs**: Up to 100 with early stopping
- **Loss**: Categorical crossentropy

### Phase 2: Transfer Learning - Feature Extraction
- Base model frozen
- Train only classification head
- Learning Rate: 0.001
- Epochs: 15-20

### Phase 3: Transfer Learning - Fine-Tuning
- Unfreeze top layers of base model
- Lower learning rate: 0.0001
- Epochs: 10-15
- Careful monitoring to prevent overfitting

## 📈 Results & Evaluation

The notebook includes comprehensive evaluation:
- **Training/Validation curves**: Loss and accuracy over epochs
- **Confusion matrices**: Detailed classification performance
- **Classification reports**: Precision, recall, F1-score per class
- **Model comparison**: Side-by-side performance metrics
- **Prediction visualization**: Sample predictions with confidence scores

### Performance Metrics
Each model is evaluated on:
- Test accuracy
- Per-class precision and recall
- Confusion matrix analysis
- Training efficiency (epochs to convergence)

## 🎨 Visualization

The project includes multiple visualization types:
1. **Data Exploration**: Sample images from each class
2. **Training History**: Loss/accuracy curves
3. **Confusion Matrices**: Heatmaps for each model
4. **Prediction Samples**: Grid of predictions with true labels
5. **Model Comparison**: Comparative performance charts

## 💾 Model Saving

Trained models are saved for future use:
```python
model.save('/content/drive/MyDrive/cifar10_model_name.h5')
```

## 🔧 Data Augmentation

Applied transformations:
- Horizontal flips
- Rotation (±15 degrees)
- Width/height shifts (±10%)
- Zoom (±10%)
- All augmentations applied in real-time during training

## 📝 Key Improvements Over Baseline

1. **Data Augmentation**: Significantly reduces overfitting
2. **Batch Normalization**: Stabilizes training and improves convergence
3. **Progressive Dropout**: Higher rates in deeper layers
4. **L2 Regularization**: Prevents large weight values
5. **Learning Rate Scheduling**: Adaptive learning for better optimization
6. **Transfer Learning**: Leverages pretrained ImageNet knowledge

## 🎓 Learning Outcomes

This project demonstrates:
- Building CNNs from scratch in TensorFlow/Keras
- Implementing data augmentation pipelines
- Applying regularization techniques
- Using transfer learning effectively
- Proper train/validation/test split methodology
- Model evaluation and comparison
- Hyperparameter tuning strategies

## 📚 References

- CIFAR-10 Dataset: [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)
- TensorFlow Documentation: [https://www.tensorflow.org/](https://www.tensorflow.org/)
- Keras Applications: [https://keras.io/api/applications/](https://keras.io/api/applications/)

## 🤝 Contributing

Feel free to fork this project and experiment with:
- Different architectures
- Additional augmentation techniques
- Other pretrained models
- Hyperparameter optimization
- Ensemble methods

## 📄 License

This project is open source and available for educational purposes.

## ✨ Acknowledgments

- TensorFlow/Keras team for the excellent framework
- CIFAR-10 dataset creators
- Pretrained model authors (MobileNet, ResNet, EfficientNet, DenseNet)

---

**Note**: This notebook is designed to run in Google Colab with GPU acceleration for faster training. Adjust batch sizes and model complexity based on available hardware.
