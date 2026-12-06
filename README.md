# Neural Network from Scratch in C++

A multilayer perceptron in C++17 using only the standard library (no BLAS or ML frameworks). Trained with mini-batch backpropagation and SGD with momentum, it reaches **~90 % test accuracy on Fashion-MNIST** (89.8-90.2 % across seeds) in about a minute on a single CPU core.

## Features

- Row-major `Matrix` on one contiguous buffer; cache-friendly `A·B`, `Aᵀ·B` and `A·Bᵀ` kernels
- Dense layers with ReLU, softmax output and cross-entropy loss
- He / Xavier initialization
- SGD with momentum, weight decay and step learning-rate decay
- Preallocated buffers: no allocations in the training loop
- Input size and number of classes inferred from the data

## Structure

```
src/
  matrix.h    matrix and multiplication kernels
  nn_func.h   activations, softmax, loss and gradients
  layers.h    dense layer forward / backward
  network.h   network and hyperparameters
  optim.h     SGD with momentum
  data.h      CSV loading and prediction output
  main.cpp    training, validation, prediction
```

## Data

Place the CSV files in `data/`:

```
data/fashion_mnist_{train,test}_vectors.csv   one sample per line, comma-separated integers
data/fashion_mnist_{train,test}_labels.csv    one class index per line
```

## Run

```bash
./run.sh
```

Compiles with `-O3 -march=native -DNDEBUG`, trains, prints validation loss and accuracy per epoch, and writes `train_predictions.csv` and `test_predictions.csv` to the project root. To check accuracy:

```bash
python3 evaluator/evaluate.py test_predictions.csv data/fashion_mnist_test_labels.csv
```

## Hyperparameters

Set in `src/main.cpp`: one hidden layer of 256 units, learning rate 0.05 halved every 10 epochs, momentum 0.9, weight decay 1e-4, batch size 128, 40 epochs, 80/20 train/validation split, seed 42.
