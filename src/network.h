#pragma once
#include "layers.h"
#include "optim.h"
#include <cstddef>
#include <vector>

struct HyperParams {
  Scalar lr;
  Scalar momentum;
  Scalar weight_decay;
  std::vector<size_t> sizes;
  size_t n_epochs;
  size_t B_max;
  Scalar train_val_split;
};

struct NeuralNetwork {
  std::vector<DenseLayer> layers;
  int n_layers;
  size_t B_max;

  /// sizes = {D_in, D_model..., n_class}
  NeuralNetwork(size_t B_max, const std::vector<size_t> &sizes,
                std::mt19937 &rng)
      : B_max(B_max) {
    n_layers = int(sizes.size() - 1);
    layers.reserve(n_layers);

    for (int i = 0; i < n_layers; ++i) {
      bool is_last = i == (n_layers - 1);
      layers.emplace_back(sizes[i], sizes[i + 1], B_max, is_last, i == 0, rng);
    }
  }

  void set_batch_rows(size_t n) {
    assert(n <= B_max && "set_batch_rows: cannot increase beyond B_max");
    for (int i = 0; i < n_layers; ++i) {
      layers[i].set_batch_rows(n);
    }
  }

  const Matrix &forward(const Matrix &X) {
    const Matrix *X_current = &X;

    for (int i = 0; i < n_layers; ++i) {
      layers[i].forward(*X_current);
      X_current = &layers[i].A;
    }

    return *X_current;
  }

  /// uses dX from layer above as dA of the current layer
  void backward(const std::vector<int> &y_true) {
    DenseLayer &last_layer = layers.back();
    last_layer.backward_last(y_true);
    const Matrix *dA_current = &last_layer.dX;

    for (int i = n_layers - 2; i >= 0; --i) {
      layers[i].backward_hidden(*dA_current);
      dA_current = &layers[i].dX;
    }
  }

  /// optimizer step over all layers
  void update(Scalar lr, Scalar momentum, Scalar weight_decay) {
    for (int i = 0; i < n_layers; ++i) {
      DenseLayer &current_layer = layers[i];
      sgd_momentum_step(current_layer.W, current_layer.dW, current_layer.vW, lr,
                        momentum, weight_decay);
      // no weiught decay for bias -> it does not cause overfitting
      sgd_momentum_step(current_layer.b, current_layer.db, current_layer.vb, lr,
                        momentum, Scalar(0));
    }
  }

  void predict(const Matrix &X, std::vector<int> &out);
};
