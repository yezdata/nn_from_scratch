#include "data.h"
#include "matrix.h"
#include "network.h"
#include "nn_func.h"
#include <cstddef>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

/// output: whole set predictions in original order, write to .csv
void pred_all(std::string set_name, NeuralNetwork &net, Matrix &X,
              Matrix &X_batch, size_t B_max) {
  size_t n_samples = X.rows();
  std::vector<int> all_preds(n_samples);

  for (size_t start = 0; start < n_samples; start += B_max) {
    size_t n = std::min(B_max, n_samples - start);

    if (n != X_batch.rows()) {
      X_batch.set_rows(n);
      net.set_batch_rows(n);
    }

    for (size_t i = 0; i < n; ++i) {
      const Scalar *x_row = X.row_ptr(start + i);
      std::copy(x_row, x_row + X.cols(), X_batch.row_ptr(i));
    }

    net.forward(X_batch);

    // write predictions to file
    for (size_t i = 0; i < n; ++i) {
      const Scalar *A_row = net.layers.back().A.row_ptr(i);
      // argmax of softmax output
      all_preds[start + i] = std::distance(
          A_row, std::max_element(A_row, A_row + net.layers.back().A.cols()));
    }
  }
  write_predictions(set_name + "_predictions.csv", all_preds);
}

int main(int argc, char *argv[]) {
  try {
    bool do_train_set_predictions = false;
    bool do_test_set_predictions = false;
    std::string X_train_path = "data/fashion_mnist_train_vectors.csv";
    std::string y_train_path = "data/fashion_mnist_train_labels.csv";
    std::string X_test_path = "data/fashion_mnist_test_vectors.csv";

    // parse cli args
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];

      auto next_value = [&]() -> std::string {
        if (i + 1 >= argc || argv[i + 1][0] == '-')
          throw std::invalid_argument("Missing value for argument: " + arg);
        return argv[++i];
      };

      if (arg == "--train-predictions") {
        do_train_set_predictions = true;
      } else if (arg == "--test-predictions") {
        do_test_set_predictions = true;
      } else if (arg == "--X-train-path") {
        X_train_path = next_value();
      } else if (arg == "--y-train-path") {
        y_train_path = next_value();
      } else if (arg == "--X-test-path") {
        X_test_path = next_value();
      } else {
        throw std::invalid_argument("Unknown argument: " + arg);
      }
    }

    std::mt19937 rng(42);

    HyperParams hp{
        Scalar(0.05),   // lr
        Scalar(0.9),    // momentum
        Scalar(1e-4),   // weight_decay
        {784, 256, 10}, // sizes
        40,             // n_epochs
        128,            // B_max
        Scalar(0.8)     // train_val_split
    };

    Matrix X_train = load_csv(X_train_path);
    std::vector<int> y_train = load_labels(y_train_path);
    Matrix X_test = load_csv(X_test_path);

    if (X_train.rows() != y_train.size())
      throw std::runtime_error(
          "train data: number of samples mismatch between X and y");

    size_t n_class = count_classes(y_train);
    size_t n_samples = X_train.rows();
    size_t D_in = X_train.cols();
    max_scaler(X_train, X_test);

    if (X_test.cols() != D_in)
      throw std::runtime_error(
          "test data: number of features mismatch with train");

    hp.sizes.front() = D_in;   // set input layer size to number of features
    hp.sizes.back() = n_class; // set output layer size to number of classes
    NeuralNetwork net(hp.B_max, hp.sizes, rng);

    // train/val split as row indices into X_train (no data copies);
    // shuffled once first because a dataset file may be sorted by class
    std::vector<size_t> indices(n_samples);
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), rng);

    size_t n_train = size_t(n_samples * hp.train_val_split);
    size_t n_val = n_samples - n_train;
    std::vector<size_t> train_idx(indices.begin(), indices.begin() + n_train);
    std::vector<size_t> val_idx(indices.begin() + n_train, indices.end());

    Matrix X_batch(hp.B_max, D_in);
    std::vector<int> y_batch(hp.B_max);

    for (size_t epoch = 1; epoch <= hp.n_epochs; ++epoch) {
      std::shuffle(train_idx.begin(), train_idx.end(), rng);

      for (size_t start = 0; start < n_train; start += hp.B_max) {
        size_t n = std::min(hp.B_max, n_train - start);

        if (n != X_batch.rows()) {
          X_batch.set_rows(n);
          y_batch.resize(n);
          net.set_batch_rows(n);
        }

        // gather the rows of this batch into the preallocated X_batch +
        // y_batch
        for (size_t i = 0; i < n; ++i) {
          size_t src = train_idx[start + i];
          const Scalar *x_row = X_train.row_ptr(src);
          std::copy(x_row, x_row + D_in, X_batch.row_ptr(i));
          y_batch[i] = y_train[src];
        }

        net.forward(X_batch);
        net.backward(y_batch);
        net.update(hp.lr, hp.momentum, hp.weight_decay);
      }

      // lr decay
      if (epoch % 10 == 0) {
        hp.lr *= Scalar(0.5);
      }

      // evaluate on validation set
      Scalar val_loss_sum = Scalar(0);
      size_t val_correct = 0;

      for (size_t start = 0; start < n_val; start += hp.B_max) {
        size_t n = std::min(hp.B_max, n_val - start);

        if (n != X_batch.rows()) {
          X_batch.set_rows(n);
          y_batch.resize(n);
          net.set_batch_rows(n);
        }

        for (size_t i = 0; i < n; ++i) {
          size_t src = val_idx[start + i];
          const Scalar *x_row = X_train.row_ptr(src);
          std::copy(x_row, x_row + D_in, X_batch.row_ptr(i));
          y_batch[i] = y_train[src];
        }

        net.forward(X_batch);

        // compute loss
        val_loss_sum +=
            cross_entropy_batch(y_batch, net.layers.back().A) * Scalar(n);

        // compute correct preds
        for (size_t i = 0; i < n; ++i) {
          const Scalar *A_row = net.layers.back().A.row_ptr(i);
          int pred = static_cast<int>(
              std::distance(A_row, std::max_element(A_row, A_row + n_class)));
          if (pred == y_batch[i]) {
            ++val_correct;
          }
        }
      }
      Scalar val_loss = val_loss_sum / Scalar(n_val);
      Scalar val_acc = Scalar(val_correct) / Scalar(n_val);
      std::cout << "Epoch " << epoch << ", val loss: " << val_loss
                << ", val acc: " << val_acc << "\n";
    }

    // run inference on all train + test samples and write to .csv
    if (do_train_set_predictions)
      pred_all("train", net, X_train, X_batch, hp.B_max);
    if (do_test_set_predictions)
      pred_all("test", net, X_test, X_batch, hp.B_max);
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }

  return 0;
}
