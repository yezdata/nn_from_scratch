#pragma once
#include "matrix.h"
#include <algorithm>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// scale by the training maximum: dynamic MaxScaler
inline void max_scaler(Matrix &X_train, Matrix &X_test) {
  Scalar X_max =
      *std::max_element(X_train.data(), X_train.data() + X_train.size());
  X_train /= X_max;
  X_test /= X_max;
}

/// loads a CSV of non-negative integers into a matrix
inline Matrix load_csv(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("load_csv: cannot open " + path);
  }

  std::vector<Scalar> values;
  size_t rows = 0;
  size_t cols = 0;
  std::string line;

  while (std::getline(in, line)) {
    if (line.empty())
      continue;

    // manual parsing
    size_t count = 0;
    int value = 0;
    for (char ch : line) {
      if (ch >= '0' && ch <= '9') {
        value = value * 10 + (ch - '0');
      } else if (ch == ',') {
        values.push_back(Scalar(value));
        value = 0;
        ++count;
      }
    }
    values.push_back(Scalar(value));
    ++count;

    if (rows == 0)
      cols = count;
    else if (count != cols)
      throw std::runtime_error("load_csv: inconsistent row length in " + path);
    ++rows;
  }

  return Matrix(rows, cols, std::move(values));
}

inline std::vector<int> load_labels(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("load_labels: cannot open " + path);
  }

  std::vector<int> labels;
  int y;
  while (in >> y) {
    labels.push_back(y);
  }
  return labels;
}

/// max label value + 1 = number of classes
/// labels: 0 -> n_class - 1
inline size_t count_classes(const std::vector<int> &labels) {
  return size_t(*std::max_element(labels.begin(), labels.end())) + 1;
}

inline void write_predictions(const std::string &path,
                              const std::vector<int> &predictions) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("write_predictions: cannot open " + path);
  }
  for (int p : predictions) {
    out << p << '\n';
  }
}
