#pragma once
#include "matrix.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

inline Scalar cross_entropy_batch(const std::vector<int> &y_true,
                                  const Matrix &A) {
  const Scalar eps = Scalar(1e-7);

  size_t n_batch = A.rows();
  Scalar loss = 0;
  for (size_t i = 0; i < n_batch; ++i) {
    loss += std::log(A(i, y_true[i]) + eps);
  }

  return -loss / n_batch;
}

inline void softmax(const Matrix &Z, Matrix &A) {
  if (Z.rows() != A.rows() || Z.cols() != A.cols()) {
    throw std::invalid_argument("softmax: dimensions mismatch " + Z.shape() +
                                " vs " + A.shape());
  }

  size_t n_class = Z.cols();

  for (size_t i = 0; i < Z.rows(); ++i) {
    const Scalar *Z_row = Z.row_ptr(i);
    Scalar *A_row = A.row_ptr(i);

    Scalar z_max = Z_row[0];
    for (size_t c = 0; c < n_class; ++c) {
      z_max = std::max(z_max, Z_row[c]);
    }

    Scalar class_sum = 0;
    for (size_t c = 0; c < n_class; ++c) {
      Scalar c_val = std::exp(Z_row[c] - z_max);
      A_row[c] = c_val;
      class_sum += c_val;
    }

    for (size_t c = 0; c < n_class; ++c) {
      A_row[c] /= class_sum;
    }
  }
}

/// Softmax + cross_entropy dZ = (P - Y) / n_batch
inline void softmax_ce_backward(const Matrix &A, Matrix &dZ,
                                const std::vector<int> &y_true) {
  size_t n_batch = A.rows();

  for (size_t i = 0; i < n_batch; ++i) {
    const Scalar *P_row = A.row_ptr(i);
    Scalar *dZ_row = dZ.row_ptr(i);
    std::copy(P_row, P_row + A.cols(), dZ_row);

    dZ_row[y_true[i]] = P_row[y_true[i]] - Scalar(1);
  }
  dZ /= Scalar(n_batch);
}

inline void relu_forward(const Matrix &Z, Matrix &A) {
  if (Z.rows() != A.rows() || Z.cols() != A.cols()) {
    throw std::invalid_argument("relu_forward: dimensions mismatch " +
                                Z.shape() + " vs " + A.shape());
  }

  const Scalar *z_ptr = Z.data();
  Scalar *a_ptr = A.data();

  for (size_t i = 0; i < Z.size(); ++i) {
    a_ptr[i] = std::max(z_ptr[i], Scalar(0));
  }
}

/// ReLU: dZ = dA ⊙ [Z > 0]
inline void relu_backward(const Matrix &dA, const Matrix &Z, Matrix &dZ) {
  const Scalar *dA_ptr = dA.data();
  const Scalar *Z_ptr = Z.data();
  Scalar *dZ_ptr = dZ.data();

  for (size_t i = 0; i < dA.size(); ++i) {
    dZ_ptr[i] = Z_ptr[i] > 0 ? dA_ptr[i] : Scalar(0);
  }
}
