#pragma once
#include "matrix.h"
#include "nn_func.h"
#include <algorithm>
#include <cstddef>

/// broadcasting of bias: copies the bias row vector b to every row of Z
inline void broadcast_rows(const Matrix &b, Matrix &Z) {
  if (b.rows() != 1 || b.cols() != Z.cols()) {
    throw std::invalid_argument("broadcast_rows: dimensions mismatch " +
                                b.shape() + " -> " + Z.shape());
  }

  const Scalar *b_row = b.row_ptr(0);
  for (size_t r = 0; r < Z.rows(); ++r) {
    std::copy(b_row, b_row + Z.cols(), Z.row_ptr(r));
  }
}

struct DenseLayer {
  const Matrix *X_in = nullptr;
  Matrix W;
  Matrix b;
  Matrix Z;
  Matrix A;
  Matrix dW;
  Matrix db;
  Matrix dX;
  Matrix dZ;
  // SGD momentum velocity weights buffers
  Matrix vW;
  Matrix vb;
  bool is_last = false;
  bool is_first = false;

  /// Construct a dense layer with dimensions and initialize weights
  DenseLayer(size_t D_in, size_t D_out, size_t B_max, bool is_last,
             bool is_first, std::mt19937 &rng)
      : W(D_in, D_out), b(1, D_out), Z(B_max, D_out), A(B_max, D_out),
        dW(D_in, D_out), db(1, D_out),
        dX(is_first ? 0 : B_max, is_first ? 0 : D_in), dZ(B_max, D_out),
        vW(D_in, D_out), vb(1, D_out), is_last(is_last), is_first(is_first) {

    // He for ReLU, Xavier for output layer (softmax)
    Scalar stddev = std::sqrt((is_last ? Scalar(1) : Scalar(2)) / Scalar(D_in));
    W.set_random_normal(rng, Scalar(0), stddev);
  }

  void set_batch_rows(size_t n) {
    Z.set_rows(n);
    A.set_rows(n);
    dZ.set_rows(n);
    if (!is_first) {
      dX.set_rows(n);
    }
  }

  void forward(const Matrix &X) {
    X_in = &X;

    broadcast_rows(b, Z);
    // accumulate: Z already stores bias
    matmul(X, W, Z, true); // Z = b + X * W
    if (!is_last)
      relu_forward(Z, A);
    else
      softmax(Z, A);
  }

  /// accumulate = false in matmul: zero_grad after batch optim. update
  /// dZ = pdif L / pdif Z
  /// for first layer skip dX
  void backward_params() {
    // dW = Xt * dZ
    matmul_at_b(*X_in, dZ, dW);

    // db = Sum_rows dZ
    db.set_zero(); // zero_grad
    Scalar *db_row = db.row_ptr(0);

    for (size_t i = 0; i < dZ.rows(); ++i) {
      const Scalar *dZ_row = dZ.row_ptr(i);

      for (size_t j = 0; j < dZ.cols(); ++j) {
        db_row[j] += dZ_row[j];
      }
    }

    // dX = dZ * Wt
    if (!is_first) {
      matmul_a_bt(dZ, W, dX);
    }
  }

  void backward_last(const std::vector<int> &y_true) {
    softmax_ce_backward(A, dZ, y_true);
    backward_params();
  }

  void backward_hidden(const Matrix &dA) {
    relu_backward(dA, Z, dZ);
    backward_params();
  }
};
