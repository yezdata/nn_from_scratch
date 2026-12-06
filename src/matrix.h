#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// single place to switch numeric precision of the whole network
using Scalar = float;

/// dense row-major matrix stored in one contiguous buffer
class Matrix {
private:
  size_t rows_, cols_;
  std::vector<Scalar> data_;

public:
  Matrix(size_t r, size_t c) : rows_(r), cols_(c), data_(r * c, Scalar(0)) {}

  /// construct a matrix from a vector of data
  Matrix(size_t r, size_t c, std::vector<Scalar> &&data)
      : rows_(r), cols_(c), data_(std::move(data)) {
    if (data_.size() != r * c) {
      throw std::invalid_argument("Matrix: data size does not match " +
                                  shape());
    }
  }

  // getters for invariants
  size_t rows() const { return rows_; }
  size_t cols() const { return cols_; }
  Scalar *data() { return data_.data(); }
  const Scalar *data() const { return data_.data(); }
  size_t size() const { return data_.size(); }

  /// pretty print a matrix shape as "rows x cols"
  std::string shape() const {
    return std::to_string(rows_) + "x" + std::to_string(cols_);
  }

  void set_rows(size_t r) {
    rows_ = r;
    // keeps capacity, so resizing back to B_max does not reallocate
    data_.resize(r * cols_);
  }

  // pointer offsets
  Scalar *row_ptr(size_t r) {
    assert(r < rows_ && "Row index out of bounds");
    return data_.data() + r * cols_;
  }

  const Scalar *row_ptr(size_t r) const {
    assert(r < rows_ && "Row index out of bounds");
    return data_.data() + r * cols_;
  }

  // 2D access
  Scalar &operator()(size_t r, size_t c) {
    assert(r < rows_ && c < cols_ && "Matrix index out of bounds");
    return data_[r * cols_ + c];
  }

  const Scalar &operator()(size_t r, size_t c) const {
    assert(r < rows_ && c < cols_ && "Matrix index out of bounds");
    return data_[r * cols_ + c];
  }

  void set_zero() { std::fill(data_.begin(), data_.end(), Scalar(0)); }

  void set_random_normal(std::mt19937 &rng, Scalar mean, Scalar stddev) {
    std::normal_distribution<Scalar> dist(mean, stddev);
    for (size_t i = 0; i < data_.size(); ++i) {
      data_[i] = dist(rng);
    }
  }

  // only in-place operators

  Matrix &operator+=(const Matrix &rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
      throw std::invalid_argument("Matrix Addition: dimensions mismatch " +
                                  shape() + " vs " + rhs.shape());
    }
    for (size_t i = 0; i < data_.size(); ++i) {
      data_[i] += rhs.data_[i];
    }
    return *this;
  }

  Matrix &operator-=(const Matrix &rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
      throw std::invalid_argument("Matrix Subtraction: dimensions mismatch " +
                                  shape() + " vs " + rhs.shape());
    }
    for (size_t i = 0; i < data_.size(); ++i) {
      data_[i] -= rhs.data_[i];
    }
    return *this;
  }

  Matrix &operator*=(Scalar s) {
    for (size_t i = 0; i < data_.size(); ++i) {
      data_[i] *= s;
    }
    return *this;
  }

  Matrix &operator/=(Scalar s) {
    if (s == Scalar(0) || std::isnan(s)) {
      throw std::invalid_argument(
          "Scalar Division: scalar must be non-zero and not NaN, got " +
          std::to_string(s));
    }
    return *this *= Scalar(1) / s;
  }
};

/// C = A * B (or C += A * B when accumulate is true)
inline void matmul(const Matrix &A, const Matrix &B, Matrix &C,
                   bool accumulate = false) {
  const size_t a_rows = A.rows();
  const size_t a_cols = A.cols();
  const size_t b_cols = B.cols();

  if (a_cols != B.rows() || C.rows() != a_rows || C.cols() != b_cols) {
    throw std::invalid_argument("Matrix Multiplication: dimensions mismatch " +
                                A.shape() + " * " + B.shape() + " -> " +
                                C.shape());
  }

  if (!accumulate)
    C.set_zero();

  // i-k-j order: the innermost loop walks rows of B and C contiguously
  for (size_t i = 0; i < a_rows; ++i) {
    // ptrs -> start of current row for A and C
    const Scalar *a_row = A.row_ptr(i);
    Scalar *c_row = C.row_ptr(i);

    for (size_t k = 0; k < a_cols; ++k) {
      Scalar a_val = a_row[k];
      const Scalar *b_row = B.row_ptr(k);

      for (size_t j = 0; j < b_cols; ++j) {
        c_row[j] += a_val * b_row[j];
      }
    }
  }
}

inline void matmul_at_b(const Matrix &A, const Matrix &B, Matrix &C,
                        bool accumulate = false) {
  const size_t a_rows = A.rows();
  const size_t a_cols = A.cols();
  const size_t b_cols = B.cols();
  if (a_rows != B.rows() || C.rows() != a_cols || C.cols() != b_cols) {
    throw std::invalid_argument(
        "Matrix Multiplication At * B: dimensions mismatch " + A.shape() +
        " * " + B.shape() + " -> " + C.shape());
  }

  if (!accumulate)
    C.set_zero();

  for (size_t i = 0; i < a_rows; ++i) {
    const Scalar *a_row = A.row_ptr(i);
    const Scalar *b_row = B.row_ptr(i);

    for (size_t k = 0; k < a_cols; ++k) {
      Scalar *c_row = C.row_ptr(k);
      Scalar a_val = a_row[k];

      for (size_t j = 0; j < b_cols; ++j) {
        c_row[j] += a_val * b_row[j];
      }
    }
  }
}

inline void matmul_a_bt(const Matrix &A, const Matrix &B, Matrix &C,
                        bool accumulate = false) {
  const size_t a_rows = A.rows();
  const size_t a_cols = A.cols();
  const size_t b_cols = B.cols();

  if (a_cols != b_cols || C.rows() != a_rows || C.cols() != B.rows()) {
    throw std::invalid_argument(
        "Matrix Multiplication A* Bt: dimensions mismatch " + A.shape() +
        " * " + B.shape() + " -> " + C.shape());
  }

  if (!accumulate)
    C.set_zero();

  for (size_t i = 0; i < a_rows; ++i) {
    const Scalar *a_row = A.row_ptr(i);
    Scalar *c_row = C.row_ptr(i);

    for (size_t k = 0; k < B.rows(); ++k) {
      const Scalar *b_row = B.row_ptr(k);
      // dot product of rows
      Scalar sum = 0;

      for (size_t j = 0; j < b_cols; ++j) {
        sum += a_row[j] * b_row[j];
      }
      c_row[k] = accumulate ? c_row[k] + sum : sum;
    }
  }
}

/// pretty print a matrix to an output stream
inline std::ostream &operator<<(std::ostream &os, const Matrix &M) {
  os << "Matrix(" << M.rows() << "x" << M.cols() << ") [\n";
  for (size_t r = 0; r < M.rows(); ++r) {
    const Scalar *row = M.row_ptr(r);
    os << "  [";
    for (size_t c = 0; c < M.cols(); ++c) {
      os << row[c];
      if (c + 1 < M.cols()) {
        os << ", ";
      }
    }
    os << "],\n";
  }
  os << "]";
  return os;
}
