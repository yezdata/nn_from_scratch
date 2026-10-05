#pragma once
#include <cassert>
#include <cstddef>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

template <typename T> class Matrix {
private:
  size_t rows_, cols_;
  std::vector<T> data_;

  template <typename Op> Matrix &apply_unary_(Op op) {
    const size_t total = size();
    for (size_t i = 0; i < total; ++i) {
      data_[i] = op(data_[i]);
    }
    return *this;
  }

  template <typename Op> Matrix &apply_binary_(Op op, const Matrix &rhs) {
    assert(rows_ == rhs.rows_ && cols_ == rhs.cols_ && "Dimensions mismatch");
    const size_t total = size();
    for (size_t i = 0; i < total; ++i) {
      data_[i] = op(data_[i], rhs.data_[i]);
    }
    return *this;
  }

public:
  Matrix(size_t r, size_t c) : rows_(r), cols_(c), data_(r * c, T{}) {};

  // getters for invariants
  size_t rows() const { return rows_; }
  size_t cols() const { return cols_; }
  T *data() { return data_.data(); }
  const T *data() const { return data_.data(); }
  size_t size() const { return data_.size(); }

  // 2D access
  T &operator()(size_t r, size_t c) {
    assert(r < rows_ && c < cols_ && "Matrix index out of bounds");
    return data_[r * cols_ + c];
  }

  const T &operator()(size_t r, size_t c) const {
    assert(r < rows_ && c < cols_ && "Matrix index out of bounds");
    return data_[r * cols_ + c];
  }

  void set_zero() { std::fill(data_.begin(), data_.end(), T(0)); }

  void set_random_normal(std::mt19937 &rng, T mean, T stddev) {
    std::normal_distribution<T> dist(mean, stddev);
    const size_t total = data_.size();
    for (size_t i = 0; i < total; ++i) {
      data_[i] = dist(rng);
    }
  }

  // inplace addition
  Matrix &operator+=(const Matrix &rhs) {
    return apply_binary_(std::plus<T>{}, rhs);
  }
  // classic addition
  Matrix operator+(const Matrix &rhs) const { return Matrix(*this) += rhs; }

  Matrix &operator-=(const Matrix &rhs) {
    return apply_binary_(std::minus<T>{}, rhs);
  }
  Matrix operator-(const Matrix &rhs) const { return Matrix(*this) -= rhs; }

  // scalar multiplication
  Matrix &operator*=(T rhs) {
    return apply_unary_([rhs](T x) { return x * rhs; });
  }
  Matrix operator*(T rhs) const { return Matrix(*this) *= rhs; }

  Matrix &operator/=(T rhs) {
    assert(rhs != T(0) && !std::isnan(rhs) && "Invalid scalar division");
    T inv = T(1) / rhs;
    return apply_unary_([inv](T x) { return x * inv; });
  }
  Matrix operator/(T rhs) const { return Matrix(*this) /= rhs; }
};

// Matrix multiplication
template <typename T>
inline void matmul(const Matrix<T> &A, const Matrix<T> &B, Matrix<T> &C,
                   bool accumulate = false) {
  const size_t a_rows = A.rows();
  const size_t a_cols = A.cols();
  const size_t b_cols = B.cols();

  if (a_cols != B.rows() || C.rows() != a_rows || C.cols() != b_cols) {
    throw std::invalid_argument(
        "Matrix Multiplication: inner dimensions do not match");
  }

  if (!accumulate)
    C.set_zero();

  const T *a_ptr = A.data();
  const T *b_ptr = B.data();
  T *c_ptr = C.data();

  for (size_t i = 0; i < a_rows; ++i) {
    // ptrs -> start of current row for A and C
    const T *a_row = a_ptr + i * a_cols;
    T *c_row = c_ptr + i * b_cols;

    for (size_t k = 0; k < a_cols; ++k) {
      T a_val = a_row[k];
      const T *b_row = b_ptr + k * b_cols;

      for (size_t j = 0; j < b_cols; ++j) {
        c_row[j] += a_val * b_row[j];
      }
    }
  }
}

template <typename T>
std::ostream &operator<<(std::ostream &os, const Matrix<T> &M) {
  size_t m_rows = M.rows();
  size_t m_cols = M.cols();

  os << "Matrix(" << m_rows << "x" << m_cols << ") [\n";
  for (size_t r = 0; r < m_rows; ++r) {
    os << "  [";
    for (size_t c = 0; c < m_cols; ++c) {
      os << M(r, c);
      if (c + 1 < m_cols) {
        os << ", ";
      }
    }
    os << "],\n";
  }
  os << "]";
  return os;
}
