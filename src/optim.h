#pragma once
#include "matrix.h"
#include <cstddef>

/// universal params step
inline void sgd_momentum_step(Matrix &param, const Matrix &grad,
                              Matrix &velocity, Scalar lr, Scalar momentum,
                              Scalar weight_decay) {
  Scalar *p = param.data();
  const Scalar *g = grad.data();
  Scalar *v = velocity.data();

  for (size_t i = 0; i < param.size(); ++i) {
    v[i] = momentum * v[i] - lr * (g[i] + p[i] * weight_decay);
    p[i] += v[i];
  }
}
