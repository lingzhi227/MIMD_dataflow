#include "spatial.hpp"

// Residual of a linear system: r = b - A x.
void design() {
  auto a = spatial::input<4,4>("a");
  auto x = spatial::input<4,1>("x");
  auto b = spatial::input<4,1>("b");
  auto ax = spatial::matmul(a, x);
  auto minus_ax = spatial::map(ax, [](float v) { return -v; });
  auto r = spatial::add(b, minus_ax);
  spatial::output("r", r);
}
