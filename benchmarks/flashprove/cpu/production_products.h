#pragma once
#include "production_table.h"
#include "iop/member.h"
#include "engine/sumcheck_cpu.h"
namespace flashcpu {
// CPU matrix products for the production WF/BATT/LIN interfaces. Matrix entries
// are supplied on demand; no matrix-sized field-element array is constructed.
class ProductionProducts : public MemberHeavy {
public:
  using Cell = std::function<F(u64, u64)>;
  ProductionProducts(const LinShape &shape, Cell cell, unsigned threads)
      : shape_(shape), cell_(std::move(cell)), threads_(threads) {}
  ~ProductionProducts() { clear(); }
  void begin(const std::vector<std::vector<Tensor>> &forms) override {
    clear();
    for (const auto &form : forms) {
      std::vector<E> weights(size_t(1) << shape_.k_row(), E::zero());
      for (const auto &tensor : form)
        tensor.add_to(weights.data());
      std::vector<E> values(size_t(1) << shape_.k_col(), E::zero());
#pragma omp parallel for num_threads(threads_) schedule(static)
      for (u64 column = 0; column < values.size(); ++column)
        for (u64 row = 0; row < shape_.matrix_rows; ++row)
          values[column] += weights[row] * cell_(row, column);
      values_.push_back(std::move(values));
    }
  }
  std::unique_ptr<SumcheckProver<E>> sumcheck(const Summand<E> &summand,
                                              const std::vector<Weight<E>> &vars,
                                              const std::vector<E> &,
                                              const std::vector<std::vector<E>> &) override {
    return std::make_unique<SumcheckCpu<E>>(summand, vars, values_);
  }
  std::vector<E> combine(const std::vector<E> &coefficients) override {
    BLK_REQUIRE(coefficients.size() == values_.size(), "member combination size");
    std::vector<E> output(size_t(1) << shape_.k_col(), E::zero());
#pragma omp parallel for num_threads(threads_) schedule(static)
    for (size_t column = 0; column < output.size(); ++column)
      for (size_t form = 0; form < values_.size(); ++form)
        output[column] += coefficients[form] * values_[form][column];
    clear();
    return output;
  }

private:
  void clear() {
    for (auto &value : values_)
      explicit_bzero(value.data(), value.size() * sizeof(E));
    values_.clear();
  }
  LinShape shape_;
  Cell cell_;
  unsigned threads_;
  std::vector<std::vector<E>> values_;
};
} // namespace flashcpu
