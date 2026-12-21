#pragma once
#include "production_keeper.h"
#include "native_pcs.h"
#include "frame/files.h"
namespace flashcpu {
// Standalone public MLE statement using the production table and policy's
// one-time LIN parameters. This does not pretend to be an inference proof file.
struct ProductionPcs {
  TableTest table_test;
  Codes codes;
  LinSized sized;
  LinBindingShape binding;
  Digest configuration{};
  Planned first, shared, second;
  hf::HfTableParams table;
  ProductionPcs(const Parameters &policy, u64 matrix_rows, Digest configuration_digest,
                bool one_time = true)
      : table_test(one_time ? TableTest::ONE_TIME : TableTest::LATER),
        configuration(configuration_digest) {
    if (!one_time && policy.slots != 1)
      throw std::runtime_error("standalone public-MLE later opening requires policy slots=1");
    const auto derived = sized_table(policy, matrix_rows);
    if (!derived.refused.empty())
      throw std::runtime_error(derived.refused);
    codes = one_time ? derived.key_codes : derived.proof_codes;
    sized = one_time ? derived.once : derived.batch;
    const auto &setting = derived.d.set;
    binding.log_leaves = 0;
    binding.salt_bytes = setting.salt_bytes;
    table.lk = policy.block_log;
    table.b = policy.table_rows_log;
    table.m0 = matrix_rows;
    table.ln = policy.table_log_n;
    table.i0 = policy.table_data;
    table.nm = policy.table_random;
    table.answers = policy.answers;
    std::copy(configuration.w, configuration.w + 8, table.configuration);
    auto fault = table.table_lines_first();
    if (!fault.empty())
      throw std::runtime_error(fault);
    fault = table.table_derive();
    if (!fault.empty())
      throw std::runtime_error(fault);
    BLK_REQUIRE(hf::hf_lin_fits(table, sized.S), "production table and LIN policy mismatch");
    Plan first_plan(setting), shared_plan(setting), second_plan(setting);
    first_plan.begin_scope(one_time ? Scope::ONCE : Scope::REQUEST);
    shared_plan.begin_scope(one_time ? Scope::ONCE : Scope::SHARED);
    second_plan.begin_scope(one_time ? Scope::ONCE : Scope::REQUEST);
    plan_chain_start(first_plan, "first", true);
    plan_send(first_plan, "input masks",
              {SampleSize{Send::cube(codes, sized.input.shape).bits, {sized.own.stages[0].g}}},
              (unsigned)tree_sizes(codes, {sized.input}).size());
    lin_plan_first(first_plan, codes, sized);
    plan_seal(first_plan, "first");
    TreeSize tree;
    tree.name = "table";
    tree.log_n = table.ln;
    tree.leaf_bytes = u64(setting.f_bytes) << table.b;
    plan_chain_start(shared_plan, "shared", false);
    lin_plan_shared(shared_plan, codes, sized, tree);
    plan_seal(shared_plan, "shared");
    plan_chain_start(second_plan, "second", true);
    lin_plan_second(second_plan, codes, sized, tree_sizes(codes, {sized.input}));
    first = first_plan.finish();
    shared = shared_plan.finish();
    second = second_plan.finish();
    for (auto plan : {first, shared, second})
      if (!plan->holds() || !plan->names_of_the_format())
        throw std::runtime_error(plan->why_not());
  }
};
} // namespace flashcpu
