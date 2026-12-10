#pragma once

#include <cuda_runtime_api.h>

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/detail/blockwise_scale_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>

// Grouped E4M3 products with 1x128 activation and 128x128 weight scales, as
// block-quantized FP8 releases store routed experts. Every group reads its
// rows from device-resident counts and offsets, so prefill never syncs.
namespace mircuda::variable_grouped_fp8 {
using namespace cute;

using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using Element = cutlass::float_e4m3_t;
using Output = cutlass::bfloat16_t;
using Accumulator = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;
constexpr int AlignmentA = 16;
constexpr int AlignmentB = 16;
constexpr int AlignmentD = 8;
constexpr int ScaleBlock = 128;

// K-major scales on both sides: activation scales are `[rows, K / 128]` and
// weight scales `[N / 128, K / 128]`, both row-major, as the checkpoint and
// the per-row quantizer lay them out.
using ScaleConfig = cutlass::detail::Sm120BlockwiseScaleConfig<
    1, ScaleBlock, ScaleBlock, UMMA::Major::K, UMMA::Major::K>;
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

using Tile = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _1, _1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, Accumulator, Accumulator,
    void, LayoutD*, AlignmentD, Output, LayoutD*, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,
    Element, cute::tuple<LayoutA*, LayoutSFA*>, AlignmentA,
    Element, cute::tuple<LayoutB*, LayoutSFB*>, AlignmentB,
    Accumulator, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::KernelScheduleSm120Blockwise>::CollectiveOp;
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using StrideA = typename GemmKernel::InternalStrideA;
using StrideB = typename GemmKernel::InternalStrideB;
using StrideD = typename GemmKernel::InternalStrideD;
using Shape3 = typename ProblemShape::UnderlyingProblemShape;

struct Plan {
  int groups;
  int max_rows;
  int n;
  int k;
  int device_id;
  int sm_count;
  cudaStream_t stream;
  Shape3* problems;
  const Element** a_ptrs;
  const Element** b_ptrs;
  const Accumulator** sfa_ptrs;
  const Accumulator** sfb_ptrs;
  Output** d_ptrs;
  StrideA* stride_a;
  StrideB* stride_b;
  StrideD* stride_d;
  LayoutSFA* layout_sfa;
  LayoutSFB* layout_sfb;
  Gemm* gemm;
  void* workspace;
  size_t workspace_bytes;
};
}  // namespace mircuda::variable_grouped_fp8

extern "C" {
int mircuda_variable_grouped_fp8_create(
    int groups, int max_rows, int n, int k, void* stream, void** output);
int mircuda_variable_grouped_fp8_execute(
    void* plan, void* stream, const void* input, const float* input_scales,
    const void* weights, const float* weight_scales, const unsigned int* rows,
    const unsigned int* offsets, void* output);
void mircuda_variable_grouped_fp8_destroy(void* plan);
}
