#include "variable_grouped_fp8_sm120.cuh"

#include <new>

namespace mircuda::variable_grouped_fp8 {

template <typename T>
int allocate(Plan* plan, T** pointer, size_t count) {
  return static_cast<int>(
      cudaMallocAsync(pointer, count * sizeof(T), plan->stream));
}

template <typename T>
void release(Plan* plan, T* pointer) {
  if (pointer != nullptr) {
    cudaFreeAsync(const_cast<void*>(static_cast<const void*>(pointer)),
                  plan->stream);
  }
}

__global__ void setup(
    Plan plan, const Element* input, const Accumulator* input_scales,
    const Element* weights, const Accumulator* weight_scales,
    const unsigned int* rows, const unsigned int* offsets, Output* output) {
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  if (group >= plan.groups) return;
  const int m = min(static_cast<int>(rows[group]), plan.max_rows);
  const size_t offset = offsets[group];
  const size_t n = plan.n;
  const size_t k = plan.k;
  const size_t k_blocks = k / ScaleBlock;
  plan.problems[group] = {m, plan.n, plan.k};
  plan.a_ptrs[group] = input + offset * k;
  plan.b_ptrs[group] = weights + group * n * k;
  plan.sfa_ptrs[group] = input_scales + offset * k_blocks;
  plan.sfb_ptrs[group] = weight_scales + group * (n / ScaleBlock) * k_blocks;
  plan.d_ptrs[group] = output + offset * n;
  plan.stride_a[group] =
      cutlass::make_cute_packed_stride(StrideA{}, make_shape(m, plan.k, 1));
  plan.stride_b[group] = cutlass::make_cute_packed_stride(
      StrideB{}, make_shape(plan.n, plan.k, 1));
  plan.stride_d[group] =
      cutlass::make_cute_packed_stride(StrideD{}, make_shape(m, plan.n, 1));
  plan.layout_sfa[group] =
      ScaleConfig::tile_atom_to_shape_SFA(make_shape(m, plan.n, plan.k, 1));
  plan.layout_sfb[group] =
      ScaleConfig::tile_atom_to_shape_SFB(make_shape(m, plan.n, plan.k, 1));
}

typename Gemm::Arguments arguments(const Plan* plan) {
  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = plan->device_id;
  hw_info.sm_count = plan->sm_count;
  typename Gemm::Arguments args;
  decltype(args.epilogue.thread) fusion;
  fusion.alpha = 1.0f;
  fusion.beta = 0.0f;
  fusion.alpha_ptr = nullptr;
  fusion.beta_ptr = nullptr;
  fusion.alpha_ptr_array = nullptr;
  fusion.beta_ptr_array = nullptr;
  fusion.dAlpha = {_0{}, _0{}, 0};
  fusion.dBeta = {_0{}, _0{}, 0};
  typename GemmKernel::TileSchedulerArguments scheduler;
  args = {cutlass::gemm::GemmUniversalMode::kGrouped,
          {plan->groups, plan->problems, nullptr},
          {plan->a_ptrs, plan->stride_a, plan->b_ptrs, plan->stride_b,
           plan->sfa_ptrs, plan->layout_sfa, plan->sfb_ptrs, plan->layout_sfb},
          {fusion, nullptr, plan->stride_d, plan->d_ptrs, plan->stride_d},
          hw_info,
          scheduler};
  return args;
}

int allocate_plan(Plan* plan) {
  const size_t groups = static_cast<size_t>(plan->groups);
  int status = allocate(plan, &plan->problems, groups);
  if (status == 0) status = allocate(plan, &plan->a_ptrs, groups);
  if (status == 0) status = allocate(plan, &plan->b_ptrs, groups);
  if (status == 0) status = allocate(plan, &plan->sfa_ptrs, groups);
  if (status == 0) status = allocate(plan, &plan->sfb_ptrs, groups);
  if (status == 0) status = allocate(plan, &plan->d_ptrs, groups);
  if (status == 0) status = allocate(plan, &plan->stride_a, groups);
  if (status == 0) status = allocate(plan, &plan->stride_b, groups);
  if (status == 0) status = allocate(plan, &plan->stride_d, groups);
  if (status == 0) status = allocate(plan, &plan->layout_sfa, groups);
  if (status == 0) status = allocate(plan, &plan->layout_sfb, groups);
  if (status != 0) return status;
  auto args = arguments(plan);
  const auto implementation = Gemm::can_implement(args);
  if (implementation != cutlass::Status::kSuccess) {
    return 100 + static_cast<int>(implementation);
  }
  plan->workspace_bytes = Gemm::get_workspace_size(args);
  if (plan->workspace_bytes > 0) {
    status = allocate(plan, reinterpret_cast<unsigned char**>(&plan->workspace),
                      plan->workspace_bytes);
    if (status != 0) return status;
  }
  plan->gemm = new (std::nothrow) Gemm{};
  return plan->gemm == nullptr ? -2 : 0;
}

void release_plan(Plan* plan) {
  release(plan, plan->problems);
  release(plan, plan->a_ptrs);
  release(plan, plan->b_ptrs);
  release(plan, plan->sfa_ptrs);
  release(plan, plan->sfb_ptrs);
  release(plan, plan->d_ptrs);
  release(plan, plan->stride_a);
  release(plan, plan->stride_b);
  release(plan, plan->stride_d);
  release(plan, plan->layout_sfa);
  release(plan, plan->layout_sfb);
  release(plan, plan->workspace);
  delete plan->gemm;
}

}  // namespace mircuda::variable_grouped_fp8

extern "C" int mircuda_variable_grouped_fp8_create(
    int groups, int max_rows, int n, int k, void* stream, void** output) {
  using namespace mircuda::variable_grouped_fp8;
  if (groups <= 0 || max_rows <= 0 || n <= 0 || k <= 0 ||
      n % ScaleBlock != 0 || k % ScaleBlock != 0 || stream == nullptr ||
      output == nullptr) {
    return -1;
  }
  auto* plan = new (std::nothrow) Plan{};
  if (plan == nullptr) return -2;
  plan->groups = groups;
  plan->max_rows = max_rows;
  plan->n = n;
  plan->k = k;
  plan->stream = static_cast<cudaStream_t>(stream);
  int status = static_cast<int>(cudaGetDevice(&plan->device_id));
  if (status == 0) {
    status = static_cast<int>(cudaDeviceGetAttribute(
        &plan->sm_count, cudaDevAttrMultiProcessorCount, plan->device_id));
  }
  if (status == 0) status = allocate_plan(plan);
  if (status != 0) {
    release_plan(plan);
    delete plan;
    return status;
  }
  *output = plan;
  return 0;
}

extern "C" int mircuda_variable_grouped_fp8_execute(
    void* raw, void* stream, const void* input, const float* input_scales,
    const void* weights, const float* weight_scales, const unsigned int* rows,
    const unsigned int* offsets, void* output) {
  using namespace mircuda::variable_grouped_fp8;
  if (raw == nullptr || stream == nullptr || input == nullptr ||
      input_scales == nullptr || weights == nullptr ||
      weight_scales == nullptr || rows == nullptr || offsets == nullptr ||
      output == nullptr) {
    return -1;
  }
  auto* plan = static_cast<Plan*>(raw);
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (cuda_stream != plan->stream) return -1;
  constexpr int threads = 128;
  const int blocks = (plan->groups + threads - 1) / threads;
  setup<<<blocks, threads, 0, cuda_stream>>>(
      *plan, static_cast<const Element*>(input), input_scales,
      static_cast<const Element*>(weights), weight_scales, rows, offsets,
      static_cast<Output*>(output));
  int status = static_cast<int>(cudaPeekAtLastError());
  if (status != 0) return status;
  auto result = plan->gemm->initialize(arguments(plan), plan->workspace,
                                       cuda_stream);
  if (result != cutlass::Status::kSuccess) {
    return 200 + static_cast<int>(result);
  }
  result = plan->gemm->run(cuda_stream);
  if (result != cutlass::Status::kSuccess) {
    return 300 + static_cast<int>(result);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

extern "C" void mircuda_variable_grouped_fp8_destroy(void* raw) {
  auto* plan = static_cast<mircuda::variable_grouped_fp8::Plan*>(raw);
  if (plan == nullptr) return;
  mircuda::variable_grouped_fp8::release_plan(plan);
  delete plan;
}
