#include <cmath>
#include <cstdint>

#include <cuda_runtime_api.h>
#include <cutlass/numeric_types.h>

#include "flash.h"

namespace mircuda::flash_attn2 {

template <int HeadDim>
int launch_typed(
    const void* query, const void* key_pages, const void* value_pages,
    void* output, const int* query_starts, const int* token_counts,
    const int* context_starts, const int* block_table, float* softmax_lse,
    float* output_accum, float* softmax_lse_accum, int num_splits,
    int total_query_tokens,
    int max_query_tokens, int max_context_tokens, int batch_size,
    int max_blocks, int page_block_size, int query_heads, int kv_heads,
    int window_size_left, bool causal, float scale, cudaStream_t stream) {
  const bool is_decode = max_query_tokens == 1;
  const bool is_local = window_size_left >= 0;
  // Unmasked attention lets every query see every key, as decode does.
  const bool masked = causal && !is_decode;
  // Every sequence holds `max_query_tokens` queries, so query row `i` of
  // sequence `b` is packed row `b * max_query_tokens + i`. Packed GQA rows and
  // the split-KV merge both address queries this way instead of through
  // `query_starts`; a batch with shorter or empty sequences must not use them.
  const bool dense = static_cast<int64_t>(total_query_tokens) ==
                     static_cast<int64_t>(batch_size) * max_query_tokens;
  // Decode packs each GQA group's query heads into the row axis so the group
  // shares every K/V load. The packed rows are one query token, so a window
  // mask must place all of them at that token's position, not at their rows.
  const bool transpose_gqa = is_decode && dense && query_heads > kv_heads;
  const int query_groups = query_heads / kv_heads;
  const int effective_query_tokens = transpose_gqa ? query_groups : max_query_tokens;
  const int effective_query_heads = transpose_gqa ? kv_heads : query_heads;
  flash::Flash_fwd_params params{};
  params.q_ptr = const_cast<void*>(query);
  params.k_ptr = const_cast<void*>(key_pages);
  params.v_ptr = const_cast<void*>(value_pages);
  params.o_ptr = output;
  params.softmax_lse_ptr = softmax_lse;
  params.oaccum_ptr = output_accum;
  params.softmax_lseaccum_ptr = softmax_lse_accum;
  params.cu_seqlens_q = transpose_gqa ? nullptr : const_cast<int*>(query_starts);
  params.cu_seqlens_k = const_cast<int*>(context_starts);
  params.seqused_k = const_cast<int*>(token_counts);
  params.block_table = const_cast<int*>(block_table);
  params.q_row_stride = transpose_gqa ? HeadDim : query_heads * HeadDim;
  params.k_row_stride = kv_heads * HeadDim;
  params.v_row_stride = kv_heads * HeadDim;
  params.o_row_stride = params.q_row_stride;
  params.q_head_stride = transpose_gqa ? query_groups * HeadDim : HeadDim;
  params.k_head_stride = HeadDim;
  params.v_head_stride = HeadDim;
  params.o_head_stride = params.q_head_stride;
  // Varlen attention places rows through `query_starts`; the split-KV merge
  // and packed GQA rows use these dense batch strides instead.
  params.q_batch_stride =
      static_cast<int64_t>(max_query_tokens) * query_heads * HeadDim;
  params.o_batch_stride = params.q_batch_stride;
  params.k_batch_stride = page_block_size * params.k_row_stride;
  params.v_batch_stride = page_block_size * params.v_row_stride;
  params.block_table_batch_stride = max_blocks;
  params.page_block_size = page_block_size;
  params.b = batch_size;
  params.h = effective_query_heads;
  params.h_k = kv_heads;
  params.h_h_k_ratio = effective_query_heads / kv_heads;
  params.seqlen_q = effective_query_tokens;
  params.seqlen_k = max_context_tokens;
  params.seqlen_q_rounded = ((effective_query_tokens + 127) / 128) * 128;
  params.seqlen_k_rounded = ((max_context_tokens + 127) / 128) * 128;
  params.d = HeadDim;
  params.d_rounded = HeadDim;
  params.total_q = transpose_gqa ? batch_size * query_groups : total_query_tokens;
  params.scale_softmax = scale;
  params.scale_softmax_log2 = scale * static_cast<float>(M_LOG2E);
  params.p_dropout = 1.0F;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.0F;
  params.scale_softmax_rp_dropout = scale;
  params.window_size_left = is_local ? window_size_left : -1;
  // Causal masking includes the current key; -1 excludes its diagonal. Full
  // decode and unmasked attention need no mask; a window keeps the current
  // key (right bound 0).
  params.window_size_right = !masked && !is_local ? -1 : 0;
  params.is_bf16 = true;
  params.is_causal = masked && !is_local;
  params.is_seqlens_k_cumulative = true;
  params.unpadded_lse = true;
  params.seqlenq_ngroups_swapped = transpose_gqa;
  params.rows_share_position = transpose_gqa;
  params.num_splits = num_splits;
  if (!params.is_causal) {
    flash::run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, HeadDim, false>(
        params, stream);
  } else {
    flash::run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, HeadDim, true>(
        params, stream);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

int launch(
    const void* query, const void* key_pages, const void* value_pages,
    void* output, const int* query_starts, const int* token_counts,
    const int* context_starts, const int* block_table, float* softmax_lse,
    float* output_accum, float* softmax_lse_accum, int num_splits,
    int total_query_tokens, int max_query_tokens, int max_context_tokens,
    int batch_size, int max_blocks, int page_block_size, int query_heads,
    int kv_heads, int head_dim, int window_size_left, bool causal, float scale,
    cudaStream_t stream) {
  if (head_dim == 64) {
    return launch_typed<64>(
        query, key_pages, value_pages, output, query_starts, token_counts,
        context_starts, block_table, softmax_lse, output_accum,
        softmax_lse_accum, num_splits, total_query_tokens,
        max_query_tokens, max_context_tokens, batch_size, max_blocks,
        page_block_size, query_heads, kv_heads, window_size_left, causal, scale,
        stream);
  }
  if (head_dim == 192) {
    return launch_typed<192>(
        query, key_pages, value_pages, output, query_starts, token_counts,
        context_starts, block_table, softmax_lse, output_accum,
        softmax_lse_accum, num_splits, total_query_tokens,
        max_query_tokens, max_context_tokens, batch_size, max_blocks,
        page_block_size, query_heads, kv_heads, window_size_left, causal, scale,
        stream);
  }
  if (head_dim == 128) {
    return launch_typed<128>(
        query, key_pages, value_pages, output, query_starts, token_counts,
        context_starts, block_table, softmax_lse, output_accum,
        softmax_lse_accum, num_splits, total_query_tokens,
        max_query_tokens, max_context_tokens, batch_size, max_blocks,
        page_block_size, query_heads, kv_heads, window_size_left, causal, scale,
        stream);
  }
  return launch_typed<256>(
      query, key_pages, value_pages, output, query_starts, token_counts,
      context_starts, block_table, softmax_lse, output_accum,
      softmax_lse_accum, num_splits, total_query_tokens,
      max_query_tokens, max_context_tokens, batch_size, max_blocks,
      page_block_size, query_heads, kv_heads, window_size_left, causal, scale,
        stream);
}

}  // namespace mircuda::flash_attn2

namespace {

// Validates one paged launch and runs it; causal launches see no more keys
// than their context, so it must hold every query.
int execute_paged(
    const void* query, const void* key_pages, const void* value_pages,
    void* output, const int* query_starts, const int* token_counts,
    const int* context_starts, const int* block_table, float* softmax_lse,
    float* output_accum, float* softmax_lse_accum, int num_splits,
    int total_query_tokens,
    int max_query_tokens, int max_context_tokens, int batch_size,
    int max_blocks, int page_block_size, int query_heads, int kv_heads,
    int head_dim, int window_size_left, bool causal, float scale,
    void* stream) {
  if (query == nullptr || key_pages == nullptr || value_pages == nullptr ||
      output == nullptr || query_starts == nullptr || token_counts == nullptr ||
      context_starts == nullptr || block_table == nullptr ||
      softmax_lse == nullptr || stream == nullptr ||
      num_splits <= 0 ||
      (num_splits > 1 && (output_accum == nullptr || softmax_lse_accum == nullptr)) ||
      (num_splits > 1 && static_cast<int64_t>(total_query_tokens) !=
                             static_cast<int64_t>(batch_size) * max_query_tokens) ||
      total_query_tokens <= 0 || max_query_tokens <= 0 ||
      max_context_tokens <= 0 ||
      (causal && max_context_tokens < max_query_tokens) || batch_size <= 0 ||
      max_blocks <= 0 || page_block_size <= 0 ||
      page_block_size % 16 != 0 || query_heads <= 0 || kv_heads <= 0 ||
      query_heads % kv_heads != 0 || window_size_left < -1 ||
      (!causal && window_size_left >= 0) ||
      (head_dim != 64 && head_dim != 128 && head_dim != 192 &&
       head_dim != 256)) {
    return -1;
  }
  return mircuda::flash_attn2::launch(
      query, key_pages, value_pages, output, query_starts, token_counts,
      context_starts, block_table, softmax_lse, output_accum,
      softmax_lse_accum, num_splits, total_query_tokens,
      max_query_tokens,
      max_context_tokens, batch_size, max_blocks, page_block_size, query_heads,
      kv_heads, head_dim, window_size_left, causal, scale,
      static_cast<cudaStream_t>(stream));
}

}  // namespace

extern "C" int mircuda_flash_attn2_paged_bf16_execute_split(
    const void* query, const void* key_pages, const void* value_pages,
    void* output, const int* query_starts, const int* token_counts,
    const int* context_starts, const int* block_table, float* softmax_lse,
    float* output_accum, float* softmax_lse_accum, int num_splits,
    int total_query_tokens,
    int max_query_tokens, int max_context_tokens, int batch_size,
    int max_blocks, int page_block_size, int query_heads, int kv_heads,
    int head_dim, int window_size_left, float scale, void* stream) {
  return execute_paged(
      query, key_pages, value_pages, output, query_starts, token_counts,
      context_starts, block_table, softmax_lse, output_accum,
      softmax_lse_accum, num_splits, total_query_tokens, max_query_tokens,
      max_context_tokens, batch_size, max_blocks, page_block_size, query_heads,
      kv_heads, head_dim, window_size_left, true, scale, stream);
}

extern "C" int mircuda_flash_attn2_paged_bf16_execute(
    const void* query, const void* key_pages, const void* value_pages,
    void* output, const int* query_starts, const int* token_counts,
    const int* context_starts, const int* block_table, float* softmax_lse,
    int total_query_tokens, int max_query_tokens, int max_context_tokens,
    int batch_size, int max_blocks, int page_block_size, int query_heads,
    int kv_heads, int head_dim, int window_size_left, float scale,
    void* stream) {
  return execute_paged(
      query, key_pages, value_pages, output, query_starts, token_counts,
      context_starts, block_table, softmax_lse, nullptr, nullptr, 1,
      total_query_tokens, max_query_tokens, max_context_tokens, batch_size,
      max_blocks, page_block_size, query_heads, kv_heads, head_dim,
      window_size_left, true, scale, stream);
}

// Every query attends every key of its sequence, without a causal mask.
extern "C" int mircuda_flash_attn2_paged_bf16_execute_unmasked(
    const void* query, const void* key_pages, const void* value_pages,
    void* output, const int* query_starts, const int* token_counts,
    const int* context_starts, const int* block_table, float* softmax_lse,
    int total_query_tokens, int max_query_tokens, int max_context_tokens,
    int batch_size, int max_blocks, int page_block_size, int query_heads,
    int kv_heads, int head_dim, float scale, void* stream) {
  return execute_paged(
      query, key_pages, value_pages, output, query_starts, token_counts,
      context_starts, block_table, softmax_lse, nullptr, nullptr, 1,
      total_query_tokens, max_query_tokens, max_context_tokens, batch_size,
      max_blocks, page_block_size, query_heads, kv_heads, head_dim, -1, false,
      scale, stream);
}
