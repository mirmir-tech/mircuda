use std::ffi::c_void;

use super::{FmhaBf16Plan, validation::check};
use crate::{
    Result,
    platform::{driver::Stream, memory::DeviceBuffer},
};

mod split;
mod validate;

use validate::validate;

pub(super) const UNBOUNDED_WINDOW: i32 = -1;

/// Visibility mask for paged variable-length BF16 attention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FmhaPagedMask {
    /// Causal mask, optionally limited to `window_size_left` tokens before the query.
    Causal { window_size_left: Option<usize> },
    /// Every query attends to every key in its sequence.
    Unmasked,
}

unsafe extern "C" {
    fn mircuda_flash_attn2_paged_bf16_execute(
        query: *const c_void,
        key_pages: *const c_void,
        value_pages: *const c_void,
        output: *mut c_void,
        query_starts: *const i32,
        token_counts: *const i32,
        context_starts: *const i32,
        block_table: *const i32,
        softmax_lse: *mut f32,
        total_query_tokens: i32,
        max_query_tokens: i32,
        max_context_tokens: i32,
        batch_size: i32,
        max_blocks: i32,
        page_block_size: i32,
        query_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        window_size_left: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;
    fn mircuda_flash_attn2_paged_bf16_execute_unmasked(
        query: *const c_void,
        key_pages: *const c_void,
        value_pages: *const c_void,
        output: *mut c_void,
        query_starts: *const i32,
        token_counts: *const i32,
        context_starts: *const i32,
        block_table: *const i32,
        softmax_lse: *mut f32,
        total_query_tokens: i32,
        max_query_tokens: i32,
        max_context_tokens: i32,
        batch_size: i32,
        max_blocks: i32,
        page_block_size: i32,
        query_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;
}

impl FmhaBf16Plan {
    #[allow(clippy::too_many_arguments)]
    pub fn execute_paged_varlen_masked(
        &self,
        stream: &Stream,
        query: &DeviceBuffer,
        key_pages: &DeviceBuffer,
        value_pages: &DeviceBuffer,
        output: &DeviceBuffer,
        query_starts: &DeviceBuffer,
        token_counts: &DeviceBuffer,
        context_starts: &DeviceBuffer,
        block_table: &DeviceBuffer,
        softmax_lse: &DeviceBuffer,
        batch_size: usize,
        total_query_tokens: usize,
        max_query_tokens: usize,
        max_context_tokens: usize,
        max_blocks: usize,
        page_block_size: usize,
        mask: FmhaPagedMask,
        scale: f32,
    ) -> Result<()> {
        validate(
            self,
            stream,
            query,
            key_pages,
            value_pages,
            output,
            query_starts,
            token_counts,
            context_starts,
            block_table,
            softmax_lse,
            batch_size,
            total_query_tokens,
            max_query_tokens,
            max_context_tokens,
            max_blocks,
            page_block_size,
        )?;
        self.stream.context().bind_to_thread()?;
        let total_query_tokens = i32::try_from(total_query_tokens)?;
        let max_query_tokens = i32::try_from(max_query_tokens)?;
        let max_context_tokens = i32::try_from(max_context_tokens)?;
        let batch_size = i32::try_from(batch_size)?;
        let max_blocks = i32::try_from(max_blocks)?;
        let page_block_size = i32::try_from(page_block_size)?;
        let query_heads = i32::try_from(self.spec.query_heads)?;
        let kv_heads = i32::try_from(self.spec.kv_heads)?;
        let head_dim = i32::try_from(self.spec.head_dim)?;
        let raw_stream = stream.inner.cu_stream().cast();
        // SAFETY: all buffers and dimensions were validated above, and the CUDA
        // context owning them is bound to this thread.
        let status = match mask {
            FmhaPagedMask::Causal { window_size_left } => {
                let window_left = window_size_left.map_or(Ok(UNBOUNDED_WINDOW), i32::try_from)?;
                unsafe {
                    mircuda_flash_attn2_paged_bf16_execute(
                        query.pointer() as *const c_void,
                        key_pages.pointer() as *const c_void,
                        value_pages.pointer() as *const c_void,
                        output.pointer() as *mut c_void,
                        query_starts.pointer() as *const i32,
                        token_counts.pointer() as *const i32,
                        context_starts.pointer() as *const i32,
                        block_table.pointer() as *const i32,
                        softmax_lse.pointer() as *mut f32,
                        total_query_tokens,
                        max_query_tokens,
                        max_context_tokens,
                        batch_size,
                        max_blocks,
                        page_block_size,
                        query_heads,
                        kv_heads,
                        head_dim,
                        window_left,
                        scale,
                        raw_stream,
                    )
                }
            },
            FmhaPagedMask::Unmasked => unsafe {
                mircuda_flash_attn2_paged_bf16_execute_unmasked(
                    query.pointer() as *const c_void,
                    key_pages.pointer() as *const c_void,
                    value_pages.pointer() as *const c_void,
                    output.pointer() as *mut c_void,
                    query_starts.pointer() as *const i32,
                    token_counts.pointer() as *const i32,
                    context_starts.pointer() as *const i32,
                    block_table.pointer() as *const i32,
                    softmax_lse.pointer() as *mut f32,
                    total_query_tokens,
                    max_query_tokens,
                    max_context_tokens,
                    batch_size,
                    max_blocks,
                    page_block_size,
                    query_heads,
                    kv_heads,
                    head_dim,
                    scale,
                    raw_stream,
                )
            },
        };
        check(status)
    }
}
