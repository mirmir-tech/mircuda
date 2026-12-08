use std::sync::Arc;

use super::FmhaBf16Plan;
use crate::{
    Error, Result,
    platform::{
        driver::Stream,
        memory::{DeviceBuffer, ensure_stream},
    },
};

const BF16_BYTES: usize = size_of::<u16>();
const PAGE_BLOCK_ALIGNMENT: usize = 16;

#[allow(clippy::too_many_arguments)]
pub(super) fn validate(
    plan: &FmhaBf16Plan,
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
) -> Result<()> {
    if !Arc::ptr_eq(&plan.stream, &stream.inner) {
        return Err(Error::StreamMismatch);
    }
    for buffer in [
        query, key_pages, value_pages, output, query_starts, token_counts, context_starts,
        block_table, softmax_lse,
    ] {
        ensure_stream(buffer, stream)?;
    }
    let query_bytes =
        elements(total_query_tokens, plan.spec.query_heads, plan.spec.head_dim, BF16_BYTES)?;
    let page_bytes = elements(page_block_size, plan.spec.kv_heads, plan.spec.head_dim, BF16_BYTES)?;
    let valid = batch_size > 0
        && total_query_tokens >= max_query_tokens
        && max_query_tokens > 0
        && max_context_tokens > 0
        && page_block_size > 0
        && page_block_size.is_multiple_of(PAGE_BLOCK_ALIGNMENT)
        && max_blocks > 0
        && max_context_tokens <= max_blocks.saturating_mul(page_block_size)
        && query.bytes() == query_bytes
        && output.bytes() == query_bytes
        && key_pages.bytes() >= page_bytes
        && key_pages.bytes().is_multiple_of(page_bytes)
        && value_pages.bytes() == key_pages.bytes()
        && query_starts.bytes() >= (batch_size + 1).saturating_mul(size_of::<u32>())
        && context_starts.bytes() >= (batch_size + 1).saturating_mul(size_of::<u32>())
        && token_counts.bytes() >= batch_size.saturating_mul(size_of::<u32>())
        && block_table.bytes()
            >= batch_size.saturating_mul(max_blocks).saturating_mul(size_of::<u32>())
        && softmax_lse.pointer().is_multiple_of(align_of::<f32>() as u64)
        && softmax_lse.bytes()
            >= total_query_tokens
                .saturating_mul(plan.spec.query_heads)
                .saturating_mul(size_of::<f32>());
    if valid {
        Ok(())
    } else {
        Err(Error::InvalidMatmulBuffer)
    }
}

fn elements(rows: usize, heads: usize, columns: usize, bytes: usize) -> Result<usize> {
    rows.checked_mul(heads)
        .and_then(|value| value.checked_mul(columns))
        .and_then(|value| value.checked_mul(bytes))
        .ok_or(Error::InvalidMatmulBuffer)
}
