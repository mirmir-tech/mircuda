use std::num::NonZeroUsize;

use super::FmhaBf16Plan;
use crate::{DeviceBuffer, DeviceElement, Error, Result, Stream, bf16};

/// Causal K/V visibility used by paged fused attention.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum FmhaCausalWindow {
    /// Every causal key before and including the query is visible.
    Full,
    /// At most this many causal keys, including the current position, are visible.
    Sliding(NonZeroUsize),
}

impl FmhaCausalWindow {
    /// Creates a non-empty sliding causal window measured in visible tokens.
    pub const fn sliding(tokens: usize) -> Result<Self> {
        match NonZeroUsize::new(tokens) {
            Some(tokens) => Ok(Self::Sliding(tokens)),
            None => Err(Error::InvalidMatmulShape),
        }
    }

    const fn left_tokens(self) -> Option<usize> {
        match self {
            Self::Full => None,
            Self::Sliding(tokens) => Some(tokens.get() - 1),
        }
    }
}

impl FmhaBf16Plan {
    /// Enqueues split-KV full or sliding causal `FlashAttention` 2 over paged
    /// K/V and merges partials.
    ///
    /// Every sequence must hold `max_query_tokens` queries, so
    /// `total_query_tokens == batch_size * max_query_tokens`; other batches
    /// are rejected as invalid buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_paged_varlen_split<T: DeviceElement>(
        &self,
        stream: &Stream,
        query: &DeviceBuffer<bf16>,
        key_pages: &DeviceBuffer<u8>,
        value_pages: &DeviceBuffer<u8>,
        output: &mut DeviceBuffer<bf16>,
        query_starts: &DeviceBuffer<u32>,
        token_counts: &DeviceBuffer<u32>,
        context_starts: &DeviceBuffer<u32>,
        block_table: &DeviceBuffer<u32>,
        softmax_lse_workspace: &mut DeviceBuffer<T>,
        output_accum: &mut DeviceBuffer<f32>,
        softmax_lse_accum: &mut DeviceBuffer<f32>,
        num_splits: usize,
        batch_size: usize,
        total_query_tokens: usize,
        max_query_tokens: usize,
        max_context_tokens: usize,
        max_blocks: usize,
        page_block_size: usize,
        window: FmhaCausalWindow,
        scale: f32,
    ) -> Result<()> {
        Ok(self.native.execute_paged_varlen_split(
            &stream.native,
            &query.native,
            &key_pages.native,
            &value_pages.native,
            &output.native,
            &query_starts.native,
            &token_counts.native,
            &context_starts.native,
            &block_table.native,
            &softmax_lse_workspace.native,
            &output_accum.native,
            &softmax_lse_accum.native,
            num_splits,
            batch_size,
            total_query_tokens,
            max_query_tokens,
            max_context_tokens,
            max_blocks,
            page_block_size,
            window.left_tokens(),
            scale,
        )?)
    }

    /// Enqueues causal `FlashAttention` 2 directly over packed queries and paged K/V.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_paged_varlen<T: DeviceElement>(
        &self,
        stream: &Stream,
        query: &DeviceBuffer<bf16>,
        key_pages: &DeviceBuffer<u8>,
        value_pages: &DeviceBuffer<u8>,
        output: &mut DeviceBuffer<bf16>,
        query_starts: &DeviceBuffer<u32>,
        token_counts: &DeviceBuffer<u32>,
        context_starts: &DeviceBuffer<u32>,
        block_table: &DeviceBuffer<u32>,
        softmax_lse_workspace: &mut DeviceBuffer<T>,
        batch_size: usize,
        total_query_tokens: usize,
        max_query_tokens: usize,
        max_context_tokens: usize,
        max_blocks: usize,
        page_block_size: usize,
        scale: f32,
    ) -> Result<()> {
        self.execute_paged_varlen_windowed(
            stream,
            query,
            key_pages,
            value_pages,
            output,
            query_starts,
            token_counts,
            context_starts,
            block_table,
            softmax_lse_workspace,
            batch_size,
            total_query_tokens,
            max_query_tokens,
            max_context_tokens,
            max_blocks,
            page_block_size,
            FmhaCausalWindow::Full,
            scale,
        )
    }

    /// Enqueues `FlashAttention` 2 over packed queries and paged K/V in which
    /// every query sees every key of its sequence; a sequence may hold more
    /// queries than keys. `softmax_lse` receives each row's log-sum-exp,
    /// `[query_heads, total_query_tokens]`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_paged_varlen_unmasked<T: DeviceElement>(
        &self,
        stream: &Stream,
        query: &DeviceBuffer<bf16>,
        key_pages: &DeviceBuffer<u8>,
        value_pages: &DeviceBuffer<u8>,
        output: &mut DeviceBuffer<bf16>,
        query_starts: &DeviceBuffer<u32>,
        token_counts: &DeviceBuffer<u32>,
        context_starts: &DeviceBuffer<u32>,
        block_table: &DeviceBuffer<u32>,
        softmax_lse_workspace: &mut DeviceBuffer<T>,
        batch_size: usize,
        total_query_tokens: usize,
        max_query_tokens: usize,
        max_context_tokens: usize,
        max_blocks: usize,
        page_block_size: usize,
        scale: f32,
    ) -> Result<()> {
        Ok(self.native.execute_paged_varlen_unmasked(
            &stream.native,
            &query.native,
            &key_pages.native,
            &value_pages.native,
            &output.native,
            &query_starts.native,
            &token_counts.native,
            &context_starts.native,
            &block_table.native,
            &softmax_lse_workspace.native,
            batch_size,
            total_query_tokens,
            max_query_tokens,
            max_context_tokens,
            max_blocks,
            page_block_size,
            scale,
        )?)
    }

    /// Enqueues full or sliding causal `FlashAttention` 2 over paged K/V.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_paged_varlen_windowed<T: DeviceElement>(
        &self,
        stream: &Stream,
        query: &DeviceBuffer<bf16>,
        key_pages: &DeviceBuffer<u8>,
        value_pages: &DeviceBuffer<u8>,
        output: &mut DeviceBuffer<bf16>,
        query_starts: &DeviceBuffer<u32>,
        token_counts: &DeviceBuffer<u32>,
        context_starts: &DeviceBuffer<u32>,
        block_table: &DeviceBuffer<u32>,
        softmax_lse_workspace: &mut DeviceBuffer<T>,
        batch_size: usize,
        total_query_tokens: usize,
        max_query_tokens: usize,
        max_context_tokens: usize,
        max_blocks: usize,
        page_block_size: usize,
        window: FmhaCausalWindow,
        scale: f32,
    ) -> Result<()> {
        Ok(self.native.execute_paged_varlen_windowed(
            &stream.native,
            &query.native,
            &key_pages.native,
            &value_pages.native,
            &output.native,
            &query_starts.native,
            &token_counts.native,
            &context_starts.native,
            &block_table.native,
            &softmax_lse_workspace.native,
            batch_size,
            total_query_tokens,
            max_query_tokens,
            max_context_tokens,
            max_blocks,
            page_block_size,
            window.left_tokens(),
            scale,
        )?)
    }
}
