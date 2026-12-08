//! Unmasked paged attention: every query sees every key of its sequence,
//! including sequences with more queries than keys, and each row's
//! log-sum-exp lands at `[head, row]`.

use mircuda::{FmhaBf16Plan, FmhaBf16Spec, FmhaPagedMask, bf16};

use super::super::{
    HEAD_DIM, KV_HEADS, QUERY_HEADS, bytes, copy_device, environment, read_device, values,
};

const PAGE_SIZE: usize = 16;
const QUERIES: [usize; 2] = [20, 3];
const CONTEXTS: [usize; 2] = [17, 37];
/// Physical pages of each sequence's logical pages.
const TABLE: [[u32; 3]; 2] = [[4, 1, 0], [2, 0, 3]];

#[test]
fn paged_varlen_fmha_attends_every_key_unmasked() -> mircuda::Result<()> {
    let (context, stream, pool) = environment()?;
    let total_queries = QUERIES.iter().sum::<usize>();
    let total_keys = CONTEXTS.iter().sum::<usize>();
    let query = values(total_queries, QUERY_HEADS, HEAD_DIM, 41);
    let keys = values(total_keys, KV_HEADS, HEAD_DIM, 43);
    let values = values(total_keys, KV_HEADS, HEAD_DIM, 47);
    let query_starts = copy_device(&context, &stream, &pool, &[0_u32, 20, 23])?;
    let token_counts = copy_device(&context, &stream, &pool, &[17_u32, 37])?;
    let context_starts = copy_device(&context, &stream, &pool, &[0_u32, 17, 54])?;
    let block_table = copy_device(&context, &stream, &pool, TABLE.as_flattened())?;
    let query_device = copy_device(&context, &stream, &pool, &query)?;
    let key_pages = copy_device(&context, &stream, &pool, &paged(&keys))?;
    let value_pages = copy_device(&context, &stream, &pool, &paged(&values))?;
    let mut actual = pool.allocate_zeroed::<bf16>(&stream, query.len())?;
    let mut lse = pool.allocate_zeroed::<f32>(&stream, total_queries * QUERY_HEADS)?;
    let plan = FmhaBf16Plan::new(
        &context,
        &stream,
        FmhaBf16Spec::new(QUERY_HEADS, KV_HEADS, HEAD_DIM, HEAD_DIM)?,
    )?;
    let scale = 128.0_f32.sqrt().recip();
    plan.execute_paged_varlen_masked(
        &stream,
        &query_device,
        &key_pages,
        &value_pages,
        &mut actual,
        &query_starts,
        &token_counts,
        &context_starts,
        &block_table,
        &mut lse,
        2,
        total_queries,
        20,
        37,
        3,
        PAGE_SIZE,
        FmhaPagedMask::Unmasked,
        scale,
    )?;
    let actual = read_device(&context, &stream, &actual)?;
    let lse = read_device(&context, &stream, &lse)?;
    let (expected, expected_lse) = reference(&query, &keys, &values, scale);
    let error = expected
        .iter()
        .zip(&actual)
        .map(|(left, right)| (left - right.to_f32()).abs())
        .fold(0.0_f32, f32::max);
    assert!(error <= 0.007_812_5, "maximum unmasked BF16 difference: {error}");
    let lse_error = expected_lse
        .iter()
        .zip(&lse)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max);
    assert!(lse_error <= 1.0e-3, "maximum log-sum-exp difference: {lse_error}");
    Ok(())
}

/// Outputs `[rows, heads, dim]` and log-sum-exps `[heads, rows]`.
fn reference(query: &[bf16], keys: &[bf16], values: &[bf16], scale: f32) -> (Vec<f32>, Vec<f32>) {
    let total_queries = QUERIES.iter().sum::<usize>();
    let mut output = vec![0.0; query.len()];
    let mut lse = vec![0.0; total_queries * QUERY_HEADS];
    let (mut row, mut first_key) = (0, 0);
    for (queries, keys_of) in QUERIES.into_iter().zip(CONTEXTS) {
        for _ in 0..queries {
            for head in 0..QUERY_HEADS {
                let kv_head = head / (QUERY_HEADS / KV_HEADS);
                let at = |buffer: &[bf16], token: usize, heads: usize, h: usize, dim: usize| {
                    buffer[(token * heads + h) * HEAD_DIM + dim].to_f32()
                };
                let scores: Vec<f32> = (first_key..first_key + keys_of)
                    .map(|key| {
                        (0..HEAD_DIM)
                            .map(|d| {
                                at(query, row, QUERY_HEADS, head, d)
                                    * at(keys, key, KV_HEADS, kv_head, d)
                            })
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - maximum).exp()).collect();
                let total = weights.iter().sum::<f32>();
                lse[head * total_queries + row] = maximum + total.ln();
                for d in 0..HEAD_DIM {
                    let value = weights
                        .iter()
                        .zip(first_key..)
                        .map(|(w, key)| w * at(values, key, KV_HEADS, kv_head, d))
                        .sum::<f32>();
                    output[(row * QUERY_HEADS + head) * HEAD_DIM + d] = value / total;
                }
            }
            row += 1;
        }
        first_key += keys_of;
    }
    (output, lse)
}

/// Each sequence's keys placed in its physical pages, five pages in all.
fn paged(packed: &[bf16]) -> Vec<u8> {
    let row = KV_HEADS * HEAD_DIM;
    let mut pages = vec![bf16::from_f32(0.0); 5 * PAGE_SIZE * row];
    let mut first = 0;
    for (sequence, length) in CONTEXTS.into_iter().enumerate() {
        for token in 0..length {
            let block = TABLE[sequence][token / PAGE_SIZE] as usize;
            let destination = (block * PAGE_SIZE + token % PAGE_SIZE) * row;
            let source = (first + token) * row;
            pages[destination..destination + row].copy_from_slice(&packed[source..source + row]);
        }
        first += length;
    }
    bytes(&pages)
}
