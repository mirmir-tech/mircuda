use mircuda::{DENSE_VECTOR_MAX_TOKENS, DenseVectorKernel, DenseVectorPlan, DenseVectorSpec, bf16};

use super::super::{copy_device, environment, read_device};

/// Every input row of a multi-token block-per-row plan matches a one-token
/// plan over that row bit for bit, with and without accumulating into the
/// output.
#[test]
fn token_rows_match_one_token_plans() -> mircuda::Result<()> {
    for (outputs, features) in [(257, 2_816), (1_031, 2_048)] {
        for tokens in [2, 3, 8, DENSE_VECTOR_MAX_TOKENS] {
            for beta in [0.0, 1.0] {
                compare(outputs, features, tokens, beta)?;
            }
        }
    }
    Ok(())
}

/// Several tokens need the block-per-row kernel and at most
/// [`DENSE_VECTOR_MAX_TOKENS`] rows.
#[test]
fn rejects_unsupported_token_counts() -> mircuda::Result<()> {
    let shape = DenseVectorSpec::new(1_024, 2_048)?;
    let rows = shape.with_kernel(DenseVectorKernel::BlockPerRow)?;
    assert!(rows.with_tokens(0).is_err());
    assert!(rows.with_tokens(DENSE_VECTOR_MAX_TOKENS + 1).is_err());
    assert_eq!(rows.with_tokens(DENSE_VECTOR_MAX_TOKENS)?.tokens(), DENSE_VECTOR_MAX_TOKENS);
    assert!(shape.with_kernel(DenseVectorKernel::RowGroups)?.with_tokens(2).is_err());
    let split = DenseVectorKernel::SplitK {
        splits: std::num::NonZeroU16::MIN.saturating_add(1),
    };
    assert!(rows.with_tokens(2)?.with_kernel(split).is_err());
    assert!(rows.with_tokens(2)?.with_kernel(DenseVectorKernel::RowGroups).is_err());
    Ok(())
}

fn compare(outputs: usize, features: usize, tokens: usize, beta: f32) -> mircuda::Result<()> {
    let (context, stream, pool) = environment()?;
    let pattern = |count: usize, modulus: usize, scale: f32, shift: f32| {
        (0..count)
            .map(|index| {
                Ok(bf16::from_f32(f32::from(u16::try_from(index % modulus)?) / scale - shift))
            })
            .collect::<mircuda::Result<Vec<_>>>()
    };
    let input = pattern(tokens * features, 37, 32.0, 0.5)?;
    let weight = pattern(outputs * features, 17, 64.0, 0.125)?;
    let initial = pattern(tokens * outputs, 13, 16.0, 0.375)?;
    let weight = copy_device(&context, &stream, &pool, &weight)?;
    let spec =
        DenseVectorSpec::new(outputs, features)?.with_kernel(DenseVectorKernel::BlockPerRow)?;
    let mut batched = copy_device(&context, &stream, &pool, &initial)?;
    DenseVectorPlan::new(&context, &stream, spec.with_tokens(tokens)?)?.execute(
        &stream,
        &copy_device(&context, &stream, &pool, &input)?,
        &weight,
        &mut batched,
        1.5,
        beta,
    )?;
    let batched = read_device(&context, &stream, &batched)?;
    let mut single = DenseVectorPlan::new(&context, &stream, spec)?;
    for token in 0..tokens {
        let row = copy_device(&context, &stream, &pool, &input[token * features..][..features])?;
        let mut output =
            copy_device(&context, &stream, &pool, &initial[token * outputs..][..outputs])?;
        single.execute(&stream, &row, &weight, &mut output, 1.5, beta)?;
        let expected = read_device(&context, &stream, &output)?;
        let actual = &batched[token * outputs..][..outputs];
        assert!(
            expected
                .iter()
                .zip(actual)
                .all(|(left, right)| left.to_bits() == right.to_bits()),
            "token {token} of {tokens} differs at {outputs}x{features}, beta {beta}"
        );
    }
    Ok(())
}
