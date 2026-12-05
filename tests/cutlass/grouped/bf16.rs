#![cfg(all(target_os = "linux", feature = "cutlass"))]

use mircuda::{
    Context, DeviceBuffer, DeviceElement, Driver, MemoryPool, Stream, VariableGroupedBf16Plan,
    VariableGroupedBf16Spec, bf16,
};

const N: usize = 128;
const K: usize = 128;

#[test]
fn variable_grouped_bf16_uses_compact_device_routing() -> mircuda::Result<()> {
    let driver = Driver::initialize()?;
    let device = driver.devices()?.into_iter().next().ok_or(mircuda::Error::InvalidLaunch)?;
    let context = driver.create_context(device)?;
    let stream = context.create_stream()?;
    let pool = context.default_memory_pool()?;
    let capacity = 6;
    let input = copy_device(&context, &stream, &pool, &vec![bf16::ONE; capacity * K])?;
    let matrix_elements = K * N;
    let mut weight_values = vec![bf16::ONE; 4 * matrix_elements];
    weight_values[matrix_elements..2 * matrix_elements].fill(bf16::from_f32(2.0));
    weight_values[2 * matrix_elements..3 * matrix_elements].fill(bf16::from_f32(3.0));
    weight_values[3 * matrix_elements..].fill(bf16::from_f32(4.0));
    let weights = copy_device(&context, &stream, &pool, &weight_values)?;
    let rows = copy_device(&context, &stream, &pool, &[3_u32, 0, 2, 1])?;
    let offsets = copy_device(&context, &stream, &pool, &[0_u32, 3, 3, 5])?;
    let mut output = copy_device(&context, &stream, &pool, &vec![bf16::NAN; capacity * N])?;
    let spec = VariableGroupedBf16Spec::new(4, 4, N, K, capacity)?;
    let mut plan = VariableGroupedBf16Plan::new(&context, &stream, spec)?;
    plan.execute(&stream, &input, &weights, &rows, &offsets, &mut output, 0.0)?;
    drop(plan);
    let actual = read_device(&context, &stream, &output)?;
    assert_rows(&actual, &[128.0, 128.0, 128.0, 384.0, 384.0, 512.0]);
    Ok(())
}

/// Prefill-sized groups take the bulk kernel: rows past one tile, an empty
/// group, and widths that leave partial tiles in every dimension.
#[test]
fn variable_grouped_bf16_bulk_matches_the_host_product() -> mircuda::Result<()> {
    const GROUPS: usize = 3;
    const WIDTH: usize = 136;
    const DEPTH: usize = 200;
    let rows = [300_usize, 0, 130];
    let capacity: usize = rows.iter().sum();
    let driver = Driver::initialize()?;
    let device = driver.devices()?.into_iter().next().ok_or(mircuda::Error::InvalidLaunch)?;
    let context = driver.create_context(device)?;
    let stream = context.create_stream()?;
    let pool = context.default_memory_pool()?;
    // Small integers keep every product and partial sum exact in FP32.
    let value = |index: usize, modulus: usize| {
        bf16::from_f32(f32::from(u8::try_from(index * 7 % modulus).unwrap_or(0)) - 2.0)
    };
    let input: Vec<bf16> = (0..capacity * DEPTH).map(|index| value(index, 5)).collect();
    let weights: Vec<bf16> = (0..GROUPS * WIDTH * DEPTH).map(|index| value(index / 3, 4)).collect();
    let offsets = [0_u32, 300, 300];
    let counts = rows.map(|count| u32::try_from(count).unwrap_or(u32::MAX));
    let mut output = copy_device(&context, &stream, &pool, &vec![bf16::NAN; capacity * WIDTH])?;
    let spec = VariableGroupedBf16Spec::new(GROUPS, 512, WIDTH, DEPTH, capacity)?;
    let mut plan = VariableGroupedBf16Plan::new(&context, &stream, spec)?;
    plan.execute(
        &stream,
        &copy_device(&context, &stream, &pool, &input)?,
        &copy_device(&context, &stream, &pool, &weights)?,
        &copy_device(&context, &stream, &pool, &counts)?,
        &copy_device(&context, &stream, &pool, &offsets)?,
        &mut output,
        0.0,
    )?;
    drop(plan);
    let actual = read_device(&context, &stream, &output)?;
    for (group, (&count, &offset)) in rows.iter().zip(&offsets).enumerate() {
        for row in offset as usize..offset as usize + count {
            for column in 0..WIDTH {
                let weight = &weights[(group * WIDTH + column) * DEPTH..][..DEPTH];
                let expected: f32 = input[row * DEPTH..][..DEPTH]
                    .iter()
                    .zip(weight)
                    .map(|(left, right)| left.to_f32() * right.to_f32())
                    .sum();
                assert_eq!(
                    actual[row * WIDTH + column],
                    bf16::from_f32(expected),
                    "group {group} row {row} column {column}"
                );
            }
        }
    }
    Ok(())
}

fn assert_rows(actual: &[bf16], expected_rows: &[f32]) {
    let (rows, remainder) = actual.as_chunks::<N>();
    assert_eq!(remainder, []);
    for (row, values) in rows.iter().enumerate() {
        let expected = bf16::from_f32(expected_rows[row]);
        assert!(values.iter().all(|value| *value == expected), "row {row}");
    }
}

fn copy_device<T: DeviceElement>(
    context: &Context,
    stream: &Stream,
    pool: &MemoryPool,
    values: &[T],
) -> mircuda::Result<DeviceBuffer<T>> {
    let mut host = context.allocate_pinned::<T>(values.len())?;
    host.copy_from_slice(values)?;
    let mut device = pool.allocate::<T>(stream, values.len())?;
    stream.copy_to_device(&mut host, &mut device)?;
    stream.synchronize()?;
    Ok(device)
}

fn read_device<T: DeviceElement>(
    context: &Context,
    stream: &Stream,
    device: &DeviceBuffer<T>,
) -> mircuda::Result<Vec<T>> {
    let mut host = context.allocate_pinned::<T>(device.len())?;
    stream.copy_to_host(device, &mut host)?;
    stream.synchronize()?;
    host.to_vec()
}
