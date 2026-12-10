#![cfg(all(target_os = "linux", feature = "cutlass"))]

use mircuda::{
    Context, DeviceBuffer, DeviceElement, Driver, MemoryPool, Stream,
    VARIABLE_GROUPED_FP8_SCALE_BLOCK as BLOCK, VariableGroupedFp8Operands, VariableGroupedFp8Plan,
    VariableGroupedFp8Spec, bf16,
};

/// E4M3 codes of small integers.
fn e4m3(value: i8) -> u8 {
    let magnitude = match value.unsigned_abs() {
        0 => 0x00,
        1 => 0x38,
        2 => 0x40,
        3 => 0x44,
        4 => 0x48,
        _ => unreachable!("test values stay within +-4"),
    };
    if value < 0 {
        magnitude | 0x80
    } else {
        magnitude
    }
}

/// Groups past one tile, an empty group and several scale tiles per row
/// and column, each scale a different power of two.
#[test]
fn variable_grouped_fp8_matches_the_block_scaled_host_product() -> mircuda::Result<()> {
    const GROUPS: usize = 3;
    const WIDTH: usize = 256;
    const DEPTH: usize = 384;
    let rows = [300_usize, 0, 130];
    let offsets = [0_u32, 300, 300];
    let capacity: usize = rows.iter().sum();
    let k_blocks = DEPTH / BLOCK;
    let n_blocks = WIDTH / BLOCK;
    let small = |index: usize, modulus: usize| {
        i8::try_from(index * 7 % modulus).unwrap_or(0) - i8::try_from(modulus / 2).unwrap_or(0)
    };
    let power = |index: usize| 2_f32.powi(i32::try_from(index % 5).unwrap_or(0) - 2);
    let input: Vec<i8> = (0..capacity * DEPTH).map(|index| small(index, 7)).collect();
    let weights: Vec<i8> = (0..GROUPS * WIDTH * DEPTH).map(|index| small(index / 3, 9)).collect();
    let input_scales: Vec<f32> = (0..capacity * k_blocks).map(power).collect();
    let weight_scales: Vec<f32> =
        (0..GROUPS * n_blocks * k_blocks).map(|index| power(index * 3 + 1)).collect();

    let driver = Driver::initialize()?;
    let device = driver.devices()?.into_iter().next().ok_or(mircuda::Error::InvalidLaunch)?;
    let context = driver.create_context(device)?;
    let stream = context.create_stream()?;
    let pool = context.default_memory_pool()?;
    let copy = |values: &[u8]| copy_device(&context, &stream, &pool, values);
    let counts = rows.map(|count| u32::try_from(count).unwrap_or(u32::MAX));
    let mut output = copy_device(&context, &stream, &pool, &vec![bf16::NAN; capacity * WIDTH])?;
    let spec = VariableGroupedFp8Spec::new(GROUPS, capacity, WIDTH, DEPTH, capacity)?;
    let mut plan = VariableGroupedFp8Plan::new(&context, &stream, spec)?;
    plan.execute(
        &stream,
        &mut VariableGroupedFp8Operands {
            input: &copy(&input.iter().map(|&value| e4m3(value)).collect::<Vec<_>>())?,
            input_scales: &copy_device(&context, &stream, &pool, &input_scales)?,
            weights: &copy(&weights.iter().map(|&value| e4m3(value)).collect::<Vec<_>>())?,
            weight_scales: &copy_device(&context, &stream, &pool, &weight_scales)?,
            rows: &copy_device(&context, &stream, &pool, &counts)?,
            offsets: &copy_device(&context, &stream, &pool, &offsets)?,
            output: &mut output,
        },
    )?;
    drop(plan);
    let actual = read_device(&context, &stream, &output)?;
    for (group, (&count, &offset)) in rows.iter().zip(&offsets).enumerate() {
        for row in offset as usize..offset as usize + count {
            for column in 0..WIDTH {
                let expected: f32 = (0..DEPTH)
                    .map(|depth| {
                        let block = depth / BLOCK;
                        f32::from(input[row * DEPTH + depth])
                            * input_scales[row * k_blocks + block]
                            * f32::from(weights[(group * WIDTH + column) * DEPTH + depth])
                            * weight_scales[(group * n_blocks + column / BLOCK) * k_blocks + block]
                    })
                    .sum();
                // One BF16 rounding of the output, whatever the summation order.
                let value = actual[row * WIDTH + column].to_f32();
                assert!(
                    (value - expected).abs() <= expected.abs() / 128.0 + 1e-3,
                    "group {group} row {row} column {column}: {value} vs {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn variable_grouped_fp8_rejects_partial_scale_tiles() {
    assert!(VariableGroupedFp8Spec::new(2, 8, 128, 256, 8).is_ok());
    assert!(VariableGroupedFp8Spec::new(2, 8, 192, 256, 8).is_err());
    assert!(VariableGroupedFp8Spec::new(2, 8, 128, 200, 8).is_err());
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
