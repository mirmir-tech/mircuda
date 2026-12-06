use std::{
    env,
    error::Error as StdError,
    f64::consts::TAU,
    io::{self, Write},
};

use mircuda::{
    Context, DeviceBuffer, DeviceElement, Driver, Error, MemoryPool, Result as CudaResult, Stream,
    VariableGroupedBf16Plan, VariableGroupedBf16Spec, bf16,
};

const DEFAULT_EXPERTS: usize = 32;
const DEFAULT_TOKENS: usize = 8_192;
const DEFAULT_SELECTED: usize = 4;
const DEFAULT_HIDDEN: usize = 2_880;
const DEFAULT_INTERMEDIATE: usize = 2_880;
const CYCLES: u16 = 4;

/// The routed experts' geometry: GPT-OSS-20B by default, or the
/// `EXPERTS`, `TOKENS`, `SELECTED`, `HIDDEN` and `INTERMEDIATE` variables.
#[derive(Clone, Copy)]
struct Shape {
    experts: usize,
    tokens: usize,
    selected: usize,
    hidden: usize,
    intermediate: usize,
}

impl Shape {
    fn from_env() -> Result<Self, Box<dyn StdError>> {
        let var = |name: &str, default: usize| -> Result<usize, Box<dyn StdError>> {
            Ok(env::var(name).map_or(Ok(default), |value| value.parse())?)
        };
        Ok(Self {
            experts: var("EXPERTS", DEFAULT_EXPERTS)?,
            tokens: var("TOKENS", DEFAULT_TOKENS)?,
            selected: var("SELECTED", DEFAULT_SELECTED)?,
            hidden: var("HIDDEN", DEFAULT_HIDDEN)?,
            intermediate: var("INTERMEDIATE", DEFAULT_INTERMEDIATE)?,
        })
    }
}

/// Rows per expert: even, or with `SKEW` set, drawn from expert weights
/// `exp(SKEW · z)` for a fixed sequence of standard normal `z`, as routing
/// spreads a prompt's tokens unevenly.
// Benchmark row counts: far below 2^52, never negative.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn expert_rows(shape: Shape) -> Result<Vec<usize>, Box<dyn StdError>> {
    if shape.experts == 0 {
        return Err("EXPERTS must be positive".into());
    }
    let routes = shape.tokens * shape.selected;
    let Ok(skew) = env::var("SKEW") else {
        return Ok(vec![routes / shape.experts; shape.experts]);
    };
    let skew: f64 = skew.parse()?;
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let weights: Vec<f64> = (0..shape.experts)
        .map(|_| {
            let normal = (-2.0 * uniform().max(1e-12).ln()).sqrt() * (TAU * uniform()).cos();
            (skew * normal).exp()
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let mut rows: Vec<usize> =
        weights.iter().map(|weight| (weight / total * routes as f64) as usize).collect();
    let assigned: usize = rows.iter().sum();
    rows[0] += routes - assigned;
    Ok(rows)
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    n: usize,
    k: usize,
}

fn main() -> Result<(), Box<dyn StdError>> {
    let driver = Driver::initialize()?;
    let device = driver.devices()?.into_iter().next().ok_or(Error::InvalidLaunch)?;
    let context = driver.create_context(device)?;
    let stream = context.create_stream()?;
    let pool = context.default_memory_pool()?;
    let shape = Shape::from_env()?;
    let counts = expert_rows(shape)?;
    let mut offsets = Vec::with_capacity(counts.len());
    let mut offset = 0;
    for &count in &counts {
        offsets.push(u32::try_from(offset)?);
        offset += count;
    }
    let rows = counts
        .iter()
        .map(|&count| u32::try_from(count))
        .collect::<Result<Vec<_>, _>>()?;
    let max_rows = counts.iter().copied().max().unwrap_or(0);
    let rows = upload(&context, &stream, &pool, &rows)?;
    let offsets = upload(&context, &stream, &pool, &offsets)?;
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "experts {} rows {} (largest {max_rows})", shape.experts, offset)?;
    let cases = [
        Case {
            name: "gate-up",
            n: 2 * shape.intermediate,
            k: shape.hidden,
        },
        Case {
            name: "down",
            n: shape.hidden,
            k: shape.intermediate,
        },
    ];
    for case in cases {
        run(&context, &stream, &pool, (&rows, &offsets), shape, case, &mut stdout)?;
    }
    Ok(())
}

fn run(
    context: &Context,
    stream: &Stream,
    pool: &MemoryPool,
    (rows, offsets): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
    shape: Shape,
    case: Case,
    stdout: &mut impl Write,
) -> Result<(), Box<dyn StdError>> {
    let routes = shape.tokens * shape.selected;
    let mut plan = VariableGroupedBf16Plan::new(
        context,
        stream,
        VariableGroupedBf16Spec::new(shape.experts, shape.tokens, case.n, case.k, routes)?,
    )?;
    let input = pool.allocate::<bf16>(stream, routes * case.k)?;
    let weights = pool.allocate::<bf16>(stream, shape.experts * case.n * case.k)?;
    let mut output = pool.allocate::<bf16>(stream, routes * case.n)?;
    plan.execute(stream, &input, &weights, rows, offsets, &mut output, 0.0)?;
    stream.synchronize()?;
    let started = context.create_event(true)?;
    let completed = context.create_event(true)?;
    started.record(stream)?;
    for _ in 0..usize::from(CYCLES) {
        plan.execute(stream, &input, &weights, rows, offsets, &mut output, 0.0)?;
    }
    completed.record(stream)?;
    completed.synchronize()?;
    let elapsed = started.elapsed_ms(&completed)? / f32::from(CYCLES);
    let bytes = (shape.experts * case.n * case.k + routes * (case.n + case.k)) * 2;
    let bandwidth = f64::from(u32::try_from(bytes / 1_000)?) * 1e3 / f64::from(elapsed) / 1e6;
    writeln!(
        stdout,
        "{}: {elapsed:.3} ms, {bandwidth:.0} GB/s of weights and rows",
        case.name
    )?;
    Ok(())
}

fn upload<T: DeviceElement + Copy>(
    context: &Context,
    stream: &Stream,
    pool: &MemoryPool,
    values: &[T],
) -> CudaResult<DeviceBuffer<T>> {
    let mut host = context.allocate_pinned(values.len())?;
    host.copy_from_slice(values)?;
    let mut device = pool.allocate(stream, values.len())?;
    stream.copy_to_device(&mut host, &mut device)?;
    Ok(device)
}
