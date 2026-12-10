use crate::{Context, DeviceBuffer, Error, Result, Stream, bf16};

/// Edge of every scale tile: activations carry one scale per `1 x 128`
/// run of a row, weights one per `128 x 128` tile.
pub const VARIABLE_GROUPED_FP8_SCALE_BLOCK: usize = 128;

/// Capacity of a variable-row grouped E4M3 product with block scales.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct VariableGroupedFp8Spec {
    groups: usize,
    max_rows: usize,
    n: usize,
    k: usize,
    capacity_rows: usize,
}

impl VariableGroupedFp8Spec {
    /// Validates a grouped product driven by device-resident rows and
    /// offsets; `n` and `k` must be whole scale tiles.
    pub fn new(
        groups: usize,
        max_rows: usize,
        n: usize,
        k: usize,
        capacity_rows: usize,
    ) -> Result<Self> {
        let block = VARIABLE_GROUPED_FP8_SCALE_BLOCK;
        if groups == 0
            || max_rows == 0
            || n == 0
            || k == 0
            || capacity_rows == 0
            || !n.is_multiple_of(block)
            || !k.is_multiple_of(block)
        {
            return Err(Error::InvalidMatmulShape);
        }
        for value in [groups, max_rows, n, k, capacity_rows] {
            let _ = i32::try_from(value)?;
        }
        capacity_rows.checked_mul(k).ok_or(Error::InvalidMatmulShape)?;
        capacity_rows.checked_mul(n).ok_or(Error::InvalidMatmulShape)?;
        groups
            .checked_mul(n)
            .and_then(|nk| nk.checked_mul(k))
            .ok_or(Error::InvalidMatmulShape)?;
        Ok(Self { groups, max_rows, n, k, capacity_rows })
    }

    /// Number of metadata-driven products.
    #[must_use]
    pub const fn groups(self) -> usize {
        self.groups
    }

    /// Maximum number of compact rows assigned to one group.
    #[must_use]
    pub const fn max_rows(self) -> usize {
        self.max_rows
    }

    /// Output columns in every product.
    #[must_use]
    pub const fn n(self) -> usize {
        self.n
    }

    /// Reduction dimension in every product.
    #[must_use]
    pub const fn k(self) -> usize {
        self.k
    }

    /// Total compact input and output row capacity.
    #[must_use]
    pub const fn capacity_rows(self) -> usize {
        self.capacity_rows
    }

    const fn native(self) -> mircuda_sys::VariableGroupedFp8Spec {
        mircuda_sys::VariableGroupedFp8Spec {
            groups: self.groups,
            max_rows: self.max_rows,
            n: self.n,
            k: self.k,
            capacity_rows: self.capacity_rows,
        }
    }
}

/// Device operands of one grouped E4M3 launch.
pub struct VariableGroupedFp8Operands<'a> {
    /// Compact `[capacity_rows, K]` E4M3 rows.
    pub input: &'a DeviceBuffer<u8>,
    /// `[capacity_rows, K / 128]` F32 multipliers of the input rows.
    pub input_scales: &'a DeviceBuffer<f32>,
    /// `[groups, N, K]` E4M3 weights.
    pub weights: &'a DeviceBuffer<u8>,
    /// `[groups, N / 128, K / 128]` F32 multipliers of the weights.
    pub weight_scales: &'a DeviceBuffer<f32>,
    /// Compact rows of every group.
    pub rows: &'a DeviceBuffer<u32>,
    /// First compact row of every group.
    pub offsets: &'a DeviceBuffer<u32>,
    /// Compact `[capacity_rows, N]` BF16 output; rows outside every group
    /// are left untouched.
    pub output: &'a mut DeviceBuffer<bf16>,
}

/// Persistent grouped E4M3 tensor-core plan with GPU-resident routing
/// metadata and blockwise scales applied in the mainloop.
#[derive(Debug)]
pub struct VariableGroupedFp8Plan {
    native: mircuda_sys::VariableGroupedFp8Plan,
    spec: VariableGroupedFp8Spec,
}

impl VariableGroupedFp8Plan {
    /// Creates a capacity-bounded plan without synchronizing the stream.
    pub fn new(context: &Context, stream: &Stream, spec: VariableGroupedFp8Spec) -> Result<Self> {
        Ok(Self {
            native: context
                .native
                .create_variable_grouped_fp8_plan(&stream.native, spec.native())?,
            spec,
        })
    }

    /// Returns the immutable capacity associated with this plan.
    #[must_use]
    pub const fn spec(&self) -> VariableGroupedFp8Spec {
        self.spec
    }

    /// Enqueues all products without reading routing metadata on the host.
    pub fn execute(
        &mut self,
        stream: &Stream,
        operands: &mut VariableGroupedFp8Operands<'_>,
    ) -> Result<()> {
        Ok(self.native.execute(
            &stream.native,
            &operands.input.native,
            &operands.input_scales.native,
            &operands.weights.native,
            &operands.weight_scales.native,
            &operands.rows.native,
            &operands.offsets.native,
            &operands.output.native,
        )?)
    }
}
