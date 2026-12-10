use super::{Context, DeviceBuffer, Stream, unsupported};
use crate::Result;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexedGroupedFp4Spec {
    pub groups: usize,
    pub matrices: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub broadcast_input: bool,
}

#[derive(Debug)]
pub struct IndexedGroupedFp4Plan;

impl Context {
    pub const fn create_indexed_grouped_fp4_plan(
        &self,
        _stream: &Stream,
        _spec: IndexedGroupedFp4Spec,
    ) -> Result<IndexedGroupedFp4Plan> {
        Err(unsupported())
    }
}

impl IndexedGroupedFp4Plan {
    #[allow(clippy::too_many_arguments)]
    pub const fn execute(
        &mut self,
        _stream: &Stream,
        _a: &DeviceBuffer,
        _a_scales: &DeviceBuffer,
        _b: &DeviceBuffer,
        _b_scales: &DeviceBuffer,
        _alphas: &DeviceBuffer,
        _indices: &DeviceBuffer,
        _c: &DeviceBuffer,
    ) -> Result<()> {
        Err(unsupported())
    }
}
mod dense;
mod fmha;
mod fp4;
mod fp8_vector;
mod padded_attention;
mod scaled_fp8;
mod variable_grouped;

pub use dense::{
    DenseMatmulDataType, DenseMatmulPlan, DenseMatmulSpec, DenseVectorKernel, DenseVectorPlan,
    DenseVectorSpec,
};
pub use fmha::{FmhaBf16Plan, FmhaBf16Spec, FmhaPagedMask};
pub use fp4::{
    BlockScaledFp4Plan, BlockScaledFp4Spec, BlockScaledFp4VectorPlan, BlockScaledFp4VectorSpec,
};
pub use fp8_vector::{BlockwiseFp8VectorPlan, BlockwiseFp8VectorSpec};
pub use mxfp8::{BlockScaledMxFp8Plan, BlockScaledMxFp8Spec};
pub use padded_attention::{PaddedAttentionDataType, PaddedAttentionPlan, PaddedAttentionSpec};
pub use scaled_fp8::{
    ScaledFp8Plan, ScaledFp8ScaleType, ScaledFp8Spec, ScaledFp8Tile, ScaledFp8WeightScaleType,
};
mod mxfp8;
pub use variable_grouped::{
    PairedVariableGroupedFp4Plan, VariableGroupedBf16Plan, VariableGroupedBf16Spec,
    VariableGroupedFp4Plan, VariableGroupedFp4Spec, VariableGroupedFp8Plan, VariableGroupedFp8Spec,
};
