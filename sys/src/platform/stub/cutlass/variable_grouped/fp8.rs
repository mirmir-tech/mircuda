use super::super::super::{Context, DeviceBuffer, Stream, unsupported};
use crate::Result;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VariableGroupedFp8Spec {
    pub groups: usize,
    pub max_rows: usize,
    pub n: usize,
    pub k: usize,
    pub capacity_rows: usize,
}

#[derive(Debug)]
pub struct VariableGroupedFp8Plan;

impl Context {
    pub const fn create_variable_grouped_fp8_plan(
        &self,
        _stream: &Stream,
        _spec: VariableGroupedFp8Spec,
    ) -> Result<VariableGroupedFp8Plan> {
        Err(unsupported())
    }
}

impl VariableGroupedFp8Plan {
    #[allow(clippy::too_many_arguments)]
    pub const fn execute(
        &mut self,
        _stream: &Stream,
        _input: &DeviceBuffer,
        _input_scales: &DeviceBuffer,
        _weights: &DeviceBuffer,
        _weight_scales: &DeviceBuffer,
        _rows: &DeviceBuffer,
        _offsets: &DeviceBuffer,
        _output: &DeviceBuffer,
    ) -> Result<()> {
        Err(unsupported())
    }
}
