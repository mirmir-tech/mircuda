use std::{ffi::c_void, ptr::NonNull, sync::Arc};

use cudarc::driver::CudaStream;

use super::super::super::{
    driver::{Context, Stream},
    memory::{DeviceBuffer, ensure_stream},
};
use crate::{
    Error, Result,
    platform::capture_gate::{self, CaptureId},
};

unsafe extern "C" {
    fn mircuda_variable_grouped_fp8_create(
        groups: i32,
        max_rows: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
        output: *mut *mut c_void,
    ) -> i32;
    fn mircuda_variable_grouped_fp8_execute(
        plan: *mut c_void,
        stream: *mut c_void,
        input: *const c_void,
        input_scales: *const f32,
        weights: *const c_void,
        weight_scales: *const f32,
        rows: *const u32,
        offsets: *const u32,
        output: *mut c_void,
    ) -> i32;
    fn mircuda_variable_grouped_fp8_destroy(plan: *mut c_void);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VariableGroupedFp8Spec {
    pub groups: usize,
    pub max_rows: usize,
    pub n: usize,
    pub k: usize,
    pub capacity_rows: usize,
}

#[derive(Debug)]
pub struct VariableGroupedFp8Plan {
    raw: NonNull<c_void>,
    stream: Arc<CudaStream>,
    /// The capture that allocated the plan's memory, which its teardown
    /// may join.
    capture: Option<CaptureId>,
    spec: VariableGroupedFp8Spec,
}

// SAFETY: the plan retains its stream and execution requires exclusive access.
unsafe impl Send for VariableGroupedFp8Plan {}

impl Context {
    pub fn create_variable_grouped_fp8_plan(
        &self,
        stream: &Stream,
        spec: VariableGroupedFp8Spec,
    ) -> Result<VariableGroupedFp8Plan> {
        if !Arc::ptr_eq(&self.inner, stream.inner.context()) {
            return Err(Error::ContextMismatch);
        }
        self.inner.bind_to_thread()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: output is writable and the safe facade validated dimensions.
        let status = unsafe {
            mircuda_variable_grouped_fp8_create(
                i32::try_from(spec.groups)?,
                i32::try_from(spec.max_rows)?,
                i32::try_from(spec.n)?,
                i32::try_from(spec.k)?,
                stream.inner.cu_stream().cast(),
                &raw mut raw,
            )
        };
        check(status)?;
        Ok(VariableGroupedFp8Plan {
            raw: NonNull::new(raw).ok_or(Error::NullAllocation)?,
            stream: stream.inner.clone(),
            capture: capture_gate::capture_of(&stream.inner),
            spec,
        })
    }
}

impl VariableGroupedFp8Plan {
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &mut self,
        stream: &Stream,
        input: &DeviceBuffer,
        input_scales: &DeviceBuffer,
        weights: &DeviceBuffer,
        weight_scales: &DeviceBuffer,
        rows: &DeviceBuffer,
        offsets: &DeviceBuffer,
        output: &DeviceBuffer,
    ) -> Result<()> {
        self.stream.context().bind_to_thread()?;
        if !Arc::ptr_eq(&self.stream, &stream.inner) {
            return Err(Error::StreamMismatch);
        }
        for buffer in [input, input_scales, weights, weight_scales, rows, offsets, output] {
            ensure_stream(buffer, stream)?;
        }
        validate_sizes(
            self.spec,
            [input, input_scales, weights, weight_scales, rows, offsets, output],
        )?;
        // SAFETY: exact-size stream-bound buffers outlive the queued operation.
        let status = unsafe {
            mircuda_variable_grouped_fp8_execute(
                self.raw.as_ptr(),
                stream.inner.cu_stream().cast(),
                input.pointer() as *const c_void,
                input_scales.pointer() as *const f32,
                weights.pointer() as *const c_void,
                weight_scales.pointer() as *const f32,
                rows.pointer() as *const u32,
                offsets.pointer() as *const u32,
                output.pointer() as *mut c_void,
            )
        };
        check(status)
    }
}

impl Drop for VariableGroupedFp8Plan {
    fn drop(&mut self) {
        // The native destructor frees the plan's memory on its stream, which
        // must not land in a capture that did not allocate it.
        // SAFETY: this is the sole owner of the native plan, and its
        // destructor enqueues work on the plan stream only.
        unsafe {
            capture_gate::release_stream_plan(
                &self.stream,
                self.capture,
                self.raw,
                mircuda_variable_grouped_fp8_destroy,
            );
        }
    }
}

/// Scale tile edge shared by activations (`1 x 128`) and weights (`128 x 128`).
const SCALE_BLOCK: usize = 128;

fn validate_sizes(spec: VariableGroupedFp8Spec, buffers: [&DeviceBuffer; 7]) -> Result<()> {
    let f32 = size_of::<f32>();
    let metadata = product(spec.groups, size_of::<u32>())?;
    let k_blocks = spec.k / SCALE_BLOCK;
    let weights = product(product(spec.groups, spec.k)?, spec.n)?;
    let weight_scales = product(product(spec.groups, spec.n / SCALE_BLOCK)?, k_blocks)?;
    let expected = [
        product(spec.capacity_rows, spec.k)?,
        product(product(spec.capacity_rows, k_blocks)?, f32)?,
        weights,
        product(weight_scales, f32)?,
        metadata,
        metadata,
        product(product(spec.capacity_rows, spec.n)?, size_of::<u16>())?,
    ];
    if expected == buffers.map(DeviceBuffer::bytes) {
        Ok(())
    } else {
        Err(Error::InvalidMatmulBuffer)
    }
}

fn product(left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right).ok_or(Error::InvalidMatmulBuffer)
}

const fn check(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Cutlass(status))
    }
}
