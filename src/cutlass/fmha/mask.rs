use std::num::NonZeroUsize;

use crate::{Error, Result};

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

    pub(super) const fn left_tokens(self) -> Option<usize> {
        match self {
            Self::Full => None,
            Self::Sliding(tokens) => Some(tokens.get() - 1),
        }
    }
}

/// Mask applied to paged variable-length BF16 attention.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum FmhaPagedMask {
    /// Causal mask with either full or sliding left visibility.
    Causal(FmhaCausalWindow),
    /// Unmasked attention where every query attends to every key in its sequence.
    Unmasked,
}

impl FmhaPagedMask {
    pub(super) const fn native(self) -> mircuda_sys::FmhaPagedMask {
        match self {
            Self::Causal(window) => {
                mircuda_sys::FmhaPagedMask::Causal { window_size_left: window.left_tokens() }
            },
            Self::Unmasked => mircuda_sys::FmhaPagedMask::Unmasked,
        }
    }
}
