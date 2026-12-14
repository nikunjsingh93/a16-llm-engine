//! What an AMD graphics chip that shares the processor's memory does for long passes (Linux on x86-64): a part of each
//! big matrix product, while the processor does the rest. Both form the same integer sums and round alike, so the
//! results do not depend on who did what.
pub mod vk;
