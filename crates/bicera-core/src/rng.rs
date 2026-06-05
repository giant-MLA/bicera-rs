//! Deterministic random number generation for reproducible simulations.

use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};

/// A deterministic wrapper around [`StdRng`]. Identical seeds produce
/// identical streams, which is essential for replaying matches.
#[derive(Clone, Debug)]
pub struct DeterministicRng {
    inner: StdRng,
}

impl DeterministicRng {
    /// Build a new RNG from a 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        Self { inner: StdRng::seed_from_u64(seed) }
    }

    /// Build a new RNG from raw entropy (NOT deterministic).
    pub fn from_entropy() -> Self {
        Self { inner: StdRng::from_entropy() }
    }

    /// Split the RNG into two child RNGs, deterministically derived from
    /// the parent. Useful when a sub-component needs an independent stream.
    pub fn fork(&mut self, tag: u64) -> Self {
        let seed = self.next_u64() ^ tag;
        Self::from_seed(seed)
    }

    /// Internal access.
    pub fn inner_mut(&mut self) -> &mut StdRng {
        &mut self.inner
    }
}

impl RngCore for DeterministicRng {
    fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }
    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.inner.fill_bytes(dest);
    }
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
        self.inner.try_fill_bytes(dest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    #[test]
    fn seeds_are_deterministic() {
        let mut a = DeterministicRng::from_seed(42);
        let mut b = DeterministicRng::from_seed(42);
        let xs: Vec<u32> = (0..8).map(|_| a.gen()).collect();
        let ys: Vec<u32> = (0..8).map(|_| b.gen()).collect();
        assert_eq!(xs, ys);
    }

    #[test]
    fn fork_produces_independent_streams() {
        let mut parent = DeterministicRng::from_seed(1);
        let mut a = parent.fork(0);
        let mut b = parent.fork(1);
        assert_ne!(a.next_u64(), b.next_u64());
    }
}
