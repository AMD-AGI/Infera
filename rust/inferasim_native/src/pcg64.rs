///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! numpy's default bit generator, reproduced exactly.
//!
//! `numpy.random.default_rng(seed)` is `Generator(PCG64(SeedSequence(seed)))`.
//! Both halves are specified algorithms with fixed constants (numpy promises
//! stream stability for them), so the stream can be regenerated here bit for
//! bit:
//!
//! * [`seed_sequence_state`] is `SeedSequence(seed).generate_state(n, uint64)`;
//! * [`Pcg64`] is the PCG XSL-RR 128/64 generator seeded the way
//!   `numpy.random.PCG64.__init__` seeds it;
//! * [`Pcg64::next_double`] is what `Generator.random()` returns per element,
//!   in C order.
//!
//! `tests/unit/projection/test_native_rng.py` checks the stream against numpy
//! itself for many seeds.

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;
const POOL_SIZE: usize = 4;

#[inline]
fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut value = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^= value >> XSHIFT;
    value
}

#[inline]
fn mix(x: u32, y: u32) -> u32 {
    let mut result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> XSHIFT;
    result
}

/// `SeedSequence(seed).generate_state(n_words, numpy.uint64)` for a
/// non-negative integer seed below 2^64 and no spawn key.
pub fn seed_sequence_state(seed: u64, n_words: usize) -> Vec<u64> {
    // `_coerce_to_uint32_array`: little-endian 32-bit words, at least one.
    let mut entropy = vec![seed as u32];
    if seed >> 32 != 0 {
        entropy.push((seed >> 32) as u32);
    }

    // `mix_entropy`
    let mut pool = [0u32; POOL_SIZE];
    let mut hash_const = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        let word = entropy.get(i).copied().unwrap_or(0);
        *slot = hashmix(word, &mut hash_const);
    }
    for i_src in 0..POOL_SIZE {
        for i_dst in 0..POOL_SIZE {
            if i_src != i_dst {
                let h = hashmix(pool[i_src], &mut hash_const);
                pool[i_dst] = mix(pool[i_dst], h);
            }
        }
    }
    for &word in entropy.iter().skip(POOL_SIZE) {
        for slot in pool.iter_mut() {
            let h = hashmix(word, &mut hash_const);
            *slot = mix(*slot, h);
        }
    }

    // `generate_state`: 32-bit words cycled out of the pool, then viewed as
    // little-endian 64-bit words.
    let mut hash_const = INIT_B;
    let mut words32 = Vec::with_capacity(n_words * 2);
    for i in 0..n_words * 2 {
        let mut data = pool[i % POOL_SIZE];
        data ^= hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        data = data.wrapping_mul(hash_const);
        data ^= data >> XSHIFT;
        words32.push(data);
    }
    (0..n_words)
        .map(|i| (words32[2 * i] as u64) | ((words32[2 * i + 1] as u64) << 32))
        .collect()
}

const PCG_MULTIPLIER: u128 =
    ((2_549_297_995_355_413_924u128) << 64) | 4_865_540_595_714_422_341u128;

/// PCG XSL-RR 128/64 with a per-stream increment (`pcg64` in numpy).
#[derive(Clone, Copy, Debug)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    /// `numpy.random.PCG64(seed)` for an integer seed.
    pub fn from_seed(seed: u64) -> Self {
        let s = seed_sequence_state(seed, 4);
        let initstate = ((s[0] as u128) << 64) | s[1] as u128;
        let initseq = ((s[2] as u128) << 64) | s[3] as u128;
        let mut rng = Pcg64 {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_MULTIPLIER)
            .wrapping_add(self.inc);
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((self.state >> 122) as u32)
    }

    /// The 53 random bits `Generator.random()` turns into a double:
    /// `next_double() == next_53() as f64 * 2^-53`.
    #[inline]
    pub fn next_53(&mut self) -> u64 {
        self.next_u64() >> 11
    }

    #[inline]
    pub fn next_double(&mut self) -> f64 {
        self.next_53() as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Multiplier and increment of the affine map that skips `delta`
    /// outputs: `state' = mult * state + plus`.
    pub fn jump_coefficients(&self, delta: u128) -> (u128, u128) {
        let mut probe = Pcg64 {
            state: 0,
            inc: self.inc,
        };
        probe.advance(delta);
        let plus = probe.state;
        let mut probe = Pcg64 {
            state: 1,
            inc: self.inc,
        };
        probe.advance(delta);
        (probe.state.wrapping_sub(plus), plus)
    }

    /// Apply coefficients from [`Pcg64::jump_coefficients`].
    #[inline]
    pub fn jumped(&self, coefficients: (u128, u128)) -> Pcg64 {
        Pcg64 {
            state: coefficients
                .0
                .wrapping_mul(self.state)
                .wrapping_add(coefficients.1),
            inc: self.inc,
        }
    }

    /// Skip `delta` outputs, in O(log delta) (`PCG64.advance`).
    pub fn advance(&mut self, mut delta: u128) {
        let mut acc_mult: u128 = 1;
        let mut acc_plus: u128 = 0;
        let mut cur_mult = PCG_MULTIPLIER;
        let mut cur_plus = self.inc;
        while delta > 0 {
            if delta & 1 == 1 {
                acc_mult = acc_mult.wrapping_mul(cur_mult);
                acc_plus = acc_plus.wrapping_mul(cur_mult).wrapping_add(cur_plus);
            }
            cur_plus = cur_mult.wrapping_add(1).wrapping_mul(cur_plus);
            cur_mult = cur_mult.wrapping_mul(cur_mult);
            delta >>= 1;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advance_matches_stepping() {
        for seed in [0u64, 1, 1234, 1 << 40] {
            for skip in [0u128, 1, 2, 3, 17, 1000, 65_537] {
                let mut stepped = Pcg64::from_seed(seed);
                for _ in 0..skip {
                    stepped.next_u64();
                }
                let mut jumped = Pcg64::from_seed(seed);
                jumped.advance(skip);
                for _ in 0..8 {
                    assert_eq!(stepped.next_u64(), jumped.next_u64(), "{seed} {skip}");
                }
            }
        }
    }

    #[test]
    fn jump_coefficients_match_advance() {
        for seed in [0u64, 7, 1234] {
            for delta in [1u128, 32, 256, 257, 1000] {
                let base = Pcg64::from_seed(seed);
                let coefficients = base.jump_coefficients(delta);
                let mut expected = base;
                expected.advance(delta);
                let mut got = base.jumped(coefficients);
                for _ in 0..4 {
                    assert_eq!(expected.next_u64(), got.next_u64());
                }
            }
        }
    }

    #[test]
    fn doubles_are_in_unit_interval() {
        let mut rng = Pcg64::from_seed(42);
        for _ in 0..10_000 {
            let x = rng.next_double();
            assert!((0.0..1.0).contains(&x));
        }
    }
}
