//! Optimised AVX512 implementation for packed vectors of MontyFields31 elements.
//!
//! We check that this compiles to the expected assembly code in: https://godbolt.org/z/Mz1WGYKWe

use alloc::vec::Vec;
use core::arch::asm;
use core::arch::x86_64::{self, __m128i, __m256i, __m512i, __mmask8, __mmask16};
use core::array;
use core::hint::unreachable_unchecked;
use core::iter::{Product, Sum};
use core::mem::transmute;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use p3_field::interleave::{interleave_u32, interleave_u64, interleave_u128, interleave_u256};
use p3_field::op_assign_macros::{
    impl_add_assign, impl_add_base_field, impl_div_methods, impl_mul_base_field, impl_mul_methods,
    impl_packed_field_div, impl_packed_value, impl_rng, impl_sub_assign, impl_sub_base_field,
    impl_sum_prod_base_field, ring_sum,
};
use p3_field::{
    Algebra, Field, InjectiveMonomial, PackedField, PackedFieldPow2, PackedValue,
    PermutationMonomial, PrimeCharacteristicRing, impl_packed_field_pow_2, mm512_mod_add,
    mm512_mod_sub,
};
use p3_util::zero_vec_from_base;
use rand::distr::{Distribution, StandardUniform};
use rand::{Rng, RngExt};

use crate::{
    BinomialExtensionData, FieldParameters, MontyField31, PackedMontyParameters,
    RelativelyPrimePower, halve_avx512,
};

const WIDTH: usize = 16;

pub trait MontyParametersAVX512 {
    const PACKED_P: __m512i;
    const PACKED_MU: __m512i;
}

const EVENS: __mmask16 = 0b0101010101010101;
const EVENS_8: __mmask8 = 0b01010101;

/// Vectorized AVX-512F implementation of `MontyField31` arithmetic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)] // Needed to make `transmute`s safe.
#[must_use]
pub struct PackedMontyField31AVX512<PMP: PackedMontyParameters>(pub [MontyField31<PMP>; WIDTH]);

impl<PMP: PackedMontyParameters> PackedMontyField31AVX512<PMP> {
    #[inline]
    #[must_use]
    /// Get an arch-specific vector representing the packed values.
    pub(crate) fn to_vector(self) -> __m512i {
        unsafe {
            // Safety: `MontyField31` is `repr(transparent)` so it can be transmuted to `u32`. It
            // follows that `[MontyField31; WIDTH]` can be transmuted to `[u32; WIDTH]`, which can be
            // transmuted to `__m512i`, since arrays are guaranteed to be contiguous in memory.
            // Finally `PackedMontyField31AVX512` is `repr(transparent)` so it can be transmuted to
            // `[MontyField31; WIDTH]`.
            transmute(self)
        }
    }

    #[inline]
    /// Make a packed field vector from an arch-specific vector.
    ///
    /// SAFETY: The caller must ensure that each element of `vector` represents a valid
    /// `MontyField31`. In particular, each element of vector must be in `0..=P`.
    pub(crate) unsafe fn from_vector(vector: __m512i) -> Self {
        unsafe {
            // Safety: It is up to the user to ensure that elements of `vector` represent valid
            // `MontyField31` values. We must only reason about memory representations. `__m512i` can be
            // transmuted to `[u32; WIDTH]` (since arrays elements are contiguous in memory), which can
            // be transmuted to `[MontyField31; WIDTH]` (since `MontyField31` is `repr(transparent)`), which
            // in turn can be transmuted to `PackedMontyField31AVX512` (since `PackedMontyField31AVX512` is also
            // `repr(transparent)`).
            transmute(vector)
        }
    }

    /// Copy `value` to all positions in a packed vector. This is the same as
    /// `From<MontyField31>::from`, but `const`.
    #[inline]
    const fn broadcast(value: MontyField31<PMP>) -> Self {
        Self([value; WIDTH])
    }
}

impl<PMP: PackedMontyParameters> From<MontyField31<PMP>> for PackedMontyField31AVX512<PMP> {
    #[inline]
    fn from(value: MontyField31<PMP>) -> Self {
        Self::broadcast(value)
    }
}

impl<PMP: PackedMontyParameters> Add for PackedMontyField31AVX512<PMP> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let lhs = self.to_vector();
        let rhs = rhs.to_vector();
        let res = mm512_mod_add(lhs, rhs, PMP::PACKED_P);
        unsafe {
            // Safety: `add` returns values in canonical form when given values in canonical form.
            Self::from_vector(res)
        }
    }
}

impl<PMP: PackedMontyParameters> Sub for PackedMontyField31AVX512<PMP> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let lhs = self.to_vector();
        let rhs = rhs.to_vector();
        let res = mm512_mod_sub(lhs, rhs, PMP::PACKED_P);
        unsafe {
            // Safety: `mm512_mod_sub` returns values in canonical form when given values in canonical form.
            Self::from_vector(res)
        }
    }
}

impl<PMP: PackedMontyParameters> Neg for PackedMontyField31AVX512<PMP> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let val = self.to_vector();
        let res = neg::<PMP>(val);
        unsafe {
            // Safety: `neg` returns values in canonical form when given values in canonical form.
            Self::from_vector(res)
        }
    }
}

impl<PMP: PackedMontyParameters> Mul for PackedMontyField31AVX512<PMP> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let lhs = self.to_vector();
        let rhs = rhs.to_vector();
        let res = mul::<PMP>(lhs, rhs);
        unsafe {
            // Safety: `mul` returns values in canonical form when given values in canonical form.
            Self::from_vector(res)
        }
    }
}

impl_add_assign!(PackedMontyField31AVX512, (PackedMontyParameters, PMP));
impl_sub_assign!(PackedMontyField31AVX512, (PackedMontyParameters, PMP));
impl_mul_methods!(PackedMontyField31AVX512, (FieldParameters, FP));
ring_sum!(PackedMontyField31AVX512, (FieldParameters, FP));
impl_rng!(PackedMontyField31AVX512, (PackedMontyParameters, PMP));

impl<FP: FieldParameters> PrimeCharacteristicRing for PackedMontyField31AVX512<FP> {
    type PrimeSubfield = MontyField31<FP>;

    const ZERO: Self = Self::broadcast(MontyField31::ZERO);
    const ONE: Self = Self::broadcast(MontyField31::ONE);
    const TWO: Self = Self::broadcast(MontyField31::TWO);
    const NEG_ONE: Self = Self::broadcast(MontyField31::NEG_ONE);

    #[inline]
    fn from_prime_subfield(f: Self::PrimeSubfield) -> Self {
        f.into()
    }

    #[inline]
    fn halve(&self) -> Self {
        let val = self.to_vector();
        let halved = halve_avx512::<FP>(val);
        unsafe {
            // Safety: `halve_avx512` returns values in canonical form when given values in canonical form.
            Self::from_vector(halved)
        }
    }

    #[inline(always)]
    fn zero_vec(len: usize) -> Vec<Self> {
        // SAFETY: this is a repr(transparent) wrapper around an array.
        unsafe { zero_vec_from_base(len, MontyField31::<FP>::zero_vec) }
    }

    #[inline]
    fn cube(&self) -> Self {
        let val = self.to_vector();
        unsafe {
            // Safety: `apply_func_to_even_odd` returns values in canonical form when given values in canonical form.
            let res = apply_func_to_even_odd::<FP>(val, packed_exp_3::<FP>);
            Self::from_vector(res)
        }
    }

    #[inline]
    fn xor(&self, rhs: &Self) -> Self {
        let lhs = self.to_vector();
        let rhs = rhs.to_vector();
        let res = xor::<FP>(lhs, rhs);
        unsafe {
            // Safety: `xor` returns values in canonical form when given values in canonical form.
            Self::from_vector(res)
        }
    }

    #[inline]
    fn andn(&self, rhs: &Self) -> Self {
        let lhs = self.to_vector();
        let rhs = rhs.to_vector();
        let res = andn::<FP>(lhs, rhs);
        unsafe {
            // Safety: `andn` returns values in canonical form when given values in canonical form.
            Self::from_vector(res)
        }
    }

    #[inline(always)]
    fn exp_const_u64<const POWER: u64>(&self) -> Self {
        // We provide specialised code for the powers 3, 5, 7 as these turn up regularly.
        // The other powers could be specialised similarly but we ignore this for now.
        // These ideas could also be used to speed up the more generic exp_u64.
        match POWER {
            0 => Self::ONE,
            1 => *self,
            2 => self.square(),
            3 => self.cube(),
            4 => self.square().square(),
            5 => {
                let val = self.to_vector();
                unsafe {
                    // Safety: `apply_func_to_even_odd` returns values in canonical form when given values in canonical form.
                    let res = apply_func_to_even_odd::<FP>(val, packed_exp_5::<FP>);
                    Self::from_vector(res)
                }
            }
            6 => self.square().cube(),
            7 => {
                let val = self.to_vector();
                unsafe {
                    // Safety: `apply_func_to_even_odd` returns values in canonical form when given values in canonical form.
                    let res = apply_func_to_even_odd::<FP>(val, packed_exp_7::<FP>);
                    Self::from_vector(res)
                }
            }
            _ => self.exp_u64(POWER),
        }
    }

    #[inline(always)]
    fn dot_product<const N: usize>(u: &[Self; N], v: &[Self; N]) -> Self {
        general_dot_product::<_, _, _, N>(u, v)
    }
}

impl_add_base_field!(
    PackedMontyField31AVX512,
    MontyField31,
    (PackedMontyParameters, PMP)
);
impl_sub_base_field!(
    PackedMontyField31AVX512,
    MontyField31,
    (PackedMontyParameters, PMP)
);
impl_mul_base_field!(
    PackedMontyField31AVX512,
    MontyField31,
    (PackedMontyParameters, PMP)
);
impl_div_methods!(
    PackedMontyField31AVX512,
    MontyField31,
    (FieldParameters, FP)
);
impl_packed_field_div!(PackedMontyField31AVX512, (FieldParameters, FP));
impl_sum_prod_base_field!(
    PackedMontyField31AVX512,
    MontyField31,
    (FieldParameters, FP)
);

impl<FP: FieldParameters> Algebra<MontyField31<FP>> for PackedMontyField31AVX512<FP> {
    // Benchmarked on AVX-512 (BabyBear): chunk=4 ≈ 47ns, chunk=8 ≈ 49ns, chunk=2 ≈ 61ns.
    const BATCHED_LC_CHUNK: usize = 4;

    #[inline(always)]
    fn mixed_dot_product<const N: usize>(a: &[Self; N], f: &[MontyField31<FP>; N]) -> Self {
        general_dot_product::<_, _, _, N>(a, f)
    }
}

impl<FP: FieldParameters + RelativelyPrimePower<D>, const D: u64> InjectiveMonomial<D>
    for PackedMontyField31AVX512<FP>
{
}

impl<FP: FieldParameters + RelativelyPrimePower<D>, const D: u64> PermutationMonomial<D>
    for PackedMontyField31AVX512<FP>
{
    fn injective_exp_root_n(&self) -> Self {
        FP::exp_root_d(*self)
    }
}

/// No-op. Prevents the compiler from deducing the value of the vector.
///
/// Similar to `core::hint::black_box`, it can be used to stop the compiler applying undesirable
/// "optimizations". Unlike the built-in `black_box`, it does not force the value to be written to
/// and then read from the stack.
#[inline]
#[must_use]
fn confuse_compiler(x: __m512i) -> __m512i {
    let y;
    unsafe {
        asm!(
            "/*{0}*/",
            inlateout(zmm_reg) x => y,
            options(nomem, nostack, preserves_flags, pure),
        );
        // Below tells the compiler the semantics of this so it can still do constant folding, etc.
        // You may ask, doesn't it defeat the point of the inline asm block to tell the compiler
        // what it does? The answer is that we still inhibit the transform we want to avoid, so
        // apparently not. Idk, LLVM works in mysterious ways.
        if transmute::<__m512i, [u32; 16]>(x) != transmute::<__m512i, [u32; 16]>(y) {
            unreachable_unchecked();
        }
    }
    y
}

/// No-op. Prevents the compiler from deducing the value of the vector.
///
/// A variant of [`confuse_compiler`] for use with `__m256i` vectors.
///
/// Similar to `core::hint::black_box`, it can be used to stop the compiler applying undesirable
/// "optimizations". Unlike the built-in `black_box`, it does not force the value to be written to
/// and then read from the stack.
#[inline]
#[must_use]
fn confuse_compiler_256(x: __m256i) -> __m256i {
    let y;
    unsafe {
        asm!(
            "/*{0}*/",
            inlateout(ymm_reg) x => y,
            options(nomem, nostack, preserves_flags, pure),
        );
        // Below tells the compiler the semantics of this so it can still do constant folding, etc.
        // You may ask, doesn't it defeat the point of the inline asm block to tell the compiler
        // what it does? The answer is that we still inhibit the transform we want to avoid, so
        // apparently not. Idk, LLVM works in mysterious ways.
        if transmute::<__m256i, [u32; 8]>(x) != transmute::<__m256i, [u32; 8]>(y) {
            unreachable_unchecked();
        }
    }
    y
}

// MONTGOMERY MULTIPLICATION
//   This implementation is based on [1] but with minor changes. The reduction is as follows:
//
// Constants: P < 2^31
//            B = 2^32
//            μ = P^-1 mod B
// Input: 0 <= C < P B
// Output: 0 <= R < P such that R = C B^-1 (mod P)
//   1. Q := μ C mod B
//   2. D := (C - Q P) / B
//   3. R := if D < 0 then D + P else D
//
// We first show that the division in step 2. is exact. It suffices to show that C = Q P (mod B). By
// definition of Q and μ, we have Q P = μ C P = P^-1 C P = C (mod B). We also have
// C - Q P = C (mod P), so thus D = C B^-1 (mod P).
//
// It remains to show that R is in the correct range. It suffices to show that -P <= D < P. We know
// that 0 <= C < P B and 0 <= Q P < P B. Then -P B < C - QP < P B and -P < D < P, as desired.
//
// [1] Modern Computer Arithmetic, Richard Brent and Paul Zimmermann, Cambridge University Press,
//     2010, algorithm 2.7.

/// Perform a partial Montgomery reduction on each 64 bit element.
/// Input must lie in {0, ..., 2^32P}.
/// The output will lie in {-P, ..., P} and be stored in the upper 32 bits.
#[inline]
#[must_use]
fn partial_monty_red_unsigned_to_signed<MPAVX512: MontyParametersAVX512>(
    input: __m512i,
) -> __m512i {
    unsafe {
        // We throw a confuse compiler here to prevent the compiler from
        // using vpmullq instead of vpmuludq in the computations for q_p.
        // vpmullq has both higher latency and lower throughput.
        let q = confuse_compiler(x86_64::_mm512_mul_epu32(input, MPAVX512::PACKED_MU));
        let q_p = x86_64::_mm512_mul_epu32(q, MPAVX512::PACKED_P);

        // This could equivalently be _mm512_sub_epi64
        x86_64::_mm512_sub_epi32(input, q_p)
    }
}

/// Perform a partial Montgomery reduction on each 64 bit element.
/// Input must lie in {-2^{31}P, ..., 2^31P}.
/// The output will lie in {-P, ..., P} and be stored in the upper 32 bits.
#[inline]
#[must_use]
fn partial_monty_red_signed_to_signed<MPAVX512: MontyParametersAVX512>(input: __m512i) -> __m512i {
    unsafe {
        // We throw a confuse compiler here to prevent the compiler from
        // using vpmullq instead of vpmuludq in the computations for q_p.
        // vpmullq has both higher latency and lower throughput.
        let q = confuse_compiler(x86_64::_mm512_mul_epi32(input, MPAVX512::PACKED_MU));
        let q_p = x86_64::_mm512_mul_epi32(q, MPAVX512::PACKED_P);

        // This could equivalently be _mm512_sub_epi64
        x86_64::_mm512_sub_epi32(input, q_p)
    }
}

/// Viewing the input as a vector of 16 `u32`s, copy the odd elements into the even elements below
/// them. In other words, for all `0 <= i < 8`, set the even elements according to
/// `res[2 * i] := a[2 * i + 1]`, and the odd elements according to
/// `res[2 * i + 1] := a[2 * i + 1]`.
#[inline]
#[must_use]
fn movehdup_epi32(a: __m512i) -> __m512i {
    // The instruction is only available in the floating-point flavor; this distinction is only for
    // historical reasons and no longer matters. We cast to floats, do the thing, and cast back.
    unsafe {
        x86_64::_mm512_castps_si512(x86_64::_mm512_movehdup_ps(x86_64::_mm512_castsi512_ps(a)))
    }
}

/// Viewing the input as a vector of 8 `u32`s, copy the odd elements into the even elements below
/// them. In other words, for all `0 <= i < 4`, set the even elements according to
/// `res[2 * i] := a[2 * i + 1]`, and the odd elements according to
/// `res[2 * i + 1] := a[2 * i + 1]`.
#[inline]
#[must_use]
fn movehdup_epi32_256(a: __m256i) -> __m256i {
    // The instruction is only available in the floating-point flavor; this distinction is only for
    // historical reasons and no longer matters. We cast to floats, do the thing, and cast back.
    unsafe {
        x86_64::_mm256_castps_si256(x86_64::_mm256_movehdup_ps(x86_64::_mm256_castsi256_ps(a)))
    }
}

/// Viewing `a` as a vector of 16 `u32`s, copy the odd elements into the even elements below them,
/// then merge with `src` according to the mask provided. In other words, for all `0 <= i < 8`, set
/// the even elements according to `res[2 * i] := if k[2 * i] { a[2 * i + 1] } else { src[2 * i] }`,
/// and the odd elements according to
/// `res[2 * i + 1] := if k[2 * i + 1] { a[2 * i + 1] } else { src[2 * i + 1] }`.
#[inline]
#[must_use]
fn mask_movehdup_epi32(src: __m512i, k: __mmask16, a: __m512i) -> __m512i {
    // The instruction is only available in the floating-point flavor; this distinction is only for
    // historical reasons and no longer matters.

    // While we can write this using intrinsics, when inlined, the intrinsic often compiles
    // to a vpermt2ps which has worse latency, see https://godbolt.org/z/489aaPhz3.
    // Hence we use inline assembly to force the compiler to do the right thing.
    unsafe {
        let dst: __m512i;
        asm!(
            "vmovshdup {src_dst}{{{k}}}, {a}",
            src_dst = inlateout(zmm_reg) src => dst,
            k = in(kreg) k,
            a = in(zmm_reg) a,
            options(nomem, nostack, preserves_flags, pure),
        );
        dst
    }
}

/// Viewing `a` as a vector of 8 `u32`s, copy the odd elements into the even elements below them,
/// then merge with `src` according to the mask provided. In other words, for all `0 <= i < 4`, set
/// the even elements according to `res[2 * i] := if k[2 * i] { a[2 * i + 1] } else { src[2 * i] }`,
/// and the odd elements according to
/// `res[2 * i + 1] := if k[2 * i + 1] { a[2 * i + 1] } else { src[2 * i + 1] }`.
#[inline]
#[must_use]
fn mask_movehdup_epi32_256(src: __m256i, k: __mmask8, a: __m256i) -> __m256i {
    // The instruction is only available in the floating-point flavor; this distinction is only for
    // historical reasons and no longer matters.

    // While we can write this using intrinsics, when inlined, the intrinsic often compiles
    // to a vpermt2ps which has worse latency, see https://godbolt.org/z/489aaPhz3.
    // Hence we use inline assembly to force the compiler to do the right thing.
    unsafe {
        let dst: __m256i;
        asm!(
            "vmovshdup {src_dst}{{{k}}}, {a}",
            src_dst = inlateout(ymm_reg) src => dst,
            k = in(kreg) k,
            a = in(ymm_reg) a,
            options(nomem, nostack, preserves_flags, pure),
        );
        dst
    }
}

/// Multiply a vector of unsigned field elements return a vector of unsigned field elements lying in [0, P).
///
/// Note that the input does not need to be in canonical form but must satisfy
/// the bound `lhs * rhs < 2^32 * P`. If this bound is not satisfied, the result
/// is undefined.
#[inline]
#[must_use]
fn mul<MPAVX512: MontyParametersAVX512>(lhs: __m512i, rhs: __m512i) -> __m512i {
    // We want this to compile to:
    //      vmovshdup  lhs_odd, lhs
    //      vmovshdup  rhs_odd, rhs
    //      vpmuludq   prod_evn, lhs, rhs
    //      vpmuludq   prod_hi, lhs_odd, rhs_odd
    //      vpmuludq   q_evn, prod_evn, MU
    //      vpmuludq   q_odd, prod_hi, MU
    //      vmovshdup  prod_hi{EVENS}, prod_evn
    //      vpmuludq   q_p_evn, q_evn, P
    //      vpmuludq   q_p_hi, q_odd, P
    //      vmovshdup  q_p_hi{EVENS}, q_p_evn
    //      vpcmpltud  underflow, prod_hi, q_p_hi
    //      vpsubd     res, prod_hi, q_p_hi
    //      vpaddd     res{underflow}, res, P
    // throughput: 6.5 cyc/vec (2.46 els/cyc)
    // latency: 21 cyc
    unsafe {
        // `vpmuludq` only reads the even doublewords, so when we pass `lhs` and `rhs` directly we
        // get the eight products at even positions.
        let lhs_evn = lhs;
        let rhs_evn = rhs;

        // Copy the odd doublewords into even positions to compute the eight products at odd
        // positions.
        // NB: The odd doublewords are ignored by `vpmuludq`, so we have a lot of choices for how to
        // do this; `vmovshdup` is nice because it runs on a memory port if the operand is in
        // memory, thus improving our throughput.
        let lhs_odd = movehdup_epi32(lhs);
        let rhs_odd = movehdup_epi32(rhs);

        let prod_evn = x86_64::_mm512_mul_epu32(lhs_evn, rhs_evn);
        let prod_odd = x86_64::_mm512_mul_epu32(lhs_odd, rhs_odd);

        // We throw a confuse compiler here to prevent the compiler from
        // using vpmullq instead of vpmuludq in the computations for q_p.
        // vpmullq has both higher latency and lower throughput.
        let q_evn = confuse_compiler(x86_64::_mm512_mul_epu32(prod_evn, MPAVX512::PACKED_MU));
        let q_odd = confuse_compiler(x86_64::_mm512_mul_epu32(prod_odd, MPAVX512::PACKED_MU));

        // Get all the high halves as one vector: this is `(lhs * rhs) >> 32`.
        // NB: `vpermt2d` may feel like a more intuitive choice here, but it has much higher
        // latency.
        let prod_hi = mask_movehdup_epi32(prod_odd, EVENS, prod_evn);

        // Normally we'd want to mask to perform % 2**32, but the instruction below only reads the
        // low 32 bits anyway.
        let q_p_evn = x86_64::_mm512_mul_epu32(q_evn, MPAVX512::PACKED_P);
        let q_p_odd = x86_64::_mm512_mul_epu32(q_odd, MPAVX512::PACKED_P);

        // We can ignore all the low halves of `q_p` as they cancel out. Get all the high halves as
        // one vector.
        let q_p_hi = mask_movehdup_epi32(q_p_odd, EVENS, q_p_evn);

        // Subtraction `prod_hi - q_p_hi` modulo `P`.
        // NB: Normally we'd `vpaddd P` and take the `vpminud`, but `vpminud` runs on port 0, which
        // is already under a lot of pressure performing multiplications. To relieve this pressure,
        // we check for underflow to generate a mask, and then conditionally add `P`. The underflow
        // check runs on port 5, increasing our throughput, although it does cost us an additional
        // cycle of latency.
        let underflow = x86_64::_mm512_cmplt_epu32_mask(prod_hi, q_p_hi);
        let t = x86_64::_mm512_sub_epi32(prod_hi, q_p_hi);
        x86_64::_mm512_mask_add_epi32(t, underflow, t, MPAVX512::PACKED_P)
    }
}

/// Multiply a vector of unsigned field elements by a single field element.
///
/// Return a vector of unsigned field elements lying in [0, P).
///
/// Note that the input does not need to be in canonical form but must satisfy
/// the bound `lhs * rhs < 2^32 * P`. If this bound is not satisfied, the result
/// is undefined.
#[inline]
#[must_use]
fn mul_256<MPAVX512: MontyParametersAVX512>(lhs: __m256i, rhs: i32) -> __m256i {
    unsafe {
        let lhs_evn = lhs;
        let rhs = x86_64::_mm256_set1_epi32(rhs);
        let lhs_odd = movehdup_epi32_256(lhs);

        let prod_evn = x86_64::_mm256_mul_epu32(lhs_evn, rhs);
        let prod_odd = x86_64::_mm256_mul_epu32(lhs_odd, rhs);

        let mu_256 = x86_64::_mm512_castsi512_si256(MPAVX512::PACKED_MU);
        let q_evn = confuse_compiler_256(x86_64::_mm256_mul_epu32(prod_evn, mu_256));
        let q_odd = confuse_compiler_256(x86_64::_mm256_mul_epu32(prod_odd, mu_256));

        let prod_hi = mask_movehdup_epi32_256(prod_odd, EVENS_8, prod_evn);

        let p_256 = x86_64::_mm512_castsi512_si256(MPAVX512::PACKED_P);
        let q_p_evn = x86_64::_mm256_mul_epu32(q_evn, p_256);
        let q_p_odd = x86_64::_mm256_mul_epu32(q_odd, p_256);

        let q_p_hi = mask_movehdup_epi32_256(q_p_odd, EVENS_8, q_p_evn);

        let underflow = x86_64::_mm256_cmplt_epu32_mask(prod_hi, q_p_hi);
        let t = x86_64::_mm256_sub_epi32(prod_hi, q_p_hi);
        x86_64::_mm256_mask_add_epi32(t, underflow, t, p_256)
    }
}

/// Montgomery-reduce eight 64-bit accumulators in `[0, 2 * 2^32 * P)` to canonical
/// field elements in `[0, P)`, placed in the odd 32-bit lanes `[1, 3, ..., 15]`.
///
/// The even 32-bit lanes of the returned vector are unspecified.
/// Uses pure AVX-512F instructions (no AVX-512VL dependency).
#[inline(always)]
#[must_use]
fn monty_red_64_to_odd32<MPAVX512: MontyParametersAVX512>(dot: __m512i) -> __m512i {
    unsafe {
        let q = confuse_compiler(x86_64::_mm512_mul_epu32(dot, MPAVX512::PACKED_MU));
        let q_p = x86_64::_mm512_mul_epu32(q, MPAVX512::PACKED_P);

        // Reduce odd 32-bit lanes (`dot >> 32` in `[0, 2P)`) to `[0, P)`.
        let dot_sub = x86_64::_mm512_sub_epi32(dot, MPAVX512::PACKED_P);
        let dot_prime = x86_64::_mm512_min_epu32(dot, dot_sub);

        // Exact division `(dot' - q*P) / 2^32 == dot'_hi - q_p_hi` holds with no borrow from
        // the low 32 bits because `q*P ≡ dot_lo (mod 2^32)`.
        let t = x86_64::_mm512_sub_epi32(dot_prime, q_p);
        let corr = x86_64::_mm512_add_epi32(t, MPAVX512::PACKED_P);
        x86_64::_mm512_min_epu32(t, corr)
    }
}

/// Montgomery-reduce four 64-bit accumulators in `[0, 2 * 2^32 * P)` to canonical
/// field elements in `[0, P)`, placed in the odd 32-bit lanes `[1, 3, 5, 7]`.
///
/// Uses pure AVX2 instructions (no AVX-512VL dependency).
#[inline(always)]
#[must_use]
fn monty_red_64_to_odd32_256<MPAVX512: MontyParametersAVX512>(dot: __m256i) -> __m256i {
    unsafe {
        let mu = x86_64::_mm512_castsi512_si256(MPAVX512::PACKED_MU);
        let p = x86_64::_mm512_castsi512_si256(MPAVX512::PACKED_P);
        let q = confuse_compiler_256(x86_64::_mm256_mul_epu32(dot, mu));
        let q_p = x86_64::_mm256_mul_epu32(q, p);

        let dot_sub = x86_64::_mm256_sub_epi32(dot, p);
        let dot_prime = x86_64::_mm256_min_epu32(dot, dot_sub);

        let t = x86_64::_mm256_sub_epi32(dot_prime, q_p);
        let corr = x86_64::_mm256_add_epi32(t, p);
        x86_64::_mm256_min_epu32(t, corr)
    }
}

/// Fold `2^32 * P` out of eight 64-bit accumulators in `[0, 2 * 2^32 * P)`, returning
/// values in `[0, 2^32 * P)` with low 32 bits unchanged (2-cycle latency via `vpminuq`).
#[inline(always)]
#[must_use]
fn fold_wide_min<MPAVX512: MontyParametersAVX512>(acc: __m512i) -> __m512i {
    unsafe {
        let shifted_p = x86_64::_mm512_slli_epi64::<32>(MPAVX512::PACKED_P);
        let sub = x86_64::_mm512_sub_epi64(acc, shifted_p);
        x86_64::_mm512_min_epu64(acc, sub)
    }
}

/// Load 4 `MontyField31` elements into a 128-bit vector with no scalar-to-vector stack traffic.
#[inline(always)]
unsafe fn load_4_epi32<FP: FieldParameters>(a: &[MontyField31<FP>]) -> __m128i {
    debug_assert!(a.len() >= 4);
    unsafe { x86_64::_mm_loadu_si128(a.as_ptr().cast()) }
}

/// Store 4 `u32` lanes from a 128-bit vector directly into `res`.
#[inline(always)]
unsafe fn store_4_epi32<FP: FieldParameters>(v: __m128i, res: &mut [MontyField31<FP>]) {
    debug_assert!(res.len() >= 4);
    unsafe { x86_64::_mm_storeu_si128(res.as_mut_ptr().cast(), v) };
}

/// Load 5 `MontyField31` elements into lanes `0..5` of a zero-extended 512-bit vector
/// without scalar-to-vector store-to-load forwarding stalls.
#[inline(always)]
unsafe fn load_5_epi32<FP: FieldParameters>(a: &[MontyField31<FP>]) -> __m512i {
    debug_assert!(a.len() >= 5);
    unsafe {
        let lo = x86_64::_mm_loadu_si128(a.as_ptr().cast());
        let hi = x86_64::_mm_cvtsi32_si128(a[4].value as i32);
        let v256 = x86_64::_mm256_inserti128_si256::<1>(x86_64::_mm256_castsi128_si256(lo), hi);
        x86_64::_mm512_zextsi256_si512(v256)
    }
}

/// Store the low 5 `u32` lanes of a 512-bit vector into `res` without stack round-trips.
#[inline(always)]
unsafe fn store_5_epi32<FP: FieldParameters>(v: __m512i, res: &mut [MontyField31<FP>]) {
    debug_assert!(res.len() >= 5);
    unsafe {
        let v256 = x86_64::_mm512_castsi512_si256(v);
        x86_64::_mm_storeu_si128(
            res.as_mut_ptr().cast(),
            x86_64::_mm256_castsi256_si128(v256),
        );
        let hi = x86_64::_mm256_extracti128_si256::<1>(v256);
        res[4] = MontyField31::new_monty(x86_64::_mm_cvtsi128_si32(hi) as u32);
    }
}

/// Load 8 `MontyField31` elements into lanes `0..8` of a zero-extended 512-bit vector.
#[inline(always)]
unsafe fn load_8_epi32<FP: FieldParameters>(a: &[MontyField31<FP>]) -> __m512i {
    debug_assert!(a.len() >= 8);
    unsafe {
        let v256 = x86_64::_mm256_loadu_si256(a.as_ptr().cast());
        x86_64::_mm512_zextsi256_si512(v256)
    }
}

/// Store the low 8 `u32` lanes of a 512-bit vector directly into `res`.
#[inline(always)]
unsafe fn store_8_epi32<FP: FieldParameters>(v: __m512i, res: &mut [MontyField31<FP>]) {
    debug_assert!(res.len() >= 8);
    unsafe {
        x86_64::_mm256_storeu_si256(res.as_mut_ptr().cast(), x86_64::_mm512_castsi512_si256(v));
    }
}

/// Compute the elementary arithmetic generalization of `xor`, namely `xor(l, r) = l + r - 2lr` of
/// vectors in canonical form.
///
/// Inputs are assumed to be in canonical form, if the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn xor<MPAVX512: MontyParametersAVX512>(lhs: __m512i, rhs: __m512i) -> __m512i {
    // Refactor the expression as r + 2l(1/2 - r). As MONTY_CONSTANT = 2^32, the internal
    // representation 1/2 is 2^31 mod P so the product in the above expression is represented
    // as 2l(2^31 - r). As 0 < 2l, 2^31 - r < 2^32 and 2l(2^31 - r) < 2^32P, we can compute
    // the factors as 32 bit integers and then multiply and monty reduce as usual.
    //
    // We want this to compile to:
    //      vpaddd     lhs_double, lhs, lhs
    //      vpsubd     sub_rhs, (1 << 31), rhs
    //      vmovshdup  lhs_odd, lhs_double
    //      vmovshdup  rhs_odd, sub_rhs
    //      vpmuludq   prod_evn, lhs_double, sub_rhs
    //      vpmuludq   prod_hi, lhs_odd, rhs_odd
    //      vpmuludq   q_evn, prod_evn, MU
    //      vpmuludq   q_odd, prod_hi, MU
    //      vmovshdup  prod_hi{EVENS}, prod_evn
    //      vpmuludq   q_p_evn, q_evn, P
    //      vpmuludq   q_p_hi, q_odd, P
    //      vmovshdup  q_p_hi{EVENS}, q_p_evn
    //      vpcmpltud  underflow, prod_hi, q_p_hi
    //      vpsubd     res, prod_hi, q_p_hi
    //      vpaddd     res{underflow}, res, P
    //      vpaddd     sum,        rhs,   t
    //      vpsubd     sum_corr,   sum,   pos_neg_P
    //      vpminud    res,        sum,   sum_corr
    // throughput: 9 cyc/vec (1.77 els/cyc)
    // latency: 25 cyc
    unsafe {
        // 0 <= 2*lhs < 2P
        let double_lhs = x86_64::_mm512_add_epi32(lhs, lhs);

        // Note that 2^31 is represented as an i32 as (-2^31).
        // Compiler should realise this is a constant.
        let half = x86_64::_mm512_set1_epi32(-1 << 31);

        // 0 < 2^31 - rhs < 2^31
        let half_sub_rhs = x86_64::_mm512_sub_epi32(half, rhs);

        // 2*lhs (2^31 - rhs) < 2P 2^31 < 2^32P so we can use the multiplication function.
        let mul_res = mul::<MPAVX512>(double_lhs, half_sub_rhs);

        // Unfortunately, AVX512 has no equivalent of vpsignd so we can't do the same
        // signed_add trick as in the AVX2 case. Instead we get a reduced value from mul
        // and add on rhs in the standard way.
        mm512_mod_add(rhs, mul_res, MPAVX512::PACKED_P)
    }
}

/// Compute the elementary arithmetic generalization of `andnot`, namely `andn(l, r) = (1 - l)r` of
/// vectors in canonical form.
///
/// Inputs are assumed to be in canonical form, if the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn andn<MPAVX512: MontyParametersAVX512>(lhs: __m512i, rhs: __m512i) -> __m512i {
    // As we are working with MONTY_CONSTANT = 2^32, the internal representation
    // of 1 is 2^32 mod P = 2^32 - P mod P. Hence we compute (2^32 - P - l)r.
    // This product is less than 2^32P so we can apply our monty reduction to this.
    //
    // We want this to compile to:
    //      vpsubd     neg_lhs, 2^32 - P, lhs
    //      vmovshdup  lhs_odd, neg_lhs
    //      vmovshdup  rhs_odd, rhs
    //      vpmuludq   prod_evn, neg_lhs, rhs
    //      vpmuludq   prod_hi, lhs_odd, rhs_odd
    //      vpmuludq   q_evn, prod_evn, MU
    //      vpmuludq   q_odd, prod_hi, MU
    //      vmovshdup  prod_hi{EVENS}, prod_evn
    //      vpmuludq   q_p_evn, q_evn, P
    //      vpmuludq   q_p_hi, q_odd, P
    //      vmovshdup  q_p_hi{EVENS}, q_p_evn
    //      vpcmpltud  underflow, prod_hi, q_p_hi
    //      vpsubd     res, prod_hi, q_p_hi
    //      vpaddd     res{underflow}, res, P
    // throughput: 7 cyc/vec (2.3 els/cyc)
    // latency: 22 cyc
    unsafe {
        // We use 2^32 - P instead of 2^32 to avoid having to worry about 0's in lhs.

        // Compiler should realise that this is a constant.
        let neg_p = x86_64::_mm512_sub_epi32(x86_64::_mm512_setzero_epi32(), MPAVX512::PACKED_P);
        let neg_lhs = x86_64::_mm512_sub_epi32(neg_p, lhs);

        // 2*lhs (2^31 - rhs) < 2P 2^31 < 2^32P so we can use the multiplication function.
        mul::<MPAVX512>(neg_lhs, rhs)
    }
}

/// Square the MontyField31 elements in the even index entries.
/// Inputs must be signed 32-bit integers in [-P, ..., P].
/// Outputs will be a signed integer in (-P, ..., P) copied into both the even and odd indices.
#[inline]
#[must_use]
fn shifted_square<MPAVX512: MontyParametersAVX512>(input: __m512i) -> __m512i {
    // Note that we do not need a restriction on the size of input[i]^2 as
    // 2^30 < P and |i32| <= 2^31 and so => input[i]^2 <= 2^62 < 2^32P.
    unsafe {
        let square = x86_64::_mm512_mul_epi32(input, input);
        let square_red = partial_monty_red_unsigned_to_signed::<MPAVX512>(square);
        movehdup_epi32(square_red)
    }
}

/// Cube the MontyField31 elements in the even index entries.
/// Inputs must be signed 32-bit integers in [-P, ..., P].
/// Outputs will be signed integers in (-P^2, ..., P^2).
#[inline]
#[must_use]
pub(crate) fn packed_exp_3<MPAVX512: MontyParametersAVX512>(input: __m512i) -> __m512i {
    unsafe {
        let square = shifted_square::<MPAVX512>(input);
        x86_64::_mm512_mul_epi32(square, input)
    }
}

/// Take the fifth power of the MontyField31 elements in the even index entries.
/// Inputs must be signed 32-bit integers in [-P, ..., P].
/// Outputs will be signed integers in (-P^2, ..., P^2).
#[inline]
#[must_use]
pub(crate) fn packed_exp_5<MPAVX512: MontyParametersAVX512>(input: __m512i) -> __m512i {
    unsafe {
        let square = shifted_square::<MPAVX512>(input);
        let quad = shifted_square::<MPAVX512>(square);
        x86_64::_mm512_mul_epi32(quad, input)
    }
}

/// Take the seventh power of the MontyField31 elements in the even index entries.
/// Inputs must lie in [-P, ..., P].
/// Outputs will be signed integers in (-P^2, ..., P^2).
#[inline]
#[must_use]
pub(crate) fn packed_exp_7<MPAVX512: MontyParametersAVX512>(input: __m512i) -> __m512i {
    unsafe {
        let square = shifted_square::<MPAVX512>(input);
        let cube_raw = x86_64::_mm512_mul_epi32(square, input);
        let cube_red = partial_monty_red_signed_to_signed::<MPAVX512>(cube_raw);
        let cube = movehdup_epi32(cube_red);
        let quad = shifted_square::<MPAVX512>(square);
        x86_64::_mm512_mul_epi32(quad, cube)
    }
}

/// Apply func to the even and odd indices of the input vector.
///
/// func should only depend in the 32 bit entries in the even indices.
/// The input should conform to the requirements of `func`.
/// The output of func must lie in (-P^2, ..., P^2) after which
/// apply_func_to_even_odd will reduce the outputs to lie in [0, P)
/// and recombine the odd and even parts.
#[inline]
#[must_use]
pub(crate) unsafe fn apply_func_to_even_odd<MPAVX512: MontyParametersAVX512>(
    input: __m512i,
    func: fn(__m512i) -> __m512i,
) -> __m512i {
    unsafe {
        let input_evn = input;
        let input_odd = movehdup_epi32(input);

        let output_even = func(input_evn);
        let output_odd = func(input_odd);

        // We need to recombine these even and odd parts and, at the same time reduce back to
        // an output in [0, P).

        // We throw a confuse compiler here to prevent the compiler from
        // using vpmullq instead of vpmuludq in the computations for q_p.
        // vpmullq has both higher latency and lower throughput.
        let q_evn = confuse_compiler(x86_64::_mm512_mul_epi32(output_even, MPAVX512::PACKED_MU));
        let q_odd = confuse_compiler(x86_64::_mm512_mul_epi32(output_odd, MPAVX512::PACKED_MU));

        // Get all the high halves as one vector: this is `(lhs * rhs) >> 32`.
        // NB: `vpermt2d` may feel like a more intuitive choice here, but it has much higher
        // latency.
        let output_hi = mask_movehdup_epi32(output_odd, EVENS, output_even);

        // Normally we'd want to mask to perform % 2**32, but the instruction below only reads the
        // low 32 bits anyway.
        let q_p_evn = x86_64::_mm512_mul_epi32(q_evn, MPAVX512::PACKED_P);
        let q_p_odd = x86_64::_mm512_mul_epi32(q_odd, MPAVX512::PACKED_P);

        // We can ignore all the low halves of `q_p` as they cancel out. Get all the high halves as
        // one vector.
        let q_p_hi = mask_movehdup_epi32(q_p_odd, EVENS, q_p_evn);

        // Subtraction `output_hi - q_p_hi` modulo `P`.
        // NB: Normally we'd `vpaddd P` and take the `vpminud`, but `vpminud` runs on port 0, which
        // is already under a lot of pressure performing multiplications. To relieve this pressure,
        // we check for underflow to generate a mask, and then conditionally add `P`. The underflow
        // check runs on port 5, increasing our throughput, although it does cost us an additional
        // cycle of latency.
        let underflow = x86_64::_mm512_cmplt_epi32_mask(output_hi, q_p_hi);
        let t = x86_64::_mm512_sub_epi32(output_hi, q_p_hi);
        x86_64::_mm512_mask_add_epi32(t, underflow, t, MPAVX512::PACKED_P)
    }
}

/// Negate a vector of MontyField31 elements in canonical form.
/// If the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn neg<MPAVX512: MontyParametersAVX512>(val: __m512i) -> __m512i {
    // We want this to compile to:
    //      vptestmd  nonzero, val, val
    //      vpsubd    res{nonzero}{z}, P, val
    // throughput: 1 cyc/vec (16 els/cyc)
    // latency: 4 cyc

    // NB: This routine prioritizes throughput over latency. An alternative method would be to do
    // sub(0, val), which would result in shorter latency, but also lower throughput.

    //   If val is nonzero, then val is in {1, ..., P - 1} and P - val is in the same range. If val
    // is zero, then the result is zeroed by masking.
    unsafe {
        // Safety: If this code got compiled then AVX-512F intrinsics are available.
        let nonzero = x86_64::_mm512_test_epi32_mask(val, val);
        x86_64::_mm512_maskz_sub_epi32(nonzero, MPAVX512::PACKED_P, val)
    }
}

/// Lets us combine some code for MontyField31<FP> and PackedMontyField31AVX2<FP> elements.
///
/// Provides methods to convert an element into a __m512i element and then shift this __m512i
/// element so that the odd elements now lie in the even positions. Depending on the type of input,
/// the shift might be a no-op.
trait IntoM512<PMP: PackedMontyParameters>: Copy + Into<PackedMontyField31AVX512<PMP>> {
    /// Convert the input into a __m512i element.
    fn as_m512i(&self) -> __m512i;

    /// Convert the input to a __m512i element and shift so that all elements in odd positions
    /// now lie in even positions.
    ///
    /// The values lying in the even positions are undefined.
    #[inline(always)]
    fn as_shifted_m512i(&self) -> __m512i {
        let vec = self.as_m512i();
        movehdup_epi32(vec)
    }
}

impl<PMP: PackedMontyParameters> IntoM512<PMP> for PackedMontyField31AVX512<PMP> {
    #[inline(always)]
    fn as_m512i(&self) -> __m512i {
        self.to_vector()
    }
}

impl<PMP: PackedMontyParameters> IntoM512<PMP> for MontyField31<PMP> {
    #[inline(always)]
    fn as_m512i(&self) -> __m512i {
        unsafe { x86_64::_mm512_set1_epi32(self.value as i32) }
    }

    #[inline(always)]
    fn as_shifted_m512i(&self) -> __m512i {
        unsafe { x86_64::_mm512_set1_epi32(self.value as i32) }
    }
}

/// Compute the elementary function `l0*r0 + l1*r1` given four inputs
/// in canonical form.
///
/// If the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn dot_product_2<PMP: PackedMontyParameters, LHS: IntoM512<PMP>, RHS: IntoM512<PMP>>(
    lhs: [LHS; 2],
    rhs: [RHS; 2],
) -> __m512i {
    // The following analysis treats all input arrays as being arrays of PackedMontyField31AVX512<FP>.
    // If one of the arrays contains MontyField31<FP>, we get to avoid the initial vmovshdup.
    //
    // We improve the throughput by combining the monty reductions together. As all inputs are
    // `< P < 2^{31}`, `l0*r0 + l1*r1 < 2P^2 < 2^{32}P` so the montgomery reduction
    // algorithm can be applied to the sum of the products instead of to each product individually.
    //
    // We want this to compile to:
    //      vmovshdup  lhs_odd0, lhs0
    //      vmovshdup  rhs_odd0, rhs0
    //      vmovshdup  lhs_odd1, lhs1
    //      vmovshdup  rhs_odd1, rhs1
    //      vpmuludq   prod_evn0, lhs0, rhs0
    //      vpmuludq   prod_odd0, lhs_odd0, rhs_odd0
    //      vpmuludq   prod_evn1, lhs1, rhs1
    //      vpmuludq   prod_odd1, lhs_odd1, rhs_odd1
    //      vpaddq     dot_evn, prod_evn0, prod_evn1
    //      vpaddq     dot, prod_odd0, prod_odd1
    //      vpmuludq   q_evn, prod_evn, MU
    //      vpmuludq   q_odd, dot, MU
    //      vpmuludq   q_P_evn, q_evn, P
    //      vpmuludq   q_P, q_odd, P
    //      vmovshdup  dot{EVENS} dot_evn
    //      vmovshdup  q_P{EVENS} q_P_evn
    //      vpcmpltud  underflow, dot, q_P
    //      vpsubd     res, dot, q_P
    //      vpaddd     res{underflow}, res, P
    // throughput: 9.5 cyc/vec (1.68 els/cyc)
    // latency: 22 cyc
    unsafe {
        let lhs_evn0 = lhs[0].as_m512i();
        let lhs_odd0 = lhs[0].as_shifted_m512i();
        let lhs_evn1 = lhs[1].as_m512i();
        let lhs_odd1 = lhs[1].as_shifted_m512i();

        let rhs_evn0 = rhs[0].as_m512i();
        let rhs_odd0 = rhs[0].as_shifted_m512i();
        let rhs_evn1 = rhs[1].as_m512i();
        let rhs_odd1 = rhs[1].as_shifted_m512i();

        let mul_evn0 = x86_64::_mm512_mul_epu32(lhs_evn0, rhs_evn0);
        let mul_evn1 = x86_64::_mm512_mul_epu32(lhs_evn1, rhs_evn1);
        let mul_odd0 = x86_64::_mm512_mul_epu32(lhs_odd0, rhs_odd0);
        let mul_odd1 = x86_64::_mm512_mul_epu32(lhs_odd1, rhs_odd1);

        let dot_evn = x86_64::_mm512_add_epi64(mul_evn0, mul_evn1);
        let dot_odd = x86_64::_mm512_add_epi64(mul_odd0, mul_odd1);

        // We throw a confuse compiler here to prevent the compiler from
        // using vpmullq instead of vpmuludq in the computations for q_p.
        // vpmullq has both higher latency and lower throughput.
        let q_evn = confuse_compiler(x86_64::_mm512_mul_epu32(dot_evn, PMP::PACKED_MU));
        let q_odd = confuse_compiler(x86_64::_mm512_mul_epu32(dot_odd, PMP::PACKED_MU));

        // Get all the high halves as one vector: this is `dot(lhs, rhs) >> 32`.
        // NB: `vpermt2d` may feel like a more intuitive choice here, but it has much higher
        // latency.
        let dot = mask_movehdup_epi32(dot_odd, EVENS, dot_evn);

        // Normally we'd want to mask to perform % 2**32, but the instruction below only reads the
        // low 32 bits anyway.
        let q_p_evn = x86_64::_mm512_mul_epu32(q_evn, PMP::PACKED_P);
        let q_p_odd = x86_64::_mm512_mul_epu32(q_odd, PMP::PACKED_P);

        // We can ignore all the low halves of `q_p` as they cancel out. Get all the high halves as
        // one vector.
        let q_p = mask_movehdup_epi32(q_p_odd, EVENS, q_p_evn);

        // Subtraction `prod_hi - q_p_hi` modulo `P`.
        // NB: Normally we'd `vpaddd P` and take the `vpminud`, but `vpminud` runs on port 0, which
        // is already under a lot of pressure performing multiplications. To relieve this pressure,
        // we check for underflow to generate a mask, and then conditionally add `P`. The underflow
        // check runs on port 5, increasing our throughput, although it does cost us an additional
        // cycle of latency.
        let underflow = x86_64::_mm512_cmplt_epu32_mask(dot, q_p);
        let t = x86_64::_mm512_sub_epi32(dot, q_p);
        x86_64::_mm512_mask_add_epi32(t, underflow, t, PMP::PACKED_P)
    }
}

/// Compute the elementary function `l0*r0 + l1*r1 + l2*r2 + l3*r3` given eight inputs
/// in canonical form.
///
/// If the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn dot_product_4<PMP: PackedMontyParameters, LHS: IntoM512<PMP>, RHS: IntoM512<PMP>>(
    lhs: [LHS; 4],
    rhs: [RHS; 4],
) -> __m512i {
    // The following analysis treats all input arrays as being arrays of PackedMontyField31AVX512<FP>.
    // If one of the arrays contains MontyField31<FP>, we get to avoid the initial vmovshdup.
    //
    // Similarly to dot_product_2, we improve throughput by combining monty reductions however in this case
    // we will need to slightly adjust the reduction algorithm.
    //
    // As all inputs are `< P < 2^{31}`, the sum satisfies: `C = l0*r0 + l1*r1 + l2*r2 + l3*r3 < 4P^2 < 2*2^{32}P`.
    // Start by computing Q := μ C mod B as usual.
    // We can't proceed as normal however as 2*2^{32}P > C - QP > -2^{32}P which doesn't fit into an i64.
    // Instead we do a reduction on C, defining C' = if C < 2^{32}P: {C} else {C - 2^{32}P}
    // From here we proceed with the standard montgomery reduction with C replaced by C'. It works identically
    // with the Q we already computed as C = C' mod B.
    //
    // We want this to compile to:
    //      vmovshdup  lhs_odd0, lhs0
    //      vmovshdup  rhs_odd0, rhs0
    //      vmovshdup  lhs_odd1, lhs1
    //      vmovshdup  rhs_odd1, rhs1
    //      vmovshdup  lhs_odd2, lhs2
    //      vmovshdup  rhs_odd2, rhs2
    //      vmovshdup  lhs_odd3, lhs3
    //      vmovshdup  rhs_odd3, rhs3
    //      vpmuludq   prod_evn0, lhs0, rhs0
    //      vpmuludq   prod_odd0, lhs_odd0, rhs_odd0
    //      vpmuludq   prod_evn1, lhs1, rhs1
    //      vpmuludq   prod_odd1, lhs_odd1, rhs_odd1
    //      vpmuludq   prod_evn2, lhs2, rhs2
    //      vpmuludq   prod_odd2, lhs_odd2, rhs_odd2
    //      vpmuludq   prod_evn3, lhs3, rhs3
    //      vpmuludq   prod_odd3, lhs_odd3, rhs_odd3
    //      vpaddq     dot_evn01, prod_evn0, prod_evn1
    //      vpaddq     dot_odd01, prod_odd0, prod_odd1
    //      vpaddq     dot_evn23, prod_evn2, prod_evn3
    //      vpaddq     dot_odd23, prod_odd2, prod_odd3
    //      vpaddq     dot_evn, dot_evn01, dot_evn23
    //      vpaddq     dot, dot_odd01, dot_odd23
    //      vpmuludq   q_evn, dot_evn, MU
    //      vpmuludq   q_odd, dot, MU
    //      vpmuludq   q_P_evn, q_evn, P
    //      vpmuludq   q_P, q_odd, P
    //      vmovshdup  dot{EVENS} dot_evn
    //      vpcmpleud  over_P, P, dot
    //      vpsubd     dot{underflow}, dot, P
    //      vmovshdup  q_P{EVENS} q_P_evn
    //      vpcmpltud  underflow, dot, q_P
    //      vpsubd     res, dot, q_P
    //      vpaddd     res{underflow}, res, P
    // throughput: 16.5 cyc/vec (0.97 els/cyc)
    // latency: 23 cyc
    unsafe {
        let lhs_evn0 = lhs[0].as_m512i();
        let lhs_odd0 = lhs[0].as_shifted_m512i();
        let lhs_evn1 = lhs[1].as_m512i();
        let lhs_odd1 = lhs[1].as_shifted_m512i();
        let lhs_evn2 = lhs[2].as_m512i();
        let lhs_odd2 = lhs[2].as_shifted_m512i();
        let lhs_evn3 = lhs[3].as_m512i();
        let lhs_odd3 = lhs[3].as_shifted_m512i();

        let rhs_evn0 = rhs[0].as_m512i();
        let rhs_odd0 = rhs[0].as_shifted_m512i();
        let rhs_evn1 = rhs[1].as_m512i();
        let rhs_odd1 = rhs[1].as_shifted_m512i();
        let rhs_evn2 = rhs[2].as_m512i();
        let rhs_odd2 = rhs[2].as_shifted_m512i();
        let rhs_evn3 = rhs[3].as_m512i();
        let rhs_odd3 = rhs[3].as_shifted_m512i();

        let mul_evn0 = x86_64::_mm512_mul_epu32(lhs_evn0, rhs_evn0);
        let mul_evn1 = x86_64::_mm512_mul_epu32(lhs_evn1, rhs_evn1);
        let mul_evn2 = x86_64::_mm512_mul_epu32(lhs_evn2, rhs_evn2);
        let mul_evn3 = x86_64::_mm512_mul_epu32(lhs_evn3, rhs_evn3);
        let mul_odd0 = x86_64::_mm512_mul_epu32(lhs_odd0, rhs_odd0);
        let mul_odd1 = x86_64::_mm512_mul_epu32(lhs_odd1, rhs_odd1);
        let mul_odd2 = x86_64::_mm512_mul_epu32(lhs_odd2, rhs_odd2);
        let mul_odd3 = x86_64::_mm512_mul_epu32(lhs_odd3, rhs_odd3);

        let dot_evn01 = x86_64::_mm512_add_epi64(mul_evn0, mul_evn1);
        let dot_odd01 = x86_64::_mm512_add_epi64(mul_odd0, mul_odd1);
        let dot_evn23 = x86_64::_mm512_add_epi64(mul_evn2, mul_evn3);
        let dot_odd23 = x86_64::_mm512_add_epi64(mul_odd2, mul_odd3);

        let dot_evn = x86_64::_mm512_add_epi64(dot_evn01, dot_evn23);
        let dot_odd = x86_64::_mm512_add_epi64(dot_odd01, dot_odd23);

        // The tail is shared with the longer dot products, see `monty_red_wide_to_canonical`.
        monty_red_wide_to_canonical::<PMP>(dot_evn, dot_odd)
    }
}

/// Accumulate the 64-bit products of `K` pairs of inputs in canonical form.
///
/// The returned pair `(evn, odd)` holds one running sum per parity of field-element index.
/// Each sum is left unreduced in its 64-bit lane.
///
/// Every product is bounded by `(P - 1)^2 < 2^{62}`, so a sum of `K` of them is below `K 2^{62}`.
/// Four is therefore the largest `K` that stays under `2^{64}`.
///
/// That `1..=4` bound is a compile-time assertion, so any other length fails to build.
///
/// If the inputs are not in canonical form, the result is undefined.
#[inline(always)]
#[must_use]
fn wide_dot<PMP: PackedMontyParameters, LHS: IntoM512<PMP>, RHS: IntoM512<PMP>, const K: usize>(
    lhs: &[LHS; K],
    rhs: &[RHS; K],
) -> (__m512i, __m512i) {
    const { assert!(K >= 1 && K <= 4) }

    // Safety: the module is cfg-gated on `target_feature = "avx512f"`.
    // Every intrinsic below is an AVX-512F integer operation available under that gate.
    unsafe {
        // `vpmuludq` reads the low 32 bits of each 64-bit lane.
        // `as_m512i` leaves the even-indexed field elements sitting there.
        //
        // `as_shifted_m512i` moves the odd-indexed ones down into the same position.
        let evn0 = x86_64::_mm512_mul_epu32(lhs[0].as_m512i(), rhs[0].as_m512i());
        let odd0 = x86_64::_mm512_mul_epu32(lhs[0].as_shifted_m512i(), rhs[0].as_shifted_m512i());

        if K == 1 {
            return (evn0, odd0);
        }

        let evn1 = x86_64::_mm512_mul_epu32(lhs[1].as_m512i(), rhs[1].as_m512i());
        let odd1 = x86_64::_mm512_mul_epu32(lhs[1].as_shifted_m512i(), rhs[1].as_shifted_m512i());

        let evn01 = x86_64::_mm512_add_epi64(evn0, evn1);
        let odd01 = x86_64::_mm512_add_epi64(odd0, odd1);

        if K == 2 {
            return (evn01, odd01);
        }

        let evn2 = x86_64::_mm512_mul_epu32(lhs[2].as_m512i(), rhs[2].as_m512i());
        let odd2 = x86_64::_mm512_mul_epu32(lhs[2].as_shifted_m512i(), rhs[2].as_shifted_m512i());

        if K == 3 {
            return (
                x86_64::_mm512_add_epi64(evn01, evn2),
                x86_64::_mm512_add_epi64(odd01, odd2),
            );
        }

        let evn3 = x86_64::_mm512_mul_epu32(lhs[3].as_m512i(), rhs[3].as_m512i());
        let odd3 = x86_64::_mm512_mul_epu32(lhs[3].as_shifted_m512i(), rhs[3].as_shifted_m512i());

        // Summing as a balanced tree keeps the dependency chain two adds deep instead of three.
        let evn23 = x86_64::_mm512_add_epi64(evn2, evn3);
        let odd23 = x86_64::_mm512_add_epi64(odd2, odd3);

        (
            x86_64::_mm512_add_epi64(evn01, evn23),
            x86_64::_mm512_add_epi64(odd01, odd23),
        )
    }
}

/// Fold `2^{32} P` out of every 64-bit lane of a wide accumulator.
///
/// Write a lane as `C = c_hi 2^{32} + c_lo`.
/// The caller must guarantee `C < 2 * 2^{32} P`, equivalently `c_hi < 2P`.
///
/// That holds for any sum of at most four products, since `4P^2 < 2 * 2^{32} P`.
/// The output is `C` when `c_hi < P` and `C - 2^{32} P` otherwise, so it is below `2^{32} P`.
///
/// Removing a multiple of `2^{32} P` shifts the Montgomery result by a multiple of `P`.
/// So the reduced field element is unchanged.
///
/// The low half is untouched, so the quotient `Q = mu c_lo mod 2^{32}` is unaffected.
/// Folding both groups before merging them is what keeps the merged sum inside `2^{64}`.
#[inline(always)]
#[must_use]
fn fold_wide<MPAVX512: MontyParametersAVX512>(acc: __m512i) -> __m512i {
    // Safety: the module is cfg-gated on `target_feature = "avx512f"`.
    // Every intrinsic below is an AVX-512F integer operation available under that gate.
    unsafe {
        // `P << 32` has a zero low half, so subtracting it never borrows out of `c_lo`.
        let shifted_p = x86_64::_mm512_slli_epi64::<32>(MPAVX512::PACKED_P);

        // As in `dot_product_4`, we use a mask compare and a masked subtract rather than a min.
        // `vpminuq` runs on port 0, which is already saturated by the multiplies.
        let over_p = x86_64::_mm512_cmple_epu64_mask(shifted_p, acc);
        x86_64::_mm512_mask_sub_epi64(acc, over_p, acc, shifted_p)
    }
}

/// Montgomery-reduce a pair of wide accumulators into canonical field elements.
///
/// `dot_evn` carries the sums for the even-indexed field elements, `dot_odd` those for the odd.
/// Every lane must be below `2 * 2^{32} P`.
///
/// Write a lane as `C = c_hi 2^{32} + c_lo` and set `Q = mu c_lo mod 2^{32}`.
/// The result is `(c_hi mod P) - ((QP) >> 32)` corrected into `[0, P)`, i.e. `C 2^{-32} mod P`.
#[inline(always)]
#[must_use]
fn monty_red_wide_to_canonical<PMP: PackedMontyParameters>(
    dot_evn: __m512i,
    dot_odd: __m512i,
) -> __m512i {
    // Safety: the module is cfg-gated on `target_feature = "avx512f"`.
    // Every intrinsic below is an AVX-512F integer operation available under that gate.
    unsafe {
        // We throw a confuse compiler here to prevent the compiler from
        // using vpmullq instead of vpmuludq in the computations for q_p.
        // vpmullq has both higher latency and lower throughput.
        let q_evn = confuse_compiler(x86_64::_mm512_mul_epu32(dot_evn, PMP::PACKED_MU));
        let q_odd = confuse_compiler(x86_64::_mm512_mul_epu32(dot_odd, PMP::PACKED_MU));

        // Get all the high halves as one vector: this is `dot(lhs, rhs) >> 32`.
        // NB: `vpermt2d` may feel like a more intuitive choice here, but it has much higher
        // latency.
        let dot = mask_movehdup_epi32(dot_odd, EVENS, dot_evn);

        // The elements in dot lie in [0, 2P) so we need to reduce them to [0, P)
        // NB: Normally we'd `vpsubq P` and take the `vpminud`, but `vpminud` runs on port 0, which
        // is already under a lot of pressure performing multiplications. To relieve this pressure,
        // we check for underflow to generate a mask, and then conditionally add `P`.
        let over_p = x86_64::_mm512_cmple_epu32_mask(PMP::PACKED_P, dot);
        let dot_corr = x86_64::_mm512_mask_sub_epi32(dot, over_p, dot, PMP::PACKED_P);

        // Normally we'd want to mask to perform % 2**32, but the instruction below only reads the
        // low 32 bits anyway.
        let q_p_evn = x86_64::_mm512_mul_epu32(q_evn, PMP::PACKED_P);
        let q_p_odd = x86_64::_mm512_mul_epu32(q_odd, PMP::PACKED_P);

        // We can ignore all the low halves of `q_p` as they cancel out. Get all the high halves as
        // one vector.
        let q_p = mask_movehdup_epi32(q_p_odd, EVENS, q_p_evn);

        // Subtraction `prod_hi - q_p_hi` modulo `P`.
        // NB: Normally we'd `vpaddd P` and take the `vpminud`, but `vpminud` runs on port 0, which
        // is already under a lot of pressure performing multiplications. To relieve this pressure,
        // we check for underflow to generate a mask, and then conditionally add `P`. The underflow
        // check runs on port 5, increasing our throughput, although it does cost us an additional
        // cycle of latency.
        let underflow = x86_64::_mm512_cmplt_epu32_mask(dot_corr, q_p);
        let t = x86_64::_mm512_sub_epi32(dot_corr, q_p);
        x86_64::_mm512_mask_add_epi32(t, underflow, t, PMP::PACKED_P)
    }
}

/// Compute the elementary function `l0*r0 + ... + l4*r4` given ten inputs in canonical form.
///
/// If the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn dot_product_5<PMP: PackedMontyParameters, LHS: IntoM512<PMP>, RHS: IntoM512<PMP>>(
    lhs: [LHS; 5],
    rhs: [RHS; 5],
) -> __m512i {
    // A fifth product does not fit beside four others: `5(P - 1)^2 > 2^{64}` for both primes.
    // So we accumulate two independent groups and merge them before reducing once.
    //
    // Group A takes terms 0 to 3 and is bounded by `4P^2 < 2 * 2^{32} P`.
    // The fold therefore applies to it and brings it below `2^{32} P`.
    //
    // Group B is the single term 4, already bounded by `P^2 < 2^{32} P`, so it needs no fold.
    // The merged sum is then below `2 * 2^{32} P < 2^{64}`, using `P < 2^{31}`.
    //
    // A plain 64-bit add carries out of the low halves for free.
    // The merged high half stays below `2P`, which is what the shared tail requires.
    //
    // This costs one Montgomery reduction; `dot_product_4` plus a separate multiply costs two.

    // Safety: the module is cfg-gated on `target_feature = "avx512f"`.
    // Every intrinsic below is an AVX-512F integer operation available under that gate.
    unsafe {
        let (a_evn, a_odd) = wide_dot::<PMP, _, _, 4>(
            &[lhs[0], lhs[1], lhs[2], lhs[3]],
            &[rhs[0], rhs[1], rhs[2], rhs[3]],
        );
        let (b_evn, b_odd) = wide_dot::<PMP, _, _, 1>(&[lhs[4]], &[rhs[4]]);

        let dot_evn = x86_64::_mm512_add_epi64(fold_wide::<PMP>(a_evn), b_evn);
        let dot_odd = x86_64::_mm512_add_epi64(fold_wide::<PMP>(a_odd), b_odd);

        monty_red_wide_to_canonical::<PMP>(dot_evn, dot_odd)
    }
}

/// Compute the elementary function `l0*r0 + ... + l5*r5` given twelve inputs in canonical form.
///
/// If the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn dot_product_6<PMP: PackedMontyParameters, LHS: IntoM512<PMP>, RHS: IntoM512<PMP>>(
    lhs: [LHS; 6],
    rhs: [RHS; 6],
) -> __m512i {
    // Group A takes terms 0 to 3 and is bounded by `4P^2 < 2 * 2^{32} P`.
    // The fold brings it below `2^{32} P`.
    //
    // Group B takes terms 4 and 5, bounded by `2P^2 < 2^{32} P` because `2P < 2^{32}`.
    // So group B needs no fold, and the merged sum stays below `2 * 2^{32} P < 2^{64}`.

    // Safety: the module is cfg-gated on `target_feature = "avx512f"`.
    // Every intrinsic below is an AVX-512F integer operation available under that gate.
    unsafe {
        let (a_evn, a_odd) = wide_dot::<PMP, _, _, 4>(
            &[lhs[0], lhs[1], lhs[2], lhs[3]],
            &[rhs[0], rhs[1], rhs[2], rhs[3]],
        );
        let (b_evn, b_odd) = wide_dot::<PMP, _, _, 2>(&[lhs[4], lhs[5]], &[rhs[4], rhs[5]]);

        let dot_evn = x86_64::_mm512_add_epi64(fold_wide::<PMP>(a_evn), b_evn);
        let dot_odd = x86_64::_mm512_add_epi64(fold_wide::<PMP>(a_odd), b_odd);

        monty_red_wide_to_canonical::<PMP>(dot_evn, dot_odd)
    }
}

/// Compute the elementary function `l0*r0 + ... + l6*r6` given fourteen inputs in canonical form.
///
/// If the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn dot_product_7<PMP: PackedMontyParameters, LHS: IntoM512<PMP>, RHS: IntoM512<PMP>>(
    lhs: [LHS; 7],
    rhs: [RHS; 7],
) -> __m512i {
    // Group A takes terms 0 to 3 and group B takes terms 4 to 6.
    // Group B is bounded by `3P^2 < 1.5 * 2^{32} P`, which already exceeds `2^{32} P`.
    //
    // So unlike the length 5 and 6 cases, group B has to be folded as well.
    // Leaving it unfolded would allow `2.5 * 2^{32} P`, which is past `2^{64}`.
    //
    // With both groups folded below `2^{32} P`, the merged sum is below `2 * 2^{32} P < 2^{64}`.

    // Safety: the module is cfg-gated on `target_feature = "avx512f"`.
    // Every intrinsic below is an AVX-512F integer operation available under that gate.
    unsafe {
        let (a_evn, a_odd) = wide_dot::<PMP, _, _, 4>(
            &[lhs[0], lhs[1], lhs[2], lhs[3]],
            &[rhs[0], rhs[1], rhs[2], rhs[3]],
        );
        let (b_evn, b_odd) =
            wide_dot::<PMP, _, _, 3>(&[lhs[4], lhs[5], lhs[6]], &[rhs[4], rhs[5], rhs[6]]);

        let dot_evn = x86_64::_mm512_add_epi64(fold_wide::<PMP>(a_evn), fold_wide::<PMP>(b_evn));
        let dot_odd = x86_64::_mm512_add_epi64(fold_wide::<PMP>(a_odd), fold_wide::<PMP>(b_odd));

        monty_red_wide_to_canonical::<PMP>(dot_evn, dot_odd)
    }
}

/// Compute the elementary function `l0*r0 + ... + l7*r7` given sixteen inputs in canonical form.
///
/// If the inputs are not in canonical form, the result is undefined.
#[inline]
#[must_use]
fn dot_product_8<PMP: PackedMontyParameters, LHS: IntoM512<PMP>, RHS: IntoM512<PMP>>(
    lhs: [LHS; 8],
    rhs: [RHS; 8],
) -> __m512i {
    // Both groups take four terms, so both are bounded by `4P^2 < 2 * 2^{32} P`.
    // The fold brings each of them below `2^{32} P`.
    //
    // The merged sum is then below `2 * 2^{32} P < 2^{64}`, using `P < 2^{31}`.
    // The merged high half stays below `2P`, which is what the shared tail requires.
    //
    // This is the length `sumcheck` uses for its round tile.
    // It costs one Montgomery reduction where two `dot_product_4` calls plus an add cost two.

    // Safety: the module is cfg-gated on `target_feature = "avx512f"`.
    // Every intrinsic below is an AVX-512F integer operation available under that gate.
    unsafe {
        let (a_evn, a_odd) = wide_dot::<PMP, _, _, 4>(
            &[lhs[0], lhs[1], lhs[2], lhs[3]],
            &[rhs[0], rhs[1], rhs[2], rhs[3]],
        );
        let (b_evn, b_odd) = wide_dot::<PMP, _, _, 4>(
            &[lhs[4], lhs[5], lhs[6], lhs[7]],
            &[rhs[4], rhs[5], rhs[6], rhs[7]],
        );

        let dot_evn = x86_64::_mm512_add_epi64(fold_wide::<PMP>(a_evn), fold_wide::<PMP>(b_evn));
        let dot_odd = x86_64::_mm512_add_epi64(fold_wide::<PMP>(a_odd), fold_wide::<PMP>(b_odd));

        monty_red_wide_to_canonical::<PMP>(dot_evn, dot_odd)
    }
}

/// A general fast dot product implementation.
///
/// Lengths `2`, `4` and `5` to `8` each get a dedicated routine with one Montgomery reduction.
/// Length `3` adds one product on top of the length two routine, so it pays two.
///
/// Every longer length is cut into as many length four blocks as possible, one reduction each.
/// The length 64 occurs commonly enough that it gets a custom implementation.
///
/// That lets it use a slightly better summation algorithm with lower latency.
#[inline(always)]
fn general_dot_product<
    FP: FieldParameters,
    LHS: IntoM512<FP>,
    RHS: IntoM512<FP>,
    const N: usize,
>(
    lhs: &[LHS],
    rhs: &[RHS],
) -> PackedMontyField31AVX512<FP> {
    assert_eq!(lhs.len(), N);
    assert_eq!(rhs.len(), N);
    match N {
        0 => PackedMontyField31AVX512::<FP>::ZERO,
        1 => (lhs[0]).into() * (rhs[0]).into(),
        2 => {
            let res = dot_product_2([lhs[0], lhs[1]], [rhs[0], rhs[1]]);
            unsafe {
                // Safety: `dot_product_2` returns values in canonical form when given values in canonical form.
                PackedMontyField31AVX512::<FP>::from_vector(res)
            }
        }
        3 => {
            let lhs2 = lhs[2];
            let rhs2 = rhs[2];
            let res = dot_product_2([lhs[0], lhs[1]], [rhs[0], rhs[1]]);
            unsafe {
                // Safety: `dot_product_2` returns values in canonical form when given values in canonical form.
                PackedMontyField31AVX512::<FP>::from_vector(res) + (lhs2.into() * rhs2.into())
            }
        }
        4 => {
            let res = dot_product_4(
                [lhs[0], lhs[1], lhs[2], lhs[3]],
                [rhs[0], rhs[1], rhs[2], rhs[3]],
            );
            unsafe {
                // Safety: `dot_product_4` returns values in canonical form when given values in canonical form.
                PackedMontyField31AVX512::<FP>::from_vector(res)
            }
        }
        5 => {
            let res = dot_product_5(
                [lhs[0], lhs[1], lhs[2], lhs[3], lhs[4]],
                [rhs[0], rhs[1], rhs[2], rhs[3], rhs[4]],
            );
            unsafe {
                // Safety: `dot_product_5` returns values in canonical form when given values in canonical form.
                PackedMontyField31AVX512::<FP>::from_vector(res)
            }
        }
        6 => {
            let res = dot_product_6(
                [lhs[0], lhs[1], lhs[2], lhs[3], lhs[4], lhs[5]],
                [rhs[0], rhs[1], rhs[2], rhs[3], rhs[4], rhs[5]],
            );
            unsafe {
                // Safety: `dot_product_6` returns values in canonical form when given values in canonical form.
                PackedMontyField31AVX512::<FP>::from_vector(res)
            }
        }
        7 => {
            let res = dot_product_7(
                [lhs[0], lhs[1], lhs[2], lhs[3], lhs[4], lhs[5], lhs[6]],
                [rhs[0], rhs[1], rhs[2], rhs[3], rhs[4], rhs[5], rhs[6]],
            );
            unsafe {
                // Safety: `dot_product_7` returns values in canonical form when given values in canonical form.
                PackedMontyField31AVX512::<FP>::from_vector(res)
            }
        }
        8 => {
            let res = dot_product_8(
                [
                    lhs[0], lhs[1], lhs[2], lhs[3], lhs[4], lhs[5], lhs[6], lhs[7],
                ],
                [
                    rhs[0], rhs[1], rhs[2], rhs[3], rhs[4], rhs[5], rhs[6], rhs[7],
                ],
            );
            unsafe {
                // Safety: `dot_product_8` returns values in canonical form when given values in canonical form.
                PackedMontyField31AVX512::<FP>::from_vector(res)
            }
        }
        64 => {
            let sum_4s: [PackedMontyField31AVX512<FP>; 16] = array::from_fn(|i| {
                let res = dot_product_4(
                    [lhs[4 * i], lhs[4 * i + 1], lhs[4 * i + 2], lhs[4 * i + 3]],
                    [rhs[4 * i], rhs[4 * i + 1], rhs[4 * i + 2], rhs[4 * i + 3]],
                );
                unsafe {
                    // Safety: `dot_product_4` returns values in canonical form when given values in canonical form.
                    PackedMontyField31AVX512::<FP>::from_vector(res)
                }
            });
            PackedMontyField31AVX512::<FP>::sum_array::<16>(&sum_4s)
        }
        _ => {
            let mut acc = {
                let res = dot_product_4(
                    [lhs[0], lhs[1], lhs[2], lhs[3]],
                    [rhs[0], rhs[1], rhs[2], rhs[3]],
                );
                unsafe {
                    // Safety: `dot_product_4` returns values in canonical form when given values in canonical form.
                    PackedMontyField31AVX512::<FP>::from_vector(res)
                }
            };
            for i in (4..(N - 3)).step_by(4) {
                let res = dot_product_4(
                    [lhs[i], lhs[i + 1], lhs[i + 2], lhs[i + 3]],
                    [rhs[i], rhs[i + 1], rhs[i + 2], rhs[i + 3]],
                );
                unsafe {
                    // Safety: `dot_product_4` returns values in canonical form when given values in canonical form.
                    acc += PackedMontyField31AVX512::<FP>::from_vector(res);
                }
            }
            match N & 3 {
                0 => acc,
                1 => {
                    acc + general_dot_product::<_, _, _, 1>(
                        &lhs[(4 * (N / 4))..],
                        &rhs[(4 * (N / 4))..],
                    )
                }
                2 => {
                    acc + general_dot_product::<_, _, _, 2>(
                        &lhs[(4 * (N / 4))..],
                        &rhs[(4 * (N / 4))..],
                    )
                }
                3 => {
                    acc + general_dot_product::<_, _, _, 3>(
                        &lhs[(4 * (N / 4))..],
                        &rhs[(4 * (N / 4))..],
                    )
                }
                _ => unreachable!(),
            }
        }
    }
}

impl_packed_value!(
    PackedMontyField31AVX512,
    MontyField31,
    WIDTH,
    (PackedMontyParameters, PMP)
);

unsafe impl<FP: FieldParameters> PackedField for PackedMontyField31AVX512<FP> {
    type Scalar = MontyField31<FP>;
}

impl_packed_field_pow_2!(
    PackedMontyField31AVX512, (FieldParameters, FP);
    [
        (1, interleave_u32),
        (2, interleave_u64),
        (4, interleave_u128),
        (8, interleave_u256)
    ],
    WIDTH
);

/// Multiplication in a quartic binomial extension field.
#[inline]
pub(crate) fn quartic_mul_packed<FP, const WIDTH: usize>(
    a: &[MontyField31<FP>; WIDTH],
    b: &[MontyField31<FP>; WIDTH],
    res: &mut [MontyField31<FP>; WIDTH],
) where
    FP: FieldParameters + BinomialExtensionData<WIDTH>,
{
    // TODO: It's plausible that this could be improved by folding the computation of packed_b into
    // the custom AVX512 implementation. Moreover, a custom implementation which mixes AVX512 and
    // AVX2 code might well be able to improve on the one that is here.
    assert_eq!(WIDTH, 4);

    // No point in using packings here as we only have 3 elements. It might be worth using a smaller packed
    // field (e.g AVX2) but right now we don't compile both PackedMontyField31AVX2 and PackedMontyField31AVX512
    // at the same time.
    let w_b1 = FP::mul_w(b[1]);
    let w_b2 = FP::mul_w(b[2]);
    let w_b3 = FP::mul_w(b[3]);

    // Constant term = a0*b0 + w(a1*b3 + a2*b2 + a3*b1)
    // Linear term = a0*b1 + a1*b0 + w(a2*b3 + a3*b2)
    // Square term = a0*b2 + a1*b1 + a2*b0 + w(a3*b3)
    // Cubic term = a0*b3 + a1*b2 + a2*b1 + a3*b0
    // The constant term will be computed in the first 128bits, the linear term in the second 128bits,
    // the square term in the third 128bits and the cubic term in the fourth 128bits.
    let dot_product: [MontyField31<FP>; 8] = unsafe {
        // Surprisingly, testing indicates it's actually faster to just use AVX2 intrinsics here instead of AVX512.
        // Hence this is just copied and pasted from the AVX2 implementation. the issue is likely that there isn't
        // a huge amount of parallelism to be had and so using AVX512 leads to a bunch of extra data fiddiling.
        let lhs_0 = x86_64::_mm256_set1_epi32(a[0].value as i32);
        let lhs_1 = x86_64::_mm256_set1_epi32(a[1].value as i32);
        let lhs_2 = x86_64::_mm256_set1_epi32(a[2].value as i32);
        let lhs_3 = x86_64::_mm256_set1_epi32(a[3].value as i32);

        // We use setr instead of set as setr reverses the order of the arguments
        // for some reason.
        let rhs_0 = x86_64::_mm256_setr_epi32(
            b[0].value as i32,
            0,
            b[1].value as i32,
            0,
            b[2].value as i32,
            0,
            b[3].value as i32,
            0,
        );
        let rhs_1 = x86_64::_mm256_setr_epi32(
            w_b3.value as i32,
            0,
            b[0].value as i32,
            0,
            b[1].value as i32,
            0,
            b[2].value as i32,
            0,
        );
        let rhs_2 = x86_64::_mm256_setr_epi32(
            w_b2.value as i32,
            0,
            w_b3.value as i32,
            0,
            b[0].value as i32,
            0,
            b[1].value as i32,
            0,
        );
        let rhs_3 = x86_64::_mm256_setr_epi32(
            w_b1.value as i32,
            0,
            w_b2.value as i32,
            0,
            w_b3.value as i32,
            0,
            b[0].value as i32,
            0,
        );

        let mul_0 = x86_64::_mm256_mul_epu32(lhs_0, rhs_0);
        let mul_1 = x86_64::_mm256_mul_epu32(lhs_1, rhs_1);
        let mul_2 = x86_64::_mm256_mul_epu32(lhs_2, rhs_2);
        let mul_3 = x86_64::_mm256_mul_epu32(lhs_3, rhs_3);

        let dot_01 = x86_64::_mm256_add_epi64(mul_0, mul_1);
        let dot_23 = x86_64::_mm256_add_epi64(mul_2, mul_3);
        let dot = x86_64::_mm256_add_epi64(dot_01, dot_23);

        let mu_mm256 = x86_64::_mm512_castsi512_si256(FP::PACKED_MU);
        let p_mm256 = x86_64::_mm512_castsi512_si256(FP::PACKED_P);

        // We only care about the top 32 bits of dot as the bottom 32 bits will
        // be cancelled out.
        // Those bits currently lie in [0, 2P) so we reduce them to [0, P)
        let dot_sub = x86_64::_mm256_sub_epi32(dot, p_mm256);
        let dot_prime = x86_64::_mm256_min_epu32(dot, dot_sub);

        let q = x86_64::_mm256_mul_epu32(dot, mu_mm256);
        let q_p = x86_64::_mm256_mul_epu32(q, p_mm256);

        let t = x86_64::_mm256_sub_epi32(dot_prime, q_p);
        let corr = x86_64::_mm256_add_epi32(t, p_mm256);
        transmute(x86_64::_mm256_min_epu32(t, corr))
    };

    res[0] = dot_product[1];
    res[1] = dot_product[3];
    res[2] = dot_product[5];
    res[3] = dot_product[7];
}

/// Squaring in a quartic binomial extension field (`X^4 - W`).
#[inline]
pub(crate) fn quartic_square_packed<FP, const WIDTH: usize>(
    a: &[MontyField31<FP>; WIDTH],
    res: &mut [MontyField31<FP>; WIDTH],
) where
    FP: FieldParameters + BinomialExtensionData<WIDTH>,
{
    assert_eq!(WIDTH, 4);

    let w_a2 = FP::mul_w(a[2]);
    let w_a3 = FP::mul_w(a[3]);

    // Constant term = a0*a0 + a2*(w*a2) + (2*a1)*(w*a3)
    // Linear term   = (2*a0)*a1 + (2*a2)*(w*a3)
    // Square term   = a1*a1 + a3*(w*a3) + (2*a0)*a2
    // Cubic term    = (2*a0)*a3 + (2*a1)*a2
    unsafe {
        let a128 = load_4_epi32(a);
        let p128 = x86_64::_mm512_castsi512_si128(FP::PACKED_P);
        let a_sum = x86_64::_mm_add_epi32(a128, a128);
        let a_dbl128 = x86_64::_mm_min_epu32(a_sum, x86_64::_mm_sub_epi32(a_sum, p128));
        let t_lhs =
            x86_64::_mm256_inserti128_si256::<1>(x86_64::_mm256_castsi128_si256(a128), a_dbl128);

        let wa128 = x86_64::_mm_setr_epi32(w_a2.value as i32, w_a3.value as i32, 0, 0);
        let t_rhs =
            x86_64::_mm256_inserti128_si256::<1>(x86_64::_mm256_castsi128_si256(a128), wa128);

        let idx_l0: __m256i = transmute([0u32, 0, 4, 0, 1, 0, 4, 0]);
        let idx_r0: __m256i = transmute([0u32, 0, 1, 0, 1, 0, 3, 0]);
        let idx_l1: __m256i = transmute([2u32, 0, 6, 0, 3, 0, 5, 0]);
        let idx_r1: __m256i = transmute([4u32, 0, 5, 0, 5, 0, 2, 0]);
        let idx_l2: __m256i = transmute([5u32, 0, 0, 0, 4, 0, 0, 0]);
        let idx_r2: __m256i = transmute([5u32, 0, 6, 0, 2, 0, 6, 0]);
        let pack_odd: __m256i = transmute([1u32, 3, 5, 7, 0, 0, 0, 0]);

        let m0 = x86_64::_mm256_mul_epu32(
            x86_64::_mm256_permutevar8x32_epi32(t_lhs, idx_l0),
            x86_64::_mm256_permutevar8x32_epi32(t_rhs, idx_r0),
        );
        let m1 = x86_64::_mm256_mul_epu32(
            x86_64::_mm256_permutevar8x32_epi32(t_lhs, idx_l1),
            x86_64::_mm256_permutevar8x32_epi32(t_rhs, idx_r1),
        );
        let m2 = x86_64::_mm256_mul_epu32(
            x86_64::_mm256_permutevar8x32_epi32(t_lhs, idx_l2),
            x86_64::_mm256_permutevar8x32_epi32(t_rhs, idx_r2),
        );

        // At most 3 products per lane: `<= 3*(P - 1)^2 < 2 * 2^32 * P < 2^64`.
        let dot = x86_64::_mm256_add_epi64(x86_64::_mm256_add_epi64(m0, m1), m2);

        let red = monty_red_64_to_odd32_256::<FP>(dot);
        let packed = x86_64::_mm256_permutevar8x32_epi32(red, pack_odd);
        store_4_epi32(x86_64::_mm256_castsi256_si128(packed), res);
    }
}

/// Multiplication in a quintic binomial extension field (`X^5 - W`).
#[inline]
pub(crate) fn quintic_mul_packed<FP, const WIDTH: usize>(
    a: &[MontyField31<FP>; WIDTH],
    b: &[MontyField31<FP>; WIDTH],
    res: &mut [MontyField31<FP>; WIDTH],
) where
    FP: FieldParameters + BinomialExtensionData<WIDTH>,
{
    assert_eq!(WIDTH, 5);

    // Constant term = a0*b0 + w(a1*b4 + a2*b3 + a3*b2 + a4*b1)
    // Linear term   = a0*b1 + a1*b0 + w(a2*b4 + a3*b3 + a4*b2)
    // Square term   = a0*b2 + a1*b1 + a2*b0 + w(a3*b4 + a4*b3)
    // Cubic term    = a0*b3 + a1*b2 + a2*b1 + a3*b0 + w*a4*b4
    // Quartic term  = a0*b4 + a1*b3 + a2*b2 + a3*b1 + a4*b0
    //
    // Compute all 5 coefficients directly in the low 5 64-bit lanes of a single `__m512i`,
    // fold the 4-term partial sum below `2^32 * P`, add the 5th term, and perform one
    // 64-bit-lane Montgomery reduction.
    unsafe {
        let b_vec = load_5_epi32(b);
        let wb_vec = FP::mul_w(PackedMontyField31AVX512::from_vector(b_vec)).to_vector();
        let table = x86_64::_mm512_inserti64x4::<1>(b_vec, x86_64::_mm512_castsi512_si256(wb_vec));

        let idx0: __m512i = transmute([0u32, 0, 1, 0, 2, 0, 3, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
        let idx1: __m512i = transmute([12u32, 0, 0, 0, 1, 0, 2, 0, 3, 0, 0, 0, 0, 0, 0, 0]);
        let idx2: __m512i = transmute([11u32, 0, 12, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        let idx3: __m512i = transmute([10u32, 0, 11, 0, 12, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        let idx4: __m512i = transmute([9u32, 0, 10, 0, 11, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let pack_odd: __m512i = transmute([1u32, 3, 5, 7, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

        let lhs0 = x86_64::_mm512_set1_epi32(a[0].value as i32);
        let lhs1 = x86_64::_mm512_set1_epi32(a[1].value as i32);
        let lhs2 = x86_64::_mm512_set1_epi32(a[2].value as i32);
        let lhs3 = x86_64::_mm512_set1_epi32(a[3].value as i32);
        let lhs4 = x86_64::_mm512_set1_epi32(a[4].value as i32);

        let m0 = x86_64::_mm512_mul_epu32(lhs0, x86_64::_mm512_permutexvar_epi32(idx0, table));
        let m1 = x86_64::_mm512_mul_epu32(lhs1, x86_64::_mm512_permutexvar_epi32(idx1, table));
        let m2 = x86_64::_mm512_mul_epu32(lhs2, x86_64::_mm512_permutexvar_epi32(idx2, table));
        let m3 = x86_64::_mm512_mul_epu32(lhs3, x86_64::_mm512_permutexvar_epi32(idx3, table));
        let m4 = x86_64::_mm512_mul_epu32(lhs4, x86_64::_mm512_permutexvar_epi32(idx4, table));

        // `s03 <= 4*(P - 1)^2 < 2 * 2^32 * P`; folding brings it below `2^32 * P`,
        // so `s03_f + m4 < 2^32 * P + P^2 < 2 * 2^32 * P < 2^64`.
        let s03 = x86_64::_mm512_add_epi64(
            x86_64::_mm512_add_epi64(m0, m1),
            x86_64::_mm512_add_epi64(m2, m3),
        );
        let dot = x86_64::_mm512_add_epi64(fold_wide_min::<FP>(s03), m4);

        let red = monty_red_64_to_odd32::<FP>(dot);
        let packed = x86_64::_mm512_permutexvar_epi32(pack_odd, red);
        store_5_epi32(packed, res);
    }
}

/// Squaring in a quintic binomial extension field (`X^5 - W`).
#[inline]
pub(crate) fn quintic_square_packed<FP, const WIDTH: usize>(
    a: &[MontyField31<FP>; WIDTH],
    res: &mut [MontyField31<FP>; WIDTH],
) where
    FP: FieldParameters + BinomialExtensionData<WIDTH>,
{
    assert_eq!(WIDTH, 5);

    // Every coefficient is a 3-term dot product:
    // c0 = a0*a0 + (2*a1)*(w*a4) + (2*a2)*(w*a3)
    // c1 = a3*(w*a3) + (2*a0)*a1 + (2*a2)*(w*a4)
    // c2 = a1*a1 + (2*a0)*a2 + (2*a3)*(w*a4)
    // c3 = a4*(w*a4) + (2*a0)*a3 + (2*a1)*a2
    // c4 = a2*a2 + (2*a0)*a4 + (2*a1)*a3
    unsafe {
        let a_vec = load_5_epi32(a);
        let a_dbl = mm512_mod_add(a_vec, a_vec, FP::PACKED_P);
        let wa_vec = FP::mul_w(PackedMontyField31AVX512::from_vector(a_vec)).to_vector();

        let t_lhs = x86_64::_mm512_inserti64x4::<1>(a_vec, x86_64::_mm512_castsi512_si256(a_dbl));
        let t_rhs = x86_64::_mm512_inserti64x4::<1>(a_vec, x86_64::_mm512_castsi512_si256(wa_vec));

        let idx_l0: __m512i = transmute([0u32, 0, 3, 0, 1, 0, 4, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        let idx_r0: __m512i = transmute([0u32, 0, 11, 0, 1, 0, 12, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        let idx_l1: __m512i = transmute([9u32, 0, 8, 0, 8, 0, 8, 0, 8, 0, 0, 0, 0, 0, 0, 0]);
        let idx_r1: __m512i = transmute([12u32, 0, 1, 0, 2, 0, 3, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
        let idx_l2: __m512i = transmute([10u32, 0, 10, 0, 11, 0, 9, 0, 9, 0, 0, 0, 0, 0, 0, 0]);
        let idx_r2: __m512i = transmute([11u32, 0, 12, 0, 12, 0, 2, 0, 3, 0, 0, 0, 0, 0, 0, 0]);
        let pack_odd: __m512i = transmute([1u32, 3, 5, 7, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

        let m0 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l0, t_lhs),
            x86_64::_mm512_permutexvar_epi32(idx_r0, t_rhs),
        );
        let m1 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l1, t_lhs),
            x86_64::_mm512_permutexvar_epi32(idx_r1, t_rhs),
        );
        let m2 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l2, t_lhs),
            x86_64::_mm512_permutexvar_epi32(idx_r2, t_rhs),
        );

        // Exactly 3 products per lane: `<= 3*(P - 1)^2 < 2 * 2^32 * P < 2^64` (no fold needed).
        let dot = x86_64::_mm512_add_epi64(x86_64::_mm512_add_epi64(m0, m1), m2);

        let red = monty_red_64_to_odd32::<FP>(dot);
        let packed = x86_64::_mm512_permutexvar_epi32(pack_odd, red);
        store_5_epi32(packed, res);
    }
}

/// Multiplication in the quintic trinomial extension field (`X^5 + X^2 - 1`).
#[inline]
pub(crate) fn quintic_mul_packed_trinomial<FP: FieldParameters>(
    a: &[MontyField31<FP>; 5],
    b: &[MontyField31<FP>; 5],
    res: &mut [MontyField31<FP>; 5],
) {
    // Using `X^5 = 1 - X^2`, `X^6 = X - X^3`, `X^7 = X^2 - X^4`, `X^8 = X^3 + X^2 - 1`:
    // c0 = a0*b0 + a1*b4 + a2*b3 + a3*b2 + a4*(b1 - b4)
    // c1 = a0*b1 + a1*b0 + a2*b4 + a3*b3 + a4*b2
    // c2 = a0*b2 + a1*(b1 - b4) + a2*(b0 - b3) + a3*(b4 - b2) + a4*(b3 - b1 + b4)
    // c3 = a0*b3 + a1*b2 + a2*(b1 - b4) + a3*(b0 - b3) + a4*(b4 - b2)
    // c4 = a0*b4 + a1*b3 + a2*b2 + a3*(b1 - b4) + a4*(b0 - b3)
    unsafe {
        let b_vec = load_5_epi32(b);

        // Compute `[b0 - b3, b1 - b4, b4 - b2]` in lanes `[5, 6, 7]` in registers.
        let sub_l_idx: __m512i = transmute([0u32, 0, 0, 0, 0, 0, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0]);
        let sub_r_idx: __m512i = transmute([0u32, 0, 0, 0, 0, 3, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0]);
        let d012 = mm512_mod_sub(
            x86_64::_mm512_permutexvar_epi32(sub_l_idx, b_vec),
            x86_64::_mm512_permutexvar_epi32(sub_r_idx, b_vec),
            FP::PACKED_P,
        );
        let t1 = x86_64::_mm512_mask_blend_epi32(0b0000_0000_1110_0000, b_vec, d012);

        // Compute `b3 - (b1 - b4)` in lane 8.
        let d3_l_idx: __m512i = transmute([0u32, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]);
        let d3_r_idx: __m512i = transmute([0u32, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0]);
        let d3 = mm512_mod_sub(
            x86_64::_mm512_permutexvar_epi32(d3_l_idx, t1),
            x86_64::_mm512_permutexvar_epi32(d3_r_idx, t1),
            FP::PACKED_P,
        );
        let table = x86_64::_mm512_mask_blend_epi32(1 << 8, t1, d3);

        let idx0: __m512i = transmute([0u32, 0, 1, 0, 2, 0, 3, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
        let idx1: __m512i = transmute([4u32, 0, 0, 0, 6, 0, 2, 0, 3, 0, 0, 0, 0, 0, 0, 0]);
        let idx2: __m512i = transmute([3u32, 0, 4, 0, 5, 0, 6, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        let idx3: __m512i = transmute([2u32, 0, 3, 0, 7, 0, 5, 0, 6, 0, 0, 0, 0, 0, 0, 0]);
        let idx4: __m512i = transmute([6u32, 0, 2, 0, 8, 0, 7, 0, 5, 0, 0, 0, 0, 0, 0, 0]);
        let pack_odd: __m512i = transmute([1u32, 3, 5, 7, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

        let lhs0 = x86_64::_mm512_set1_epi32(a[0].value as i32);
        let lhs1 = x86_64::_mm512_set1_epi32(a[1].value as i32);
        let lhs2 = x86_64::_mm512_set1_epi32(a[2].value as i32);
        let lhs3 = x86_64::_mm512_set1_epi32(a[3].value as i32);
        let lhs4 = x86_64::_mm512_set1_epi32(a[4].value as i32);

        let m0 = x86_64::_mm512_mul_epu32(lhs0, x86_64::_mm512_permutexvar_epi32(idx0, table));
        let m1 = x86_64::_mm512_mul_epu32(lhs1, x86_64::_mm512_permutexvar_epi32(idx1, table));
        let m2 = x86_64::_mm512_mul_epu32(lhs2, x86_64::_mm512_permutexvar_epi32(idx2, table));
        let m3 = x86_64::_mm512_mul_epu32(lhs3, x86_64::_mm512_permutexvar_epi32(idx3, table));
        let m4 = x86_64::_mm512_mul_epu32(lhs4, x86_64::_mm512_permutexvar_epi32(idx4, table));

        let s03 = x86_64::_mm512_add_epi64(
            x86_64::_mm512_add_epi64(m0, m1),
            x86_64::_mm512_add_epi64(m2, m3),
        );
        let dot = x86_64::_mm512_add_epi64(fold_wide_min::<FP>(s03), m4);

        let red = monty_red_64_to_odd32::<FP>(dot);
        let packed = x86_64::_mm512_permutexvar_epi32(pack_odd, red);
        store_5_epi32(packed, res);
    }
}

/// Squaring in the quintic trinomial extension field (`X^5 + X^2 - 1`).
#[inline]
pub(crate) fn quintic_square_packed_trinomial<FP: FieldParameters>(
    a: &[MontyField31<FP>; 5],
    res: &mut [MontyField31<FP>; 5],
) {
    // Every coefficient of `a^2 mod (X^5 + X^2 - 1)` factors into a 3-term dot product:
    // c0 = a0*a0 + (2*a1 - a4)*a4 + (2*a2)*a3
    // c1 = a3*a3 + (2*a0)*a1 + (2*a2)*a4
    // c2 = (a1 - 2*a4)*a1 + (2*a3 + a4)*a4 + (2*a2)*(a0 - a3)
    // c3 = a4*a4 + (2*a0 - a3)*a3 + (2*a2)*(a1 - a4)
    // c4 = a2*a2 + (2*a1)*a3 + (2*a4)*(a0 - a3)
    unsafe {
        let a_vec = load_5_epi32(a);
        let a_dbl = mm512_mod_add(a_vec, a_vec, FP::PACKED_P);
        // `base` holds `a0..a4` in lanes `0..5` and `2*a0..2*a4` in lanes `8..13`.
        let base = x86_64::_mm512_inserti64x4::<1>(a_vec, x86_64::_mm512_castsi512_si256(a_dbl));

        // Compute `[a0-a3, a1-a4, 2*a1-a4, a1-2*a4, 2*a0-a3]` in free lanes `[5, 6, 7, 13, 14]`
        // and `2*a3 + a4` in lane `15`, reusing the same two permutations.
        let op_l_idx: __m512i = transmute([0u32, 0, 0, 0, 0, 0, 1, 9, 0, 0, 0, 0, 0, 1, 8, 11]);
        let op_r_idx: __m512i = transmute([0u32, 0, 0, 0, 0, 3, 4, 4, 0, 0, 0, 0, 0, 12, 3, 4]);
        let op_l = x86_64::_mm512_permutexvar_epi32(op_l_idx, base);
        let op_r = x86_64::_mm512_permutexvar_epi32(op_r_idx, base);

        let diffs = mm512_mod_sub(op_l, op_r, FP::PACKED_P);
        let sum15 = mm512_mod_add(op_l, op_r, FP::PACKED_P);

        let table = x86_64::_mm512_mask_blend_epi32(0b0110_0000_1110_0000, base, diffs);
        let table = x86_64::_mm512_mask_blend_epi32(0b1000_0000_0000_0000, table, sum15);

        let idx_l0: __m512i = transmute([0u32, 0, 3, 0, 13, 0, 4, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        let idx_r0: __m512i = transmute([0u32, 0, 3, 0, 1, 0, 4, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        let idx_l1: __m512i = transmute([7u32, 0, 8, 0, 15, 0, 14, 0, 9, 0, 0, 0, 0, 0, 0, 0]);
        let idx_r1: __m512i = transmute([4u32, 0, 1, 0, 4, 0, 3, 0, 3, 0, 0, 0, 0, 0, 0, 0]);
        let idx_l2: __m512i = transmute([10u32, 0, 10, 0, 10, 0, 10, 0, 12, 0, 0, 0, 0, 0, 0, 0]);
        let idx_r2: __m512i = transmute([3u32, 0, 4, 0, 5, 0, 6, 0, 5, 0, 0, 0, 0, 0, 0, 0]);
        let pack_odd: __m512i = transmute([1u32, 3, 5, 7, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

        let m0 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l0, table),
            x86_64::_mm512_permutexvar_epi32(idx_r0, table),
        );
        let m1 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l1, table),
            x86_64::_mm512_permutexvar_epi32(idx_r1, table),
        );
        let m2 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l2, table),
            x86_64::_mm512_permutexvar_epi32(idx_r2, table),
        );

        // Exactly 3 products per lane: `<= 3*(P - 1)^2 < 2 * 2^32 * P < 2^64` (no fold needed).
        let dot = x86_64::_mm512_add_epi64(x86_64::_mm512_add_epi64(m0, m1), m2);

        let red = monty_red_64_to_odd32::<FP>(dot);
        let packed = x86_64::_mm512_permutexvar_epi32(pack_odd, red);
        store_5_epi32(packed, res);
    }
}

/// Multiplication in an octic binomial extension field (`X^8 - W`).
#[inline]
pub(crate) fn octic_mul_packed<FP, const WIDTH: usize>(
    a: &[MontyField31<FP>; WIDTH],
    b: &[MontyField31<FP>; WIDTH],
    res: &mut [MontyField31<FP>; WIDTH],
) where
    FP: FieldParameters + BinomialExtensionData<WIDTH>,
{
    assert_eq!(WIDTH, 8);

    // All 8 output coefficients fit directly in the 8 64-bit lanes of a single `__m512i`.
    // Splitting the 8 terms into two 4-term groups folded below `2^32 * P` lets all 8
    // coefficients share one single 64-bit-lane Montgomery reduction.
    unsafe {
        let b_vec = load_8_epi32(b);
        let wb_vec = FP::mul_w(PackedMontyField31AVX512::from_vector(b_vec)).to_vector();
        let table = x86_64::_mm512_inserti64x4::<1>(b_vec, x86_64::_mm512_castsi512_si256(wb_vec));

        let idx0: __m512i = transmute([0u32, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0]);
        let idx1: __m512i = transmute([15u32, 0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0]);
        let idx2: __m512i = transmute([14u32, 0, 15, 0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0]);
        let idx3: __m512i = transmute([13u32, 0, 14, 0, 15, 0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0]);
        let idx4: __m512i = transmute([12u32, 0, 13, 0, 14, 0, 15, 0, 0, 0, 1, 0, 2, 0, 3, 0]);
        let idx5: __m512i = transmute([11u32, 0, 12, 0, 13, 0, 14, 0, 15, 0, 0, 0, 1, 0, 2, 0]);
        let idx6: __m512i = transmute([10u32, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0, 0, 0, 1, 0]);
        let idx7: __m512i = transmute([9u32, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0, 0, 0]);
        let pack_odd: __m512i = transmute([1u32, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0]);

        let m0 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_set1_epi32(a[0].value as i32),
            x86_64::_mm512_permutexvar_epi32(idx0, table),
        );
        let m1 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_set1_epi32(a[1].value as i32),
            x86_64::_mm512_permutexvar_epi32(idx1, table),
        );
        let m2 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_set1_epi32(a[2].value as i32),
            x86_64::_mm512_permutexvar_epi32(idx2, table),
        );
        let m3 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_set1_epi32(a[3].value as i32),
            x86_64::_mm512_permutexvar_epi32(idx3, table),
        );
        let s03 = x86_64::_mm512_add_epi64(
            x86_64::_mm512_add_epi64(m0, m1),
            x86_64::_mm512_add_epi64(m2, m3),
        );

        let m4 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_set1_epi32(a[4].value as i32),
            x86_64::_mm512_permutexvar_epi32(idx4, table),
        );
        let m5 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_set1_epi32(a[5].value as i32),
            x86_64::_mm512_permutexvar_epi32(idx5, table),
        );
        let m6 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_set1_epi32(a[6].value as i32),
            x86_64::_mm512_permutexvar_epi32(idx6, table),
        );
        let m7 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_set1_epi32(a[7].value as i32),
            x86_64::_mm512_permutexvar_epi32(idx7, table),
        );
        let s47 = x86_64::_mm512_add_epi64(
            x86_64::_mm512_add_epi64(m4, m5),
            x86_64::_mm512_add_epi64(m6, m7),
        );

        let dot = x86_64::_mm512_add_epi64(fold_wide_min::<FP>(s03), fold_wide_min::<FP>(s47));

        let red = monty_red_64_to_odd32::<FP>(dot);
        let packed = x86_64::_mm512_permutexvar_epi32(pack_odd, red);
        store_8_epi32(packed, res);
    }
}

/// Squaring in an octic binomial extension field (`X^8 - W`).
#[inline]
pub(crate) fn octic_square_packed<FP, const WIDTH: usize>(
    a: &[MontyField31<FP>; WIDTH],
    res: &mut [MontyField31<FP>; WIDTH],
) where
    FP: FieldParameters + BinomialExtensionData<WIDTH>,
{
    assert_eq!(WIDTH, 8);

    // c0 = a0*a0 + (2*a1)*(w*a7) + (2*a2)*(w*a6) + (2*a3)*(w*a5) + a4*(w*a4)
    // c1 = (2*a0)*a1 + (2*a2)*(w*a7) + (2*a3)*(w*a6) + (2*a4)*(w*a5)
    // c2 = (2*a0)*a2 + a1*a1 + (2*a3)*(w*a7) + (2*a4)*(w*a6) + a5*(w*a5)
    // c3 = (2*a0)*a3 + (2*a1)*a2 + (2*a4)*(w*a7) + (2*a5)*(w*a6)
    // c4 = (2*a0)*a4 + (2*a1)*a3 + a2*a2 + (2*a5)*(w*a7) + a6*(w*a6)
    // c5 = (2*a0)*a5 + (2*a1)*a4 + (2*a2)*a3 + (2*a6)*(w*a7)
    // c6 = (2*a0)*a6 + (2*a1)*a5 + (2*a2)*a4 + a3*a3 + a7*(w*a7)
    // c7 = (2*a0)*a7 + (2*a1)*a6 + (2*a2)*a5 + (2*a3)*a4
    unsafe {
        let a_vec = load_8_epi32(a);
        let a_dbl = mm512_mod_add(a_vec, a_vec, FP::PACKED_P);
        let wa_vec = FP::mul_w(PackedMontyField31AVX512::from_vector(a_vec)).to_vector();

        let t_lhs = x86_64::_mm512_inserti64x4::<1>(a_vec, x86_64::_mm512_castsi512_si256(a_dbl));
        let t_rhs = x86_64::_mm512_inserti64x4::<1>(a_vec, x86_64::_mm512_castsi512_si256(wa_vec));

        let idx_l0: __m512i = transmute([0u32, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0]);
        let idx_r0: __m512i = transmute([0u32, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0]);
        let idx_l1: __m512i = transmute([9u32, 0, 10, 0, 1, 0, 9, 0, 9, 0, 9, 0, 9, 0, 9, 0]);
        let idx_r1: __m512i = transmute([15u32, 0, 15, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0]);
        let idx_l2: __m512i = transmute([10u32, 0, 11, 0, 11, 0, 12, 0, 2, 0, 10, 0, 10, 0, 10, 0]);
        let idx_r2: __m512i = transmute([14u32, 0, 14, 0, 15, 0, 15, 0, 2, 0, 3, 0, 4, 0, 5, 0]);
        let idx_l3: __m512i = transmute([11u32, 0, 12, 0, 12, 0, 13, 0, 13, 0, 14, 0, 3, 0, 11, 0]);
        let idx_r3: __m512i = transmute([13u32, 0, 13, 0, 14, 0, 14, 0, 15, 0, 15, 0, 3, 0, 4, 0]);
        let idx_l4: __m512i = transmute([4u32, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7, 0, 0, 0]);
        let idx_r4: __m512i = transmute([12u32, 0, 0, 0, 13, 0, 0, 0, 14, 0, 0, 0, 15, 0, 0, 0]);
        let pack_odd: __m512i = transmute([1u32, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0]);

        let m0 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l0, t_lhs),
            x86_64::_mm512_permutexvar_epi32(idx_r0, t_rhs),
        );
        let m1 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l1, t_lhs),
            x86_64::_mm512_permutexvar_epi32(idx_r1, t_rhs),
        );
        let m2 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l2, t_lhs),
            x86_64::_mm512_permutexvar_epi32(idx_r2, t_rhs),
        );
        let m3 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_permutexvar_epi32(idx_l3, t_lhs),
            x86_64::_mm512_permutexvar_epi32(idx_r3, t_rhs),
        );
        // Zero-mask odd 64-bit lanes (32-bit lanes 2, 6, 10, 14) so only even lanes get the 5th term.
        let m4 = x86_64::_mm512_mul_epu32(
            x86_64::_mm512_maskz_permutexvar_epi32(0x1111, idx_l4, t_lhs),
            x86_64::_mm512_permutexvar_epi32(idx_r4, t_rhs),
        );

        let s03 = x86_64::_mm512_add_epi64(
            x86_64::_mm512_add_epi64(m0, m1),
            x86_64::_mm512_add_epi64(m2, m3),
        );
        let dot = x86_64::_mm512_add_epi64(fold_wide_min::<FP>(s03), m4);

        let red = monty_red_64_to_odd32::<FP>(dot);
        let packed = x86_64::_mm512_permutexvar_epi32(pack_odd, red);
        store_8_epi32(packed, res);
    }
}

/// Multiplication by a base field element in a binomial extension field.
#[inline]
pub(crate) fn base_mul_packed<FP, const WIDTH: usize>(
    a: [MontyField31<FP>; WIDTH],
    b: MontyField31<FP>,
    res: &mut [MontyField31<FP>; WIDTH],
) where
    FP: FieldParameters,
{
    match WIDTH {
        1 => res[0] = a[0] * b,
        4 => {
            let out: [MontyField31<FP>; 8] = unsafe {
                let lhs: __m256i =
                    transmute([a[0].value, a[1].value, a[2].value, a[3].value, 0, 0, 0, 0]);
                let prod = mul_256::<FP>(lhs, b.value as i32);
                transmute(prod)
            };

            res.copy_from_slice(&out[..4]);
        }
        5 => {
            let out: [MontyField31<FP>; 8] = unsafe {
                let lhs: __m256i = transmute([
                    a[0].value, a[1].value, a[2].value, a[3].value, a[4].value, 0, 0, 0,
                ]);
                let prod = mul_256::<FP>(lhs, b.value as i32);
                transmute(prod)
            };

            res.copy_from_slice(&out[..5]);
        }
        8 => {
            let out: [MontyField31<FP>; 8] = unsafe {
                let lhs: __m256i = transmute([
                    a[0].value, a[1].value, a[2].value, a[3].value, a[4].value, a[5].value,
                    a[6].value, a[7].value,
                ]);
                let prod = mul_256::<FP>(lhs, b.value as i32);
                transmute(prod)
            };

            res.copy_from_slice(&out);
        }
        _ => panic!("Unsupported binomial extension degree: {}", WIDTH),
    }
}
