use p3_field::extension::{
    Binomial, BinomiallyExtendable, ExtensionAlgebra, HasTwoAdicBinomialExtension,
    HasTwoAdicQuinticExtension, QuinticTrinomial, QuinticTrinomialExtendable, binomial_square,
};
use p3_field::{
    PrimeCharacteristicRing, TwoAdicField, field_to_array, packed_mod_add, packed_mod_sub,
};

use crate::utils::{add, sub};
use crate::{
    BinomialExtensionData, FieldParameters, MontyField31, TrinomialQuinticData, TwoAdicData,
    base_mul_packed, octic_mul_packed, octic_square_packed, quartic_mul_packed,
    quartic_square_packed, quintic_mul_packed, quintic_mul_packed_trinomial, quintic_square_packed,
    quintic_square_packed_trinomial,
};

// If a field implements BinomialExtensionData<WIDTH> then there is a natural
// field extension of degree WIDTH we can define.
// We perform no checks to make sure the data given in BinomialExtensionData<WIDTH> is valid and
// corresponds to an actual field extension. Ensuring that is left to the implementer.

impl<const WIDTH: usize, FP> ExtensionAlgebra<Self, WIDTH, Binomial<Self>> for MontyField31<FP>
where
    FP: BinomialExtensionData<WIDTH> + FieldParameters,
{
    // On NEON the vectorized `ext_base_mul` and `ext_add` beat one delayed reduction per coordinate.
    const DELAYED_MIXED_DOT_PRODUCT: bool = !cfg!(target_arch = "aarch64");

    #[inline(always)]
    fn ext_mul(a: &[Self; WIDTH], b: &[Self; WIDTH], res: &mut [Self; WIDTH]) {
        match WIDTH {
            4 => quartic_mul_packed(a, b, res),
            5 => quintic_mul_packed(a, b, res),
            8 => octic_mul_packed(a, b, res),
            _ => panic!("Unsupported binomial extension degree: {}", WIDTH),
        }
    }

    #[inline(always)]
    fn ext_add(a: &[Self; WIDTH], b: &[Self; WIDTH]) -> [Self; WIDTH] {
        let mut res = [Self::ZERO; WIDTH];
        unsafe {
            // Safe as Self is repr(transparent) and stores a single u32.
            let a: &[u32; WIDTH] = &*(a.as_ptr() as *const [u32; WIDTH]);
            let b: &[u32; WIDTH] = &*(b.as_ptr() as *const [u32; WIDTH]);
            let res: &mut [u32; WIDTH] = &mut *(res.as_mut_ptr() as *mut [u32; WIDTH]);

            packed_mod_add(a, b, res, FP::PRIME, add::<FP>);
        }
        res
    }

    #[inline(always)]
    fn ext_sub(a: &[Self; WIDTH], b: &[Self; WIDTH]) -> [Self; WIDTH] {
        let mut res = [Self::ZERO; WIDTH];
        unsafe {
            // Safe as Self is repr(transparent) and stores a single u32.
            let a: &[u32; WIDTH] = &*(a.as_ptr() as *const [u32; WIDTH]);
            let b: &[u32; WIDTH] = &*(b.as_ptr() as *const [u32; WIDTH]);
            let res: &mut [u32; WIDTH] = &mut *(res.as_mut_ptr() as *mut [u32; WIDTH]);

            packed_mod_sub(a, b, res, FP::PRIME, sub::<FP>);
        }
        res
    }

    #[inline(always)]
    fn ext_base_mul(lhs: [Self; WIDTH], rhs: Self) -> [Self; WIDTH] {
        let mut res = [Self::ZERO; WIDTH];
        base_mul_packed(lhs, rhs, &mut res);
        res
    }

    #[inline(always)]
    fn ext_square(a: &[Self; WIDTH], res: &mut [Self; WIDTH]) {
        match WIDTH {
            4 => quartic_square_packed(a, res),
            5 => quintic_square_packed(a, res),
            8 => octic_square_packed(a, res),
            _ => binomial_square::<Self, Self, WIDTH>(
                a,
                res,
                <Self as BinomiallyExtendable<WIDTH>>::W,
            ),
        }
    }
}

impl<const WIDTH: usize, FP> BinomiallyExtendable<WIDTH> for MontyField31<FP>
where
    FP: BinomialExtensionData<WIDTH> + FieldParameters,
{
    fn binomial_algebra_id() -> alloc::vec::Vec<u8> {
        use p3_field::PrimeField32;
        alloc::format!("p3-power-basis-v1:X^{WIDTH}-{}", FP::W.as_canonical_u32()).into_bytes()
    }

    const W: Self = FP::W;

    const DTH_ROOT: Self = FP::DTH_ROOT;

    const EXT_GENERATOR: [Self; WIDTH] = FP::EXT_GENERATOR;
}

impl<const WIDTH: usize, FP> HasTwoAdicBinomialExtension<WIDTH> for MontyField31<FP>
where
    FP: BinomialExtensionData<WIDTH> + TwoAdicData + FieldParameters,
{
    const EXT_TWO_ADICITY: usize = FP::EXT_TWO_ADICITY;

    fn ext_two_adic_generator(bits: usize) -> [Self; WIDTH] {
        const {
            assert!(FP::EXT_TWO_ADICITY >= FP::TWO_ADICITY);
        }
        assert!(bits <= Self::EXT_TWO_ADICITY);
        if bits <= FP::TWO_ADICITY {
            field_to_array(Self::two_adic_generator(bits))
        } else {
            FP::TWO_ADIC_EXTENSION_GENERATORS.as_ref()[bits - FP::TWO_ADICITY - 1]
        }
    }
}

impl<FP> ExtensionAlgebra<Self, 5, QuinticTrinomial> for MontyField31<FP>
where
    FP: TrinomialQuinticData + FieldParameters,
{
    // On NEON the vectorized `ext_base_mul` and `ext_add` beat one delayed reduction per coordinate.
    const DELAYED_MIXED_DOT_PRODUCT: bool = !cfg!(target_arch = "aarch64");

    #[inline(always)]
    fn ext_mul(a: &[Self; 5], b: &[Self; 5], res: &mut [Self; 5]) {
        quintic_mul_packed_trinomial(a, b, res);
    }

    #[inline(always)]
    fn ext_square(a: &[Self; 5], res: &mut [Self; 5]) {
        quintic_square_packed_trinomial(a, res);
    }

    #[inline(always)]
    fn ext_add(a: &[Self; 5], b: &[Self; 5]) -> [Self; 5] {
        let mut res = [Self::ZERO; 5];
        unsafe {
            let a: &[u32; 5] = &*(a.as_ptr() as *const [u32; 5]);
            let b: &[u32; 5] = &*(b.as_ptr() as *const [u32; 5]);
            let res: &mut [u32; 5] = &mut *(res.as_mut_ptr() as *mut [u32; 5]);
            packed_mod_add(a, b, res, FP::PRIME, add::<FP>);
        }
        res
    }

    #[inline(always)]
    fn ext_sub(a: &[Self; 5], b: &[Self; 5]) -> [Self; 5] {
        let mut res = [Self::ZERO; 5];
        unsafe {
            let a: &[u32; 5] = &*(a.as_ptr() as *const [u32; 5]);
            let b: &[u32; 5] = &*(b.as_ptr() as *const [u32; 5]);
            let res: &mut [u32; 5] = &mut *(res.as_mut_ptr() as *mut [u32; 5]);
            packed_mod_sub(a, b, res, FP::PRIME, sub::<FP>);
        }
        res
    }

    #[inline(always)]
    fn ext_base_mul(lhs: [Self; 5], rhs: Self) -> [Self; 5] {
        let mut res = [Self::ZERO; 5];
        base_mul_packed(lhs, rhs, &mut res);
        res
    }
}

impl<FP> QuinticTrinomialExtendable for MontyField31<FP>
where
    FP: TrinomialQuinticData + FieldParameters,
{
    const FROBENIUS_COEFFS: [[Self; 5]; 4] = FP::FROBENIUS_COEFFS;

    const EXT_GENERATOR: [Self; 5] = FP::EXT_GENERATOR;
}

impl<FP> HasTwoAdicQuinticExtension for MontyField31<FP>
where
    FP: TrinomialQuinticData + TwoAdicData + FieldParameters,
{
    const EXT_TWO_ADICITY: usize = FP::EXT_TWO_ADICITY;

    fn ext_two_adic_generator(bits: usize) -> [Self; 5] {
        assert!(bits <= Self::EXT_TWO_ADICITY);
        if bits <= FP::TWO_ADICITY {
            field_to_array(Self::two_adic_generator(bits))
        } else {
            FP::TWO_ADIC_EXTENSION_GENERATORS.as_ref()[bits - FP::TWO_ADICITY - 1]
        }
    }
}

#[cfg(test)]
mod tests {
    use p3_field::Algebra;
    use p3_field::extension::{
        binomial_square, octic_mul, quartic_mul, quintic_mul, quintic_square, trinomial_quintic_mul,
    };
    use proptest::prelude::*;

    use super::*;
    use crate::{MontyParameters, PackedMontyParameters};

    #[derive(Copy, Clone, Default, Debug, Eq, Hash, PartialEq)]
    struct TestBB;
    impl MontyParameters for TestBB {
        const PRIME: u32 = 0x7800_0001;
        const MONTY_BITS: u32 = 32;
        const MONTY_MU: u32 = 0x8800_0001;
    }

    #[derive(Copy, Clone, Default, Debug, Eq, Hash, PartialEq)]
    struct TestKB;
    impl MontyParameters for TestKB {
        const PRIME: u32 = 0x7f00_0001;
        const MONTY_BITS: u32 = 32;
        const MONTY_MU: u32 = 0x8100_0001;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    mod arch_params {
        use core::arch::x86_64::__m512i;
        use core::mem::transmute;

        use super::{TestBB, TestKB};
        use crate::{MontyParameters, MontyParametersAVX512};

        impl MontyParametersAVX512 for TestBB {
            const PACKED_P: __m512i = unsafe { transmute([Self::PRIME; 16]) };
            const PACKED_MU: __m512i = unsafe { transmute([Self::MONTY_MU; 16]) };
        }
        impl MontyParametersAVX512 for TestKB {
            const PACKED_P: __m512i = unsafe { transmute([Self::PRIME; 16]) };
            const PACKED_MU: __m512i = unsafe { transmute([Self::MONTY_MU; 16]) };
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    ))]
    mod arch_params {
        use core::arch::x86_64::__m256i;
        use core::mem::transmute;

        use super::{TestBB, TestKB};
        use crate::{MontyParameters, MontyParametersAVX2};

        impl MontyParametersAVX2 for TestBB {
            const PACKED_P: __m256i = unsafe { transmute([Self::PRIME; 8]) };
            const PACKED_MU: __m256i = unsafe { transmute([Self::MONTY_MU; 8]) };
        }
        impl MontyParametersAVX2 for TestKB {
            const PACKED_P: __m256i = unsafe { transmute([Self::PRIME; 8]) };
            const PACKED_MU: __m256i = unsafe { transmute([Self::MONTY_MU; 8]) };
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    mod arch_params {
        use core::arch::aarch64::{int32x4_t, uint32x4_t};
        use core::mem::transmute;

        use super::{TestBB, TestKB};
        use crate::{MontyParameters, MontyParametersNeon};

        impl MontyParametersNeon for TestBB {
            const PACKED_P: uint32x4_t = unsafe { transmute([Self::PRIME; 4]) };
            const PACKED_MU: int32x4_t = unsafe { transmute([Self::MONTY_MU; 4]) };
        }
        impl MontyParametersNeon for TestKB {
            const PACKED_P: uint32x4_t = unsafe { transmute([Self::PRIME; 4]) };
            const PACKED_MU: int32x4_t = unsafe { transmute([Self::MONTY_MU; 4]) };
        }
    }

    impl PackedMontyParameters for TestBB {}
    impl PackedMontyParameters for TestKB {}

    impl FieldParameters for TestBB {
        const MONTY_GEN: MontyField31<Self> = MontyField31::new(31);
    }
    impl FieldParameters for TestKB {
        const MONTY_GEN: MontyField31<Self> = MontyField31::new(3);
    }

    impl BinomialExtensionData<4> for TestBB {
        const W: MontyField31<Self> = MontyField31::new(11);
        const DTH_ROOT: MontyField31<Self> = MontyField31::new(1_728_404_513);
        const EXT_GENERATOR: [MontyField31<Self>; 4] = MontyField31::new_array([8, 1, 0, 0]);
        const EXT_TWO_ADICITY: usize = 29;
        type ArrayLike = [[MontyField31<Self>; 4]; 0];
        const TWO_ADIC_EXTENSION_GENERATORS: Self::ArrayLike = [];
    }
    impl BinomialExtensionData<5> for TestBB {
        const W: MontyField31<Self> = MontyField31::new(2);
        #[inline(always)]
        fn mul_w<A: Algebra<MontyField31<Self>>>(a: A) -> A {
            a.double()
        }
        const DTH_ROOT: MontyField31<Self> = MontyField31::new(815_036_133);
        const EXT_GENERATOR: [MontyField31<Self>; 5] = MontyField31::new_array([8, 1, 0, 0, 0]);
        const EXT_TWO_ADICITY: usize = 27;
        type ArrayLike = [[MontyField31<Self>; 5]; 0];
        const TWO_ADIC_EXTENSION_GENERATORS: Self::ArrayLike = [];
    }
    impl BinomialExtensionData<8> for TestBB {
        const W: MontyField31<Self> = MontyField31::new(11);
        const DTH_ROOT: MontyField31<Self> = MontyField31::new(420_899_707);
        const EXT_GENERATOR: [MontyField31<Self>; 8] =
            MontyField31::new_array([5, 1, 0, 0, 0, 0, 0, 0]);
        const EXT_TWO_ADICITY: usize = 30;
        type ArrayLike = [[MontyField31<Self>; 8]; 0];
        const TWO_ADIC_EXTENSION_GENERATORS: Self::ArrayLike = [];
    }

    impl BinomialExtensionData<4> for TestKB {
        const W: MontyField31<Self> = MontyField31::new(3);
        #[inline(always)]
        fn mul_w<A: Algebra<MontyField31<Self>>>(a: A) -> A {
            a.double() + a
        }
        const DTH_ROOT: MontyField31<Self> = MontyField31::new(2_113_994_754);
        const EXT_GENERATOR: [MontyField31<Self>; 4] = MontyField31::new_array([2, 1, 0, 0]);
        const EXT_TWO_ADICITY: usize = 26;
        type ArrayLike = [[MontyField31<Self>; 4]; 0];
        const TWO_ADIC_EXTENSION_GENERATORS: Self::ArrayLike = [];
    }
    impl BinomialExtensionData<8> for TestKB {
        const W: MontyField31<Self> = MontyField31::new(3);
        #[inline(always)]
        fn mul_w<A: Algebra<MontyField31<Self>>>(a: A) -> A {
            a.double() + a
        }
        const DTH_ROOT: MontyField31<Self> = MontyField31::new(1_748_172_362);
        const EXT_GENERATOR: [MontyField31<Self>; 8] =
            MontyField31::new_array([10, 1, 0, 0, 0, 0, 0, 0]);
        const EXT_TWO_ADICITY: usize = 27;
        type ArrayLike = [[MontyField31<Self>; 8]; 0];
        const TWO_ADIC_EXTENSION_GENERATORS: Self::ArrayLike = [];
    }

    impl TrinomialQuinticData for TestKB {
        const EXT_GENERATOR: [MontyField31<Self>; 5] = MontyField31::new_array([2, 1, 0, 0, 0]);
        const EXT_TWO_ADICITY: usize = 24;
        const FROBENIUS_COEFFS: [[MontyField31<Self>; 5]; 4] = [[MontyField31::ZERO; 5]; 4];
        type ArrayLike = [[MontyField31<Self>; 5]; 0];
        const TWO_ADIC_EXTENSION_GENERATORS: Self::ArrayLike = [];
    }

    fn edge_values<FP: FieldParameters>() -> [MontyField31<FP>; 7] {
        [
            MontyField31::ZERO,
            MontyField31::ONE,
            MontyField31::TWO,
            MontyField31::NEG_ONE,
            MontyField31::new(FP::PRIME - 2),
            // Maximal raw Montgomery limb `P - 1`, maximizing intermediate 64-bit accumulators.
            MontyField31::new_monty(FP::PRIME - 1),
            MontyField31::new_monty(FP::PRIME - 2),
        ]
    }

    fn assert_canonical<FP: FieldParameters, const D: usize>(arr: &[MontyField31<FP>; D]) {
        for elem in arr {
            assert!(elem.value < FP::PRIME, "non-canonical limb {}", elem.value);
        }
    }

    fn check_binomial_edges<FP, const D: usize>()
    where
        FP: FieldParameters + BinomialExtensionData<D>,
    {
        let edges = edge_values::<FP>();

        // Test every pair of constant edge vectors (including all-max `[P - 1; D]`).
        for &x in &edges {
            let a = [x; D];
            let mut got_sq = [MontyField31::ZERO; D];
            let mut ref_sq = [MontyField31::ZERO; D];
            <MontyField31<FP> as ExtensionAlgebra<_, D, Binomial<_>>>::ext_square(&a, &mut got_sq);
            binomial_square(&a, &mut ref_sq, FP::W);
            assert_canonical(&got_sq);
            assert_eq!(got_sq, ref_sq);

            for &y in &edges {
                let b = [y; D];
                let mut got_mul = [MontyField31::ZERO; D];
                let mut ref_mul = [MontyField31::ZERO; D];
                <MontyField31<FP> as ExtensionAlgebra<_, D, Binomial<_>>>::ext_mul(
                    &a,
                    &b,
                    &mut got_mul,
                );
                match D {
                    4 => quartic_mul(&a, &b, &mut ref_mul, FP::W),
                    5 => quintic_mul(&a, &b, &mut ref_mul, FP::W),
                    8 => octic_mul(&a, &b, &mut ref_mul, FP::W),
                    _ => unreachable!(),
                }
                assert_canonical(&got_mul);
                assert_eq!(got_mul, ref_mul);
            }
        }

        // Test all basis products `e_i * e_j` and squares `e_i^2`.
        for i in 0..D {
            let mut ei = [MontyField31::<FP>::ZERO; D];
            ei[i] = MontyField31::ONE;
            let mut got_sq = [MontyField31::ZERO; D];
            let mut ref_sq = [MontyField31::ZERO; D];
            <MontyField31<FP> as ExtensionAlgebra<_, D, Binomial<_>>>::ext_square(&ei, &mut got_sq);
            binomial_square(&ei, &mut ref_sq, FP::W);
            assert_canonical(&got_sq);
            assert_eq!(got_sq, ref_sq);

            for j in 0..D {
                let mut ej = [MontyField31::<FP>::ZERO; D];
                ej[j] = MontyField31::ONE;
                let mut got_mul = [MontyField31::ZERO; D];
                let mut ref_mul = [MontyField31::ZERO; D];
                <MontyField31<FP> as ExtensionAlgebra<_, D, Binomial<_>>>::ext_mul(
                    &ei,
                    &ej,
                    &mut got_mul,
                );
                match D {
                    4 => quartic_mul(&ei, &ej, &mut ref_mul, FP::W),
                    5 => quintic_mul(&ei, &ej, &mut ref_mul, FP::W),
                    8 => octic_mul(&ei, &ej, &mut ref_mul, FP::W),
                    _ => unreachable!(),
                }
                assert_canonical(&got_mul);
                assert_eq!(got_mul, ref_mul);
            }
        }
    }

    #[test]
    fn ext_mul_and_square_edges_and_bases() {
        check_binomial_edges::<TestBB, 4>();
        check_binomial_edges::<TestBB, 5>();
        check_binomial_edges::<TestBB, 8>();
        check_binomial_edges::<TestKB, 4>();
        check_binomial_edges::<TestKB, 8>();

        // Quintic trinomial (`X^5 + X^2 - 1`) edge values and basis products.
        let edges = edge_values::<TestKB>();
        for &x in &edges {
            let a = [x; 5];
            let mut got_sq = [MontyField31::ZERO; 5];
            let mut ref_sq = [MontyField31::ZERO; 5];
            <MontyField31<TestKB> as ExtensionAlgebra<_, 5, QuinticTrinomial>>::ext_square(
                &a,
                &mut got_sq,
            );
            quintic_square(&a, &mut ref_sq);
            assert_canonical(&got_sq);
            assert_eq!(got_sq, ref_sq);

            for &y in &edges {
                let b = [y; 5];
                let mut got_mul = [MontyField31::ZERO; 5];
                let mut ref_mul = [MontyField31::ZERO; 5];
                <MontyField31<TestKB> as ExtensionAlgebra<_, 5, QuinticTrinomial>>::ext_mul(
                    &a,
                    &b,
                    &mut got_mul,
                );
                trinomial_quintic_mul(&a, &b, &mut ref_mul);
                assert_canonical(&got_mul);
                assert_eq!(got_mul, ref_mul);
            }
        }

        for i in 0..5 {
            let mut ei = [MontyField31::<TestKB>::ZERO; 5];
            ei[i] = MontyField31::ONE;
            let mut got_sq = [MontyField31::ZERO; 5];
            let mut ref_sq = [MontyField31::ZERO; 5];
            <MontyField31<TestKB> as ExtensionAlgebra<_, 5, QuinticTrinomial>>::ext_square(
                &ei,
                &mut got_sq,
            );
            quintic_square(&ei, &mut ref_sq);
            assert_canonical(&got_sq);
            assert_eq!(got_sq, ref_sq);

            for j in 0..5 {
                let mut ej = [MontyField31::<TestKB>::ZERO; 5];
                ej[j] = MontyField31::ONE;
                let mut got_mul = [MontyField31::ZERO; 5];
                let mut ref_mul = [MontyField31::ZERO; 5];
                <MontyField31<TestKB> as ExtensionAlgebra<_, 5, QuinticTrinomial>>::ext_mul(
                    &ei,
                    &ej,
                    &mut got_mul,
                );
                trinomial_quintic_mul(&ei, &ej, &mut ref_mul);
                assert_canonical(&got_mul);
                assert_eq!(got_mul, ref_mul);
            }
        }
    }

    proptest! {
        #[test]
        fn prop_bb_quartic_square_matches_ref(a in prop::array::uniform4(0..TestBB::PRIME)) {
            let a = a.map(MontyField31::<TestBB>::new_monty);
            let mut got = [MontyField31::ZERO; 4];
            let mut expected = [MontyField31::ZERO; 4];
            <MontyField31<TestBB> as ExtensionAlgebra<_, 4, Binomial<_>>>::ext_square(&a, &mut got);
            binomial_square(&a, &mut expected, <TestBB as BinomialExtensionData<4>>::W);
            assert_canonical(&got);
            prop_assert_eq!(got, expected);
        }

        #[test]
        fn prop_bb_quintic_mul_and_square_match_ref(
            a in prop::array::uniform5(0..TestBB::PRIME),
            b in prop::array::uniform5(0..TestBB::PRIME),
        ) {
            let a = a.map(MontyField31::<TestBB>::new_monty);
            let b = b.map(MontyField31::<TestBB>::new_monty);
            let mut got_mul = [MontyField31::ZERO; 5];
            let mut ref_mul = [MontyField31::ZERO; 5];
            <MontyField31<TestBB> as ExtensionAlgebra<_, 5, Binomial<_>>>::ext_mul(&a, &b, &mut got_mul);
            quintic_mul(&a, &b, &mut ref_mul, <TestBB as BinomialExtensionData<5>>::W);
            assert_canonical(&got_mul);
            prop_assert_eq!(got_mul, ref_mul);

            let mut got_sq = [MontyField31::ZERO; 5];
            let mut ref_sq = [MontyField31::ZERO; 5];
            <MontyField31<TestBB> as ExtensionAlgebra<_, 5, Binomial<_>>>::ext_square(&a, &mut got_sq);
            binomial_square(&a, &mut ref_sq, <TestBB as BinomialExtensionData<5>>::W);
            assert_canonical(&got_sq);
            prop_assert_eq!(got_sq, ref_sq);
        }

        #[test]
        fn prop_kb_trinomial_mul_and_square_match_ref(
            a in prop::array::uniform5(0..TestKB::PRIME),
            b in prop::array::uniform5(0..TestKB::PRIME),
        ) {
            let a = a.map(MontyField31::<TestKB>::new_monty);
            let b = b.map(MontyField31::<TestKB>::new_monty);
            let mut got_mul = [MontyField31::ZERO; 5];
            let mut ref_mul = [MontyField31::ZERO; 5];
            <MontyField31<TestKB> as ExtensionAlgebra<_, 5, QuinticTrinomial>>::ext_mul(&a, &b, &mut got_mul);
            trinomial_quintic_mul(&a, &b, &mut ref_mul);
            assert_canonical(&got_mul);
            prop_assert_eq!(got_mul, ref_mul);

            let mut got_sq = [MontyField31::ZERO; 5];
            let mut ref_sq = [MontyField31::ZERO; 5];
            <MontyField31<TestKB> as ExtensionAlgebra<_, 5, QuinticTrinomial>>::ext_square(&a, &mut got_sq);
            quintic_square(&a, &mut ref_sq);
            assert_canonical(&got_sq);
            prop_assert_eq!(got_sq, ref_sq);
        }

        #[test]
        fn prop_octic_mul_and_square_match_ref(
            a in prop::array::uniform8(0..TestBB::PRIME),
            b in prop::array::uniform8(0..TestBB::PRIME),
            c in prop::array::uniform8(0..TestKB::PRIME),
            d in prop::array::uniform8(0..TestKB::PRIME),
        ) {
            let a = a.map(MontyField31::<TestBB>::new_monty);
            let b = b.map(MontyField31::<TestBB>::new_monty);
            let mut got_mul = [MontyField31::ZERO; 8];
            let mut ref_mul = [MontyField31::ZERO; 8];
            <MontyField31<TestBB> as ExtensionAlgebra<_, 8, Binomial<_>>>::ext_mul(&a, &b, &mut got_mul);
            octic_mul(&a, &b, &mut ref_mul, <TestBB as BinomialExtensionData<8>>::W);
            assert_canonical(&got_mul);
            prop_assert_eq!(got_mul, ref_mul);

            let mut got_sq = [MontyField31::ZERO; 8];
            let mut ref_sq = [MontyField31::ZERO; 8];
            <MontyField31<TestBB> as ExtensionAlgebra<_, 8, Binomial<_>>>::ext_square(&a, &mut got_sq);
            binomial_square(&a, &mut ref_sq, <TestBB as BinomialExtensionData<8>>::W);
            assert_canonical(&got_sq);
            prop_assert_eq!(got_sq, ref_sq);

            let c = c.map(MontyField31::<TestKB>::new_monty);
            let d = d.map(MontyField31::<TestKB>::new_monty);
            let mut got_kb_mul = [MontyField31::ZERO; 8];
            let mut ref_kb_mul = [MontyField31::ZERO; 8];
            <MontyField31<TestKB> as ExtensionAlgebra<_, 8, Binomial<_>>>::ext_mul(&c, &d, &mut got_kb_mul);
            octic_mul(&c, &d, &mut ref_kb_mul, <TestKB as BinomialExtensionData<8>>::W);
            assert_canonical(&got_kb_mul);
            prop_assert_eq!(got_kb_mul, ref_kb_mul);

            let mut got_kb_sq = [MontyField31::ZERO; 8];
            let mut ref_kb_sq = [MontyField31::ZERO; 8];
            <MontyField31<TestKB> as ExtensionAlgebra<_, 8, Binomial<_>>>::ext_square(&c, &mut got_kb_sq);
            binomial_square(&c, &mut ref_kb_sq, <TestKB as BinomialExtensionData<8>>::W);
            assert_canonical(&got_kb_sq);
            prop_assert_eq!(got_kb_sq, ref_kb_sq);
        }
    }
}
