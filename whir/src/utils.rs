//! Shared helpers for HVZK-WHIR (eprint 2026/391).
//!
//! References:
//! - <https://eprint.iacr.org/2026/391> (HVZK-WHIR),
//! - <https://eprint.iacr.org/2024/1586> (base WHIR).

use p3_field::{
    ExtensionField, Field, HornerIter, PackedFieldExtension, PackedValue, PrimeCharacteristicRing,
};
use p3_maybe_rayon::prelude::*;
use p3_multilinear_util::poly::{PolyMaybePacked, PolyMaybePackedView};

/// Action of `ze*_n(ρ) := (1, ρ, …, ρ^{n-1})` on a coefficient vector,
/// computed by Horner's method (Definition 6.1 of eprint 2026/391).
///
/// # Math
///
/// ```text
///     ze*_n(ρ) · coeffs = Σ_i c_i · ρ^i
///                       = c_0 + ρ · (c_1 + ρ · (… + ρ · c_{n-1}))
/// ```
///
/// # Zero-evader bound
///
/// For any non-zero `v ∈ F^n`, the polynomial `Σ_i v_i · X^i` has degree
/// `< n`, so at most `n - 1` roots in `F`.
///
/// ```text
///     Pr_ρ[ze*_n(ρ) · v = 0] ≤ (n - 1) / |F|.
/// ```
///
/// # Cost
///
/// `n - 1` multiplications, `n - 1` additions, no allocation.
///
/// # Edge case
///
/// `coeffs.len() == 0` returns `F::ZERO` (empty sum).
/// Evaluates `Σ_i coeffs[i] · point^i` using 4-way Estrin-Horner.
///
/// Four independent Horner chains step by `point^4` and combine with
/// `(a0 + a1 · point) + (a2 + a3 · point) · point^2`, breaking the serial
/// multiplication latency chain while remaining algebraically identical over
/// any commutative ring.
#[inline]
fn eval_horner_estrin4<A, X>(point: X, coeffs: &[A]) -> A
where
    A: PrimeCharacteristicRing + Copy + core::ops::Mul<X, Output = A>,
    X: Field,
{
    if coeffs.len() < 8 {
        return coeffs.iter().copied().horner_acc(A::ZERO, point);
    }

    let x2 = point.square();
    let x4 = x2.square();

    let chunks = coeffs.chunks_exact(4);
    let rem = chunks.remainder();
    let mut a0 = rem.first().copied().unwrap_or(A::ZERO);
    let mut a1 = rem.get(1).copied().unwrap_or(A::ZERO);
    let mut a2 = rem.get(2).copied().unwrap_or(A::ZERO);
    let mut a3 = A::ZERO;

    let mut iter = chunks.rev();
    if rem.is_empty() {
        if let Some(last) = iter.next() {
            a0 = last[0];
            a1 = last[1];
            a2 = last[2];
            a3 = last[3];
        }
    }

    for chunk in iter {
        a0 = a0 * x4 + chunk[0];
        a1 = a1 * x4 + chunk[1];
        a2 = a2 * x4 + chunk[2];
        a3 = a3 * x4 + chunk[3];
    }

    (a0 + a1 * point) + (a2 + a3 * point) * x2
}

#[inline]
pub(crate) fn eval_ze_star_n<F, EF>(point: F, coeffs: &[EF]) -> EF
where
    F: Field,
    EF: ExtensionField<F>,
{
    // c_0 + ρ·(c_1 + ρ·(... + ρ·c_{n-1})) via 4-way Estrin-Horner.
    //
    // Mixed accumulator: extension coefficients fold against a base point,
    // so each step costs one cheap EF x F multiplication across four independent chains.
    eval_horner_estrin4(point, coeffs)
}

/// Chunk-parallel form of [`eval_ze_star_n`].
///
/// # Math
///
/// The coefficients are cut into runs of `chunk_len`. Run `c` is folded by its
/// own Horner pass and re-based by one `ρ^{c · chunk_len}` shift:
///
/// ```text
///     Σ_i c_i · ρ^i = Σ_c ρ^{c · chunk_len} · Σ_j c_{c · chunk_len + j} · ρ^j
/// ```
///
/// This is an exact-field reassociation, so the result equals
/// [`eval_ze_star_n`] on the same inputs for every `chunk_len`.
///
/// # Cost
///
/// One serial dependency chain of length `chunk_len` per run instead of a
/// single chain of length `coeffs.len()`, plus one `ρ^{c · chunk_len}` per run.
///
/// # Panics
///
/// Panics if `chunk_len` is zero.
pub(crate) fn par_eval_ze_star_n<F, EF>(point: F, coeffs: &[EF], chunk_len: usize) -> EF
where
    F: Field,
    EF: ExtensionField<F>,
{
    assert_ne!(chunk_len, 0, "chunk length must be positive");
    coeffs
        .par_chunks(chunk_len)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            eval_ze_star_n(point, chunk) * point.exp_u64((chunk_idx * chunk_len) as u64)
        })
        .sum()
}

/// Evaluates coefficient storage directly, without unpacking a packed message.
///
/// Lane `j` holds coefficients `c_{iW+j}`. Horner at `ρ^W` evaluates each
/// residue class, and the final `Σ_j ρ^j lane_j` restores the scalar ordering.
pub(crate) fn par_eval_ze_star_n_view<F, EF>(
    point: EF,
    coeffs: PolyMaybePackedView<'_, F, EF>,
    chunk_len: usize,
) -> EF
where
    F: Field,
    EF: ExtensionField<F>,
{
    assert_ne!(chunk_len, 0, "chunk length must be positive");
    match coeffs {
        PolyMaybePacked::Scalar(poly) => par_eval_ze_star_n(point, poly.as_slice(), chunk_len),
        PolyMaybePacked::Packed(poly) => {
            let packed_chunk_len = chunk_len.div_ceil(F::Packing::WIDTH);
            let stride = point.exp_u64(F::Packing::WIDTH as u64);
            let lanes: EF::ExtensionPacking = poly
                .as_slice()
                .par_chunks(packed_chunk_len)
                .enumerate()
                .map(|(chunk_idx, chunk)| {
                    eval_horner_estrin4(stride, chunk)
                        * stride.exp_u64((chunk_idx * packed_chunk_len) as u64)
                })
                .sum();
            (0..F::Packing::WIDTH)
                .map(|lane| lanes.extract(lane))
                .horner_acc(EF::ZERO, point)
        }
    }
}

/// Adds the scaled power run `coeff · ρ^b` into slot `b` of `out`.
///
/// # Math
///
/// ```text
///     out[b] += coeff · ρ^b        for b ∈ [0, out.len())
/// ```
///
/// Each run of `chunk_len` slots restarts the running power from
/// `coeff · ρ^{c · chunk_len}`, so the runs carry independent chains.
///
/// # Panics
///
/// Panics if `chunk_len` is zero.
pub(crate) fn par_add_scaled_powers<EF: Field>(
    out: &mut [EF],
    point: EF,
    coeff: EF,
    chunk_len: usize,
) {
    assert_ne!(chunk_len, 0, "chunk length must be positive");
    out.par_chunks_mut(chunk_len)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let mut term = coeff * point.exp_u64((chunk_idx * chunk_len) as u64);
            for dst in chunk {
                *dst += term;
                term *= point;
            }
        });
}

/// Adds `coeff * point^b` directly into consecutive packed coefficient lanes.
pub(crate) fn par_add_scaled_powers_packed<F, EF>(
    out: &mut [EF::ExtensionPacking],
    point: EF,
    coeff: EF,
    chunk_len: usize,
) where
    F: Field,
    EF: ExtensionField<F>,
{
    assert_ne!(chunk_len, 0, "chunk length must be positive");
    let packed_chunk_len = chunk_len.div_ceil(F::Packing::WIDTH);
    let stride = point.exp_u64(F::Packing::WIDTH as u64);
    let first = EF::ExtensionPacking::packed_ext_powers(point)
        .next()
        .expect("power iterator is infinite")
        * coeff;
    out.par_chunks_mut(packed_chunk_len)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let mut term = first * stride.exp_u64((chunk_idx * packed_chunk_len) as u64);
            for dst in chunk {
                *dst += term;
                term *= stride;
            }
        });
}

/// Evaluate the polynomial `(msg ‖ rand)` (coefficients) at point `ρ`:
///
/// ```text
///     y = eval_ze_star_n(ρ, msg) + ρ^l · eval_ze_star_n(ρ, rand)
/// ```
///
/// Used as the prover's private out-of-domain (OOD) answer in HVZK
/// code-switching at `t = 1` (Construction 9.7 of eprint 2026/391).
///
/// - `rand` is fresh prover randomness;
/// - `ρ` is the verifier challenge.
///
/// # Why `y` hides `msg`
///
/// The `rand` contribution is `ρ^l · ze*_r(ρ) · rand`.
///
/// For `ρ ≠ 0` this is a non-zero `F`-linear functional in `rand`.
///
/// So uniform `rand` makes `y` uniform in `F`, independent of `msg`.
///
/// Privacy error `ζ_ze = 0`. (`ρ = 0` has measure `1/|F|`, soundness budget.)
///
/// # Relation to Lemma 9.3
///
/// Lemma 9.3 proves abstractly that `(r, 0)`-private zero-evaders
/// (Definition 9.2) exist by padding with a uniform random mask matrix.
///
/// We instead pick the deterministic `M = ρ^l · ze*_r(ρ)`: same property, no extra sampling.
///
/// # Cost
///
/// Two Horner passes plus one `ρ^l` (`log_2 l` field multiplications).
#[inline]
pub(crate) fn padded_ood_t1<F, EF>(point: F, msg: &[EF], rand: &[EF]) -> EF
where
    F: Field,
    EF: ExtensionField<F>,
{
    // ze*_l(ρ) · msg.
    let msg_eval = eval_ze_star_n(point, msg);

    // ze*_r(ρ) · rand: local index `j ∈ [0, r)`.
    //
    // The ρ^l shift to global index `l + j` is one scalar multiplication below.
    let rand_eval = eval_ze_star_n(point, rand);

    // ρ^l
    //
    // With msg.len() == 0 this is ρ^0 = 1, recovering the unpadded form.
    let shift = point.exp_u64(msg.len() as u64);

    // The shift stays in the base field: one cheap EF x F multiplication.
    msg_eval + rand_eval * shift
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use p3_baby_bear::BabyBear;
    use p3_field::extension::BinomialExtensionField;
    use p3_field::{PrimeCharacteristicRing, TwoAdicField};
    use p3_koala_bear::KoalaBear;
    use proptest::prelude::*;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    type F = BabyBear;
    type EF = BinomialExtensionField<KoalaBear, 4>;

    #[test]
    fn mask_domain_base_points_match_extension_horner() {
        let mut rng = SmallRng::seed_from_u64(0xdecaf);
        let msg: Vec<EF> = (0..3).map(|_| rng.random()).collect();
        let randomness: Vec<EF> = (0..92).map(|_| rng.random()).collect();
        let base_gen = KoalaBear::two_adic_generator(10);
        let extension_only = EF::two_adic_generator(KoalaBear::TWO_ADICITY + 1);
        // Include a different base-field primitive root.
        //
        // Extraction must use the actual extension generator, not substitute F's canonical root.
        for generator in [
            EF::from(base_gen),
            EF::from(base_gen.inverse()),
            extension_only,
        ] {
            let extracted = <EF as ExtensionField<KoalaBear>>::as_base(&generator);
            for position in [0, 1, 17, 1023] {
                let point = generator.exp_u64(position);
                let expected = padded_ood_t1(point, &msg, &randomness);
                let actual = extracted.map_or_else(
                    || padded_ood_t1(point, &msg, &randomness),
                    |base| padded_ood_t1(base.exp_u64(position), &msg, &randomness),
                );
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn packed_power_runs_and_ood_match_scalar_reference() {
        use p3_field::{Field, PackedValue};
        use p3_multilinear_util::poly::{Poly, PolyMaybePacked};
        use p3_util::log2_strict_usize;

        type Base = KoalaBear;
        let mut rng = SmallRng::seed_from_u64(912);
        let k_pack = log2_strict_usize(<Base as Field>::Packing::WIDTH);
        for extra in 0..=6 {
            let scalar = Poly::<EF>::rand(&mut rng, k_pack + extra);
            let packed = scalar.pack::<Base, EF>();
            for point in [EF::ZERO, EF::ONE, rng.random()] {
                let coeff: EF = rng.random();
                for chunk_len in [1, 3, 16, 31, 4096] {
                    let expected = eval_ze_star_n(point, scalar.as_slice());
                    assert_eq!(
                        par_eval_ze_star_n_view::<Base, EF>(
                            point,
                            PolyMaybePacked::Packed(packed.as_view()),
                            chunk_len
                        ),
                        expected,
                    );
                    assert_eq!(
                        par_eval_ze_star_n_view::<Base, EF>(
                            point,
                            PolyMaybePacked::Scalar(scalar.as_view()),
                            chunk_len
                        ),
                        expected,
                    );
                    let mut updated = packed.clone();
                    par_add_scaled_powers_packed::<Base, EF>(
                        updated.as_mut_slice(),
                        point,
                        coeff,
                        chunk_len,
                    );
                    let mut expected = scalar.as_slice().to_vec();
                    let mut term = coeff;
                    for dst in &mut expected {
                        *dst += term;
                        term *= point;
                    }
                    assert_eq!(updated.unpack::<Base, EF>().as_slice(), expected);
                }
            }
        }
    }

    #[test]
    fn ze_star_n_empty_message_is_zero() {
        // Empty sum convention; non-trivial ρ surfaces any spurious ρ factor.
        assert_eq!(eval_ze_star_n::<F, F>(F::from_u64(7), &[]), F::ZERO);
    }

    #[test]
    fn ze_star_n_constant_is_independent_of_point() {
        // ze*_1(ρ) · (c) = c since the only term is c · ρ^0.
        let c = F::from_u64(42);
        // Two well-separated points; same answer either way.
        assert_eq!(eval_ze_star_n(F::from_u64(7), &[c]), c);
        assert_eq!(eval_ze_star_n(F::ZERO, &[c]), c);
    }

    #[test]
    fn ze_star_n_at_zero_returns_constant_coefficient() {
        // At ρ = 0 every ρ^i with i ≥ 1 vanishes; only c_0 survives.
        let msg = [F::from_u64(7), F::from_u64(11), F::from_u64(13)];
        assert_eq!(eval_ze_star_n(F::ZERO, &msg), F::from_u64(7));
    }

    #[test]
    fn ze_star_n_at_one_returns_sum_of_coefficients() {
        // At ρ = 1 every ρ^i = 1, so the result is Σ_i coeffs[i].
        let msg = [F::from_u64(3), F::from_u64(5), F::from_u64(7)];
        // 3 + 5 + 7 = 15.
        assert_eq!(eval_ze_star_n(F::ONE, &msg), F::from_u64(15));
    }

    #[test]
    fn ze_star_n_estrin4_matches_horner_across_lengths() {
        let mut rng = SmallRng::seed_from_u64(0x1234_5678);
        for len in (0..=32).chain([63, 64, 65, 255, 256, 257, 1025]) {
            let coeffs: Vec<EF> = (0..len).map(|_| rng.random()).collect();
            for point in [KoalaBear::ZERO, KoalaBear::ONE, rng.random()] {
                let expected = coeffs.iter().copied().horner_acc(EF::ZERO, point);
                assert_eq!(eval_ze_star_n(point, &coeffs), expected, "base len={len}");
            }
            for point in [EF::ZERO, EF::ONE, rng.random()] {
                let expected = coeffs.iter().copied().horner_acc(EF::ZERO, point);
                assert_eq!(eval_ze_star_n(point, &coeffs), expected, "ext len={len}");
            }
        }
    }

    #[test]
    fn padded_ood_t1_empty_randomness_equals_unpadded_eval() {
        // No randomness => second Horner pass is 0; reduces to msg eval.
        let msg = [F::from_u64(3), F::from_u64(5), F::from_u64(2)];
        let sigma = F::from_u64(7);
        assert_eq!(padded_ood_t1(sigma, &msg, &[]), eval_ze_star_n(sigma, &msg));
    }

    #[test]
    fn padded_ood_t1_empty_message_equals_unpadded_eval_on_rand() {
        // No message => first pass is 0, shift ρ^0 = 1; reduces to rand eval.
        let rand = [F::from_u64(2), F::from_u64(3), F::from_u64(5)];
        let sigma = F::from_u64(11);
        assert_eq!(
            padded_ood_t1(sigma, &[], &rand),
            eval_ze_star_n(sigma, &rand)
        );
    }

    #[test]
    fn padded_ood_t1_matches_concatenated_polynomial_eval() {
        // Catches errors in the ρ^l shift exponent or the msg/rand split.
        let msg = [F::from_u64(3), F::from_u64(5), F::from_u64(2)];
        let rand = [F::from_u64(7), F::from_u64(11)];
        let sigma = F::from_u64(13);

        // msg ‖ rand as one coefficient vector.
        let concatenated: Vec<F> = msg.iter().chain(rand.iter()).copied().collect();

        // Fused form must equal the polynomial-on-concatenation form.
        assert_eq!(
            padded_ood_t1(sigma, &msg, &rand),
            eval_ze_star_n(sigma, &concatenated)
        );
    }

    proptest! {
        #[test]
        fn prop_ze_star_n_matches_power_loop_basefield(
            coeffs in prop::collection::vec(any::<u32>(), 0..32),
            sigma_raw in any::<u32>(),
        ) {
            // Sizes 0..32: cover n ≤ 1 boundary up to typical mask sizes.
            let coeffs: Vec<F> = coeffs.into_iter().map(F::from_u32).collect();
            let sigma = F::from_u32(sigma_raw);

            // Horner under test.
            let horner = eval_ze_star_n(sigma, &coeffs);

            // Reference: explicit Σ_i c_i · ρ^i with a running power.
            let mut expected = F::ZERO;
            let mut power = F::ONE;
            for &c in coeffs.iter() {
                expected += c * power;
                power *= sigma;
            }

            prop_assert_eq!(horner, expected);
        }

        #[test]
        fn prop_ze_star_n_matches_power_loop_extension(
            seed in any::<u64>(),
            n in 0usize..32,
        ) {
            // Same identity over an extension; catches bugs base-field misses.
            let mut rng = SmallRng::seed_from_u64(seed);
            let coeffs: Vec<EF> = (0..n).map(|_| rng.random()).collect();
            let sigma: EF = rng.random();

            // Horner under test.
            let horner = eval_ze_star_n(sigma, &coeffs);

            // Reference: explicit running-power loop.
            let mut expected = EF::ZERO;
            let mut power = EF::ONE;
            for &c in coeffs.iter() {
                expected += c * power;
                power *= sigma;
            }

            prop_assert_eq!(horner, expected);
        }

        #[test]
        fn prop_par_eval_ze_star_n_matches_serial_basefield(
            coeffs in prop::collection::vec(any::<u32>(), 0..40),
            sigma_raw in any::<u32>(),
            chunk_len in 1usize..5,
        ) {
            // Lengths reach ~10x the chunk length, so the chunk index runs well
            // past 1 and the per-chunk rho^{c · chunk_len} rebase is exercised.
            let coeffs: Vec<F> = coeffs.into_iter().map(F::from_u32).collect();
            let sigma = F::from_u32(sigma_raw);

            prop_assert_eq!(
                par_eval_ze_star_n(sigma, &coeffs, chunk_len),
                eval_ze_star_n(sigma, &coeffs),
            );
        }

        #[test]
        fn prop_par_eval_ze_star_n_matches_serial_extension(
            seed in any::<u64>(),
            n in 0usize..40,
            chunk_len in 1usize..5,
        ) {
            // Same identity over an extension, where the Horner accumulator is
            // a full EF x EF chain rather than the mixed EF x F one.
            let mut rng = SmallRng::seed_from_u64(seed);
            let coeffs: Vec<EF> = (0..n).map(|_| rng.random()).collect();
            let sigma: EF = rng.random();

            prop_assert_eq!(
                par_eval_ze_star_n(sigma, &coeffs, chunk_len),
                eval_ze_star_n(sigma, &coeffs),
            );
        }

        #[test]
        fn prop_par_add_scaled_powers_matches_serial_run(
            seed in any::<u64>(),
            n in 0usize..40,
            chunk_len in 1usize..5,
        ) {
            // Accumulates onto pre-existing content, so a chunk that overwrote
            // instead of adding would be caught alongside a bad rebase exponent.
            let mut rng = SmallRng::seed_from_u64(seed);
            let initial: Vec<EF> = (0..n).map(|_| rng.random()).collect();
            let sigma: EF = rng.random();
            let coeff: EF = rng.random();

            let mut actual = initial.clone();
            par_add_scaled_powers(&mut actual, sigma, coeff, chunk_len);

            // Reference: one serial running-power chain across the whole slice.
            let mut expected = initial;
            let mut term = coeff;
            for dst in &mut expected {
                *dst += term;
                term *= sigma;
            }

            prop_assert_eq!(actual, expected);
        }

        #[test]
        fn prop_padded_ood_t1_matches_concatenation_basefield(
            msg in prop::collection::vec(any::<u32>(), 0..16),
            rand in prop::collection::vec(any::<u32>(), 0..16),
            sigma_raw in any::<u32>(),
        ) {
            let msg: Vec<F> = msg.into_iter().map(F::from_u32).collect();
            let rand: Vec<F> = rand.into_iter().map(F::from_u32).collect();
            let sigma = F::from_u32(sigma_raw);

            // Fused form under test.
            let fused = padded_ood_t1(sigma, &msg, &rand);

            // Reference: build msg ‖ rand, evaluate as one polynomial.
            let concatenated: Vec<F> = msg.iter().chain(rand.iter()).copied().collect();
            let unfused = eval_ze_star_n(sigma, &concatenated);

            prop_assert_eq!(fused, unfused);
        }

        #[test]
        fn prop_padded_ood_t1_lemma_9_3_programmability(
            seed in any::<u64>(),
            msg_len in 1usize..16,
        ) {
            // (r, 0)-privacy at r = 1: any y_sim is reachable from some rand[0].
            let mut rng = SmallRng::seed_from_u64(seed);

            // Random message and target output to "explain".
            let msg: Vec<EF> = (0..msg_len).map(|_| rng.random()).collect();
            let y_sim: EF = rng.random();

            // Protocol rejects ρ = 0; loop for shrinking determinism.
            let mut sigma: EF = rng.random();
            while sigma == EF::ZERO {
                sigma = rng.random();
            }

            // Closed-form solve: rand[0] = (y_sim - msg_eval) / ρ^l.
            let msg_eval = eval_ze_star_n(sigma, &msg);
            let shift = sigma.exp_u64(msg_len as u64);
            let rand_0 = (y_sim - msg_eval) / shift;

            // Honest prover with this rand[0] must hit y_sim — Lemma 9.3 bijection.
            let real = padded_ood_t1(sigma, &msg, &[rand_0]);
            prop_assert_eq!(real, y_sim);
        }
    }
}
