//! The FRI PCS protocol over two-adic fields.
//!
//! The following implements a slight variant of the usual FRI protocol. As usual we start
//! with a polynomial `F(x)` of degree `n` given as evaluations over the coset `gH` with `|H| = 2^n`.
//!
//! Now consider the polynomial `G(x) = F(gx)`. Note that `G(x)` has the same degree as `F(x)` and
//! the evaluations of `F(x)` over `gH` are identical to the evaluations of `G(x)` over `H`.
//!
//! Hence we can reinterpret our vector of evaluations as evaluations of `G(x)` over `H` and apply
//! the standard FRI protocol to this evaluation vector. This makes it easier to apply FRI to a collection
//! of polynomials defined over different cosets as we don't need to keep track of the coset shifts. We
//! can just assume that every polynomial is defined over the subgroup of the relevant size.
//!
//! If we changed our domain construction (e.g., using multiple cosets), we would need to carefully reconsider these assumptions.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt::Debug;
use core::marker::PhantomData;

use itertools::{Itertools, izip};
use p3_challenger::{CanObserve, FieldChallenger, GrindingChallenger};
use p3_commit::{
    CommitmentOpening, Mmcs, OpenedValues, OpeningRequest, Pcs, PeriodicLdeTable,
    UnivariateStarkPcs,
};
use p3_dft::TwoAdicSubgroupDft;
use p3_field::coset::TwoAdicMultiplicativeCoset;
use p3_field::{
    ExtensionField, HornerIter, PackedFieldExtension, PackedValue, PrimeCharacteristicRing,
    PrimeField64, TwoAdicField, batch_multiplicative_inverse, batch_multiplicative_inverse_map,
    dot_product,
};
use p3_matrix::Matrix;
use p3_matrix::bitrev::{BitReversedMatrixView, BitReversibleMatrix};
use p3_matrix::dense::{RowMajorMatrix, RowMajorMatrixCow};
use p3_matrix::interpolation::{Interpolate, compute_adjusted_weights};
use p3_maybe_rayon::prelude::*;
use p3_util::linear_map::LinearMap;
use p3_util::{log2_strict_usize, reverse_bits_len, reverse_slice_index_bits};
use tracing::{debug_span, instrument};

use crate::periodic::build_periodic_lde_table_two_adic;
use crate::verifier::{self, FriError};
use crate::{
    BatchMultiOpening, FriFoldingStrategy, FriParameters, FriProof, FriProverError,
    PcsProverTranscript, PcsShape, PcsVerifierTranscript, prover,
};

/// A polynomial commitment scheme using FRI to generate opening proofs.
///
/// We commit to a polynomial `f` via its evaluation vectors over a coset
/// `gH` where `|H| >= 2 * deg(f)`. A value `f(z)` is opened by using a FRI
/// proof to show that the evaluations of `(f(x) - f(z))/(x - z)` over
/// `gH` are low degree.
#[derive(Clone, Debug)]
pub struct TwoAdicFriPcs<Val, Dft, InputMmcs, FriMmcs> {
    pub(crate) dft: Dft,
    pub(crate) mmcs: InputMmcs,
    pub(crate) fri: FriParameters<FriMmcs>,
    /// Folding schedule to use instead of the derived one.
    ///
    /// Only a test sets this.
    /// It lets a test forge a schedule the verifier will not derive.
    /// Every commitment and opening then agrees with the forgery.
    #[cfg(test)]
    pub(crate) forged_fold_schedule: Option<Vec<usize>>,
    _phantom: PhantomData<Val>,
}

impl<Val, Dft, InputMmcs, FriMmcs> TwoAdicFriPcs<Val, Dft, InputMmcs, FriMmcs> {
    pub const fn new(dft: Dft, mmcs: InputMmcs, fri: FriParameters<FriMmcs>) -> Self {
        Self {
            dft,
            mmcs,
            fri,
            #[cfg(test)]
            forged_fold_schedule: None,
            _phantom: PhantomData,
        }
    }
}

impl<Val, Dft, InputMmcs, FriMmcs> TwoAdicFriPcs<Val, Dft, InputMmcs, FriMmcs>
where
    Val: TwoAdicField + PrimeField64,
    Dft: TwoAdicSubgroupDft<Val> + Sync,
{
    /// Compute the bit-reversed LDE of every matrix, running the per-matrix LDEs concurrently.
    ///
    /// Matrices are scheduled largest first so the small ones fill idle cores, and the results
    /// are returned in the order of `evaluations`.
    ///
    /// The LDEs run as separate tasks when the cost model splits the loop, and in one task otherwise.
    fn coset_ldes(
        &self,
        evaluations: impl IntoIterator<Item = (TwoAdicMultiplicativeCoset<Val>, RowMajorMatrix<Val>)>,
    ) -> Vec<RowMajorMatrix<Val>> {
        let mut jobs: Vec<_> = evaluations
            .into_iter()
            .enumerate()
            .map(|(idx, (domain, evals))| (idx, domain, evals))
            .collect();
        jobs.sort_by_key(|(_, _, evals)| Reverse(evals.values.len()));

        // An item reads its input and writes the blown-up output.
        let total_values: usize = jobs.iter().map(|(_, _, evals)| evals.values.len()).sum();
        let item_bytes = (total_values + (total_values << self.fri.log_blowup))
            .div_ceil(jobs.len().max(1))
            * size_of::<Val>();

        let dft = &self.dft;
        let log_blowup = self.fri.log_blowup;
        let mut ldes: Vec<_> = jobs
            .into_par_iter()
            .with_min_task_bytes(item_bytes)
            .map(|(idx, domain, evals)| {
                assert_eq!(domain.size(), evals.height());
                // coset_lde_batch converts from evaluations over `xH` to evaluations over `shift * x * K`.
                // Hence, letting `shift = g/x` the output will be evaluations over `gK` as desired.
                // When `x = g`, we could just use the standard LDE but currently this doesn't seem
                // to give a meaningful performance boost.
                let shift = Val::GENERATOR / domain.shift();
                // Compute the LDE with blowup factor fri.log_blowup.
                // We bit reverse as this is required by our implementation of the FRI protocol.
                let lde = dft
                    .coset_lde_batch(evals, log_blowup, shift)
                    .bit_reverse_rows()
                    .to_row_major_matrix();
                (idx, lde)
            })
            .collect();
        ldes.sort_unstable_by_key(|(idx, _)| *idx);
        ldes.into_iter().map(|(_, lde)| lde).collect()
    }
}

/// The Prover Data associated to a commitment to a collection of matrices
/// and a list of points to open each matrix at.
pub type ProverDataWithOpeningPoints<'a, EF, ProverData> = OpeningRequest<'a, ProverData, EF>;

// Re-exported so `p3_fri::CommitmentWithOpeningPoints` keeps naming the shape this PCS
// verifies against; it is defined in `p3-commit` alongside `Pcs` so crates that build an
// opening argument without depending on FRI can name it too.
pub use p3_commit::CommitmentWithOpeningPoints;

pub struct TwoAdicFriFolding<InputProof, InputError>(pub PhantomData<(InputProof, InputError)>);

pub type TwoAdicFriFoldingForMmcs<F, M> =
    TwoAdicFriFolding<Vec<BatchMultiOpening<F, M>>, <M as Mmcs<F>>::Error>;

impl<F: TwoAdicField, InputProof: Sync, InputError: Debug + Sync, EF: ExtensionField<F>>
    FriFoldingStrategy<F, EF> for TwoAdicFriFolding<InputProof, InputError>
{
    type InputProof = InputProof;
    type InputError = InputError;

    fn extra_query_index_bits(&self) -> usize {
        0
    }

    fn fold_row(
        &self,
        index: usize,
        log_height: usize,
        log_arity: usize,
        beta: EF,
        mut evals: impl Iterator<Item = EF>,
    ) -> EF {
        let arity = 1 << log_arity;

        // Compute this row's subgroup generator and bit-reversed exponent.
        let subgroup_generator = F::two_adic_generator(log_height + log_arity);
        let subgroup_power = reverse_bits_len(index, log_height) as u64;

        if log_arity == 1 {
            let subgroup_start = subgroup_generator.exp_u64(subgroup_power);
            // The two interpolation points are `{s, -s}` for `s = subgroup_start`, so
            //     f(beta) = (y_0 + y_1) / 2 + (y_0 - y_1) * beta / (2 s).
            // This is the closed form used by the arity-2 kernel of `fold_matrix`.
            let (lo, hi) = evals.next_tuple().expect("Expected 2 evaluations");
            assert!(evals.next().is_none(), "Expected 2 evaluations");

            let halve_inv_power = subgroup_start.double().inverse();
            return (lo + hi).halve() + (lo - hi) * beta * halve_inv_power;
        }

        if matches!(log_arity, 2 | 3) {
            // A subgroup order wider than u64 needs the original inversion path.
            let subgroup_start_inv = 1u64
                .checked_shl((log_height + log_arity) as u32)
                .map_or_else(
                    || subgroup_generator.exp_u64(subgroup_power).inverse(),
                    |order| subgroup_generator.exp_u64(order - subgroup_power),
                );

            // The inverse FFT returns the coefficients of arity * p(s X), where s is the subgroup start.
            // Horner evaluation at beta / s followed by division by arity therefore yields p(beta), with no allocation or extension-field inversion.
            if log_arity == 2 {
                let row = core::array::from_fn(|_| evals.next().expect("Expected 4 evaluations"));
                assert!(evals.next().is_none(), "Expected 4 evaluations");
                let [c0, c1, c2, c3] = ifft4(row, -F::two_adic_generator(2));
                let x = beta * subgroup_start_inv;
                return [c0, c1, c2].into_iter().horner_acc(c3, x) * F::ONE.halve().halve();
            }

            let row = core::array::from_fn(|_| evals.next().expect("Expected 8 evaluations"));
            assert!(evals.next().is_none(), "Expected 8 evaluations");
            let [c0, c1, c2, c3, c4, c5, c6, c7] = ifft8::<F, EF>(row);
            let x = beta * subgroup_start_inv;
            return [c0, c1, c2, c3, c4, c5, c6].into_iter().horner_acc(c7, x)
                * F::ONE.halve().halve().halve();
        }

        let evals: Vec<_> = evals.collect();
        assert_eq!(evals.len(), arity, "Expected {} evaluations", arity);

        let subgroup_start = subgroup_generator.exp_u64(subgroup_power);
        let mut xs: Vec<F> = F::two_adic_generator(log_arity)
            .shifted_powers(subgroup_start)
            .take(arity)
            .collect();
        reverse_slice_index_bits(&mut xs);

        // Lagrange interpolation at beta
        lagrange_interpolate_at(&xs, &evals, beta)
    }

    #[instrument(skip_all, level = "debug")]
    fn fold_matrix<M: Matrix<EF>>(&self, beta: EF, log_arity: usize, m: M) -> Vec<EF> {
        if use_packed_fold(F::Packing::WIDTH, m.height(), F::bits()) {
            return fold_matrix_packed(beta, log_arity, &m);
        }

        if log_arity == 1 {
            // Optimized path for arity 2
            // We use the fact that
            //     p_e(x^2) = (p(x) + p(-x)) / 2
            //     p_o(x^2) = (p(x) - p(-x)) / (2 x)
            // that is,
            //     p_e(g^(2i)) = (p(g^i) + p(g^(n/2 + i))) / 2
            //     p_o(g^(2i)) = (p(g^i) - p(g^(n/2 + i))) / (2 g^i)
            // so
            //     result(g^(2i)) = p_e(g^(2i)) + beta p_o(g^(2i))
            //
            // As p_e, p_o will be in the extension field we want to find ways to avoid extension multiplications.
            // We should only need a single one (namely multiplication by beta).
            let g_inv = F::two_adic_generator(log2_strict_usize(m.height()) + 1).inverse();

            // As beta is in the extension field, we want to avoid multiplying by it
            // for as long as possible. Here we precompute the powers  `g_inv^i / 2` in the base field.
            let mut halve_inv_powers = g_inv.shifted_powers(F::ONE.halve()).collect_n(m.height());
            reverse_slice_index_bits(&mut halve_inv_powers);

            m.par_rows()
                .zip(halve_inv_powers)
                .map(|(mut row, halve_inv_power)| {
                    let (lo, hi) = row.next_tuple().unwrap();
                    (lo + hi).halve() + (lo - hi) * beta * halve_inv_power
                })
                .collect()
        } else {
            // Decompose arity-2^k fold into k sequential arity-2 folds.
            // This way, an arity-2^k fold with a single challenge beta is equivalent to
            // k arity-2 folds with challenges beta, beta^2, beta^4, ..., beta^{2^{k-1}}.
            //
            // For arity 4 with evaluation points {s, -s, si, -si}:
            //   Step 1 (beta):   fold pairs → g(s^2), g(-s^2) where g = f_e + beta*f_o
            //   Step 2 (beta^2): fold pair  → g(beta^2) = f(beta)

            // Every row splits into whole `(lo, hi)` pairs.
            debug_assert!(m.width().is_multiple_of(2));
            let pairs_per_row = m.width() / 2;
            let initial_height = m.height() * pairs_per_row;
            let g_inv = F::two_adic_generator(log2_strict_usize(initial_height) + 1).inverse();
            let mut halve_inv_powers = g_inv
                .shifted_powers(F::ONE.halve())
                .collect_n(initial_height);
            reverse_slice_index_bits(&mut halve_inv_powers);

            // The first fold reads the borrowed matrix row by row, so `m` is never copied.
            let mut data = EF::zero_vec(initial_height);
            data.par_chunks_exact_mut(pairs_per_row)
                .zip(m.par_rows())
                .zip(halve_inv_powers.par_chunks_exact(pairs_per_row))
                .for_each(|((out, row), inv_powers)| {
                    for (o, (lo, hi), &halve_inv_power) in
                        izip!(out.iter_mut(), row.tuples::<(EF, EF)>(), inv_powers)
                    {
                        *o = (lo + hi).halve() + (lo - hi) * beta * halve_inv_power;
                    }
                });

            let mut current_beta = beta.square();
            let mut next_data = EF::zero_vec(initial_height / 2);

            for _ in 1..log_arity {
                let height = data.len() / 2;
                // For a bit-reversed table of `g_inv^i / 2` over `n` elements, the first `n/2`
                // entries already equal the bit-reversed table of `(g_inv^2)^i / 2` over `n/2`
                // elements, i.e. the table this round's halving factors need. So each round
                // reuses a shrinking prefix of the same table.
                next_data[..height]
                    .par_iter_mut()
                    .zip(data.par_chunks_exact(2))
                    .zip(&halve_inv_powers[..height])
                    .for_each(|((out, chunk), &halve_inv_power)| {
                        // chunk is guaranteed to be size 2 by par_chunks_exact
                        let lo = chunk[0];
                        let hi = chunk[1];

                        *out = (lo + hi).halve() + (lo - hi) * current_beta * halve_inv_power;
                    });
                current_beta = current_beta.square();

                // Ping-pong the two buffers; the tail of the new `data` is stale and dropped.
                core::mem::swap(&mut data, &mut next_data);
                data.truncate(height);
            }

            data
        }
    }
}

/// Unnormalized inverse FFT of four evaluations in bit-reversed order.
/// The supplied inverse fourth root must belong to this transform's domain.
#[inline]
fn ifft4<F: TwoAdicField, EF: ExtensionField<F>>(
    [y0, y2, y1, y3]: [EF; 4],
    root_inv: F,
) -> [EF; 4] {
    let a0 = y0 + y2;
    let a1 = y0 - y2;
    let a2 = y1 + y3;
    let a3 = (y1 - y3) * root_inv;
    [a0 + a2, a1 + a3, a0 - a2, a1 - a3]
}

/// Unnormalized inverse FFT of eight evaluations in bit-reversed order.
#[inline]
fn ifft8<F: TwoAdicField, EF: ExtensionField<F>>(
    [y0, y4, y2, y6, y1, y5, y3, y7]: [EF; 8],
) -> [EF; 8] {
    let root = F::two_adic_generator(3);
    let root_squared = root.square();
    // Derive every twiddle from this domain's root.
    // A field need not choose its fourth root to be the square of its eighth root.
    let fourth_root_inv = -root_squared;
    let [b0, b1, b2, b3] = ifft4([y0, y4, y2, y6], fourth_root_inv);
    let [b4, b5, b6, b7] = ifft4([y1, y5, y3, y7], fourth_root_inv);
    let t1 = b5 * -(root_squared * root);
    let t2 = b6 * fourth_root_inv;
    let t3 = b7 * -root;
    [
        b0 + b4,
        b1 + t1,
        b2 + t2,
        b3 + t3,
        b0 - b4,
        b1 - t1,
        b2 - t2,
        b3 - t3,
    ]
}

/// Whether `fold_matrix` folds a matrix of `height` rows over a base field of `field_bits`
/// bits with `fold_matrix_packed`, given a packing of `packing_width` lanes.
///
/// Packed arithmetic pays off where SIMD lanes multiply field elements natively, which
/// holds for fields of at most 32 bits. Wider fields emulate the lane product on common
/// targets, so they keep the scalar paths, as do width-1 packings. `PackedField` does not
/// bound the packing width, and the packed kernel bit-reverses lane indices and splits the
/// power-of-two height into whole blocks, so the width must also be a power of two no
/// larger than the height.
const fn use_packed_fold(packing_width: usize, height: usize, field_bits: usize) -> bool {
    packing_width > 1
        && packing_width.is_power_of_two()
        && height >= packing_width
        && field_bits <= 32
}

/// Fold `F::Packing::WIDTH` rows of `m` at a time, one row per SIMD lane.
///
/// Each row goes through the `log_arity` arity-2 rounds of `fold_matrix` without leaving
/// packed form. Round `s` halves pair `k` of row `t` by the base-field factor
///
/// ```text
///     g_inv^(2^s * rev(t)) * w_inv^(2^s * rev(k)) / 2
/// ```
///
/// where `g` generates the subgroup of order `height * arity`, `w = g^height` generates the
/// subgroup of order `arity`, and `rev` reverses the bits of a row or pair index. This is
/// the entry at `t * (arity >> (s + 1)) + k` of the bit-reversed `g_inv^i / 2` table the
/// other paths use, split into a packed per-row factor, squared once per round, and a
/// per-pair scalar that is merged with `beta^(2^s)`.
///
/// `F::Packing::WIDTH` must be a power of two, and `m.height()` a nonzero multiple of it.
fn fold_matrix_packed<F, EF, M>(beta: EF, log_arity: usize, m: &M) -> Vec<EF>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    M: Matrix<EF>,
{
    let width = F::Packing::WIDTH;
    let height = m.height();
    let pairs_per_row = 1 << (log_arity - 1);
    debug_assert!(width.is_power_of_two() && height >= width && height.is_multiple_of(width));
    debug_assert_eq!(m.width(), 2 * pairs_per_row);

    // Row `t = b * width + l` of block `b` has the factor
    //     g_inv^rev(t) = g_inv^rev(b) * (g_inv^num_blocks)^rev(l)
    // with `rev(b)` over the block index bits and `rev(l)` over the lane bits.
    let g_inv = F::two_adic_generator(log2_strict_usize(height) + log_arity).inverse();
    let num_blocks = height / width;
    let mut block_factors = g_inv.powers().collect_n(num_blocks);
    reverse_slice_index_bits(&mut block_factors);
    let lane_root = g_inv.exp_u64(num_blocks as u64);
    let log_width = log2_strict_usize(width);
    let lane_factors =
        F::Packing::from_fn(|lane| lane_root.exp_u64(reverse_bits_len(lane, log_width) as u64));

    // Pair factors `w_inv^rev(k)`, in bit-reversed order. Round `s` reads the prefix of
    // length `pairs_per_row >> s`, which holds `w_inv^(2^s * rev(k))` with `rev` taken over
    // that prefix's index bits.
    let w_inv = F::two_adic_generator(log_arity).inverse();
    let mut pair_factors = w_inv.powers().collect_n(pairs_per_row);
    reverse_slice_index_bits(&mut pair_factors);

    // Round `s` multiplies pair `k` by `beta^(2^s) * w_inv^(2^s * rev(k)) / 2`.
    let mut round_beta = beta;
    let round_scalars: Vec<Vec<EF>> = (0..log_arity)
        .map(|round| {
            let half_beta = round_beta.halve();
            round_beta = round_beta.square();
            pair_factors[..pairs_per_row >> round]
                .iter()
                .map(|&w| half_beta * w)
                .collect()
        })
        .collect();

    let fold =
        |lo: EF::ExtensionPacking, hi: EF::ExtensionPacking, scalar: EF, row_factor: F::Packing| {
            (lo + hi).halve() + (lo - hi) * scalar * row_factor
        };

    let mut folded = EF::zero_vec(height);
    folded
        .par_chunks_exact_mut(width)
        .zip(block_factors.par_iter())
        .enumerate()
        .for_each_init(
            || EF::ExtensionPacking::zero_vec(pairs_per_row),
            |pairs, (block, (out, &block_factor))| {
                let first_row = block * width;
                let column = |c| {
                    EF::ExtensionPacking::from_ext_fn(|lane| m.get(first_row + lane, c).unwrap())
                };

                let mut row_factor = lane_factors * block_factor;
                for (k, (pair, &scalar)) in pairs.iter_mut().zip(&round_scalars[0]).enumerate() {
                    *pair = fold(column(2 * k), column(2 * k + 1), scalar, row_factor);
                }

                // Later rounds fold adjacent packed pairs in place.
                for scalars in &round_scalars[1..] {
                    row_factor = row_factor.square();
                    for (k, &scalar) in scalars.iter().enumerate() {
                        pairs[k] = fold(pairs[2 * k], pairs[2 * k + 1], scalar, row_factor);
                    }
                }

                pairs[0].to_ext_slice(out);
            },
        );
    folded
}

/// Lagrange interpolation: given points `(xs[i], ys[i])`, evaluate at z.
///
/// Uses the barycentric formula for efficiency when xs are roots of unity.
fn lagrange_interpolate_at<F: TwoAdicField, EF: ExtensionField<F>>(
    xs: &[F],
    ys: &[EF],
    z: EF,
) -> EF {
    debug_assert_eq!(xs.len(), ys.len());
    let n = xs.len();

    if n == 0 {
        return EF::ZERO;
    }

    // If z equals one of the interpolation points, return early.
    for i in 0..n {
        if (z - xs[i]).is_zero() {
            return ys[i];
        }
    }

    let log_n = log2_strict_usize(n);

    // All xs lie in a coset of the 2^log_n roots of unity.
    let coset_power = xs[0].exp_power_of_2(log_n);
    let weight_scale = (F::from_usize(n) * coset_power).inverse();

    // Compute (z - x_i)^{-1} as a batch inversion
    let diffs: Vec<_> = xs.iter().map(|&x| z - x).collect();
    let diff_invs = batch_multiplicative_inverse(&diffs);

    // Compute L(z) = prod_i (z - x_i)
    let l_z = diffs.iter().copied().product::<EF>();

    // Barycentric formula: sum_i (w_i * y_i / (z - x_i))
    // where w_i = 1 / prod_{j != i} (x_i - x_j) = x_i * weight_scale.
    let mut result = EF::ZERO;
    for ((&x, &y), &diff_inv) in xs.iter().zip(ys).zip(diff_invs.iter()) {
        let weight = x * weight_scale;
        result += y * weight * diff_inv;
    }
    result * l_z
}

impl<Val, Dft, InputMmcs, FriMmcs, Challenge, Challenger> Pcs<Challenge, Challenger>
    for TwoAdicFriPcs<Val, Dft, InputMmcs, FriMmcs>
where
    Val: TwoAdicField + PrimeField64,
    Dft: TwoAdicSubgroupDft<Val> + Sync,
    InputMmcs: Mmcs<Val, MultiProof: Sync, Error: Sync>,
    FriMmcs: Mmcs<Challenge>,
    Challenge: ExtensionField<Val>,
    Challenger:
        FieldChallenger<Val> + CanObserve<FriMmcs::Commitment> + GrindingChallenger<Witness = Val>,
{
    type Domain = TwoAdicMultiplicativeCoset<Val>;
    type Commitment = InputMmcs::Commitment;
    type ProverData = InputMmcs::ProverData<RowMajorMatrix<Val>>;
    type Proof = FriProof<Challenge, FriMmcs, Val, Vec<BatchMultiOpening<Val, InputMmcs>>>;
    type Error = FriError<FriMmcs::Error, InputMmcs::Error>;
    type ProverError = FriProverError;

    /// Get the unique subgroup `H` of size `|H| = degree`.
    ///
    /// # Panics:
    /// This function will panic if `degree` is not a power of 2 or `degree > (1 << Val::TWO_ADICITY)`.
    fn natural_domain_for_degree(&self, degree: usize) -> Self::Domain {
        TwoAdicMultiplicativeCoset::new(Val::ONE, log2_strict_usize(degree)).unwrap()
    }

    /// Commit to a collection of evaluation matrices.
    ///
    /// Each element of `evaluations` contains a coset `shift * H` and a matrix `mat` with `mat.height() = |H|`.
    /// Interpreting each column of `mat` as the evaluations of a polynomial `p_i(x)` over `shift * H`,
    /// this computes the evaluations of `p_i` over `gK` where `g` is the chosen generator of the multiplicative group
    /// of `Val` and `K` is the unique subgroup of order `|H| << self.fri.log_blowup`.
    ///
    /// This then outputs a Merkle commitment to these evaluations.
    fn commit(
        &self,
        evaluations: impl IntoIterator<Item = (Self::Domain, RowMajorMatrix<Val>)>,
    ) -> Result<(Self::Commitment, Self::ProverData), Self::ProverError> {
        let ldes = self.coset_ldes(evaluations);

        Ok(
            // Commit to the bit-reversed LDEs.
            self.mmcs.commit(ldes),
        )
    }

    /// Open a batch of matrices at a collection of points.
    ///
    /// Returns the opened values along with a proof.
    ///
    /// This function assumes that all matrices correspond to evaluations over the
    /// coset `gH` where `g = Val::GENERATOR` and `H` is a subgroup of appropriate size depending on the
    /// matrix.
    fn open(
        &self,
        // For each multi-matrix commitment,
        commitment_data_with_opening_points: Vec<OpeningRequest<'_, Self::ProverData, Challenge>>,
        challenger: &mut Challenger,
    ) -> Result<(OpenedValues<Challenge>, Self::Proof), Self::ProverError> {
        /*

        A quick rundown of the optimizations in this function:
        We are trying to compute sum_i alpha^i * (p(X) - y)/(X - z),
        for each z an opening point, y = p(z). Each p(X) is given as evaluations in bit-reversed order
        in the columns of the matrices. y is computed by barycentric interpolation.
        X and p(X) are in the base field; alpha, y and z are in the extension.
        The primary goal is to minimize extension multiplications.

        - Instead of computing all alpha^i, we just compute alpha^i for i up to the largest width
        of a matrix, then multiply by an "alpha offset" when accumulating.
              a^0 x0 + a^1 x1 + a^2 x2 + a^3 x3 + ...
            = ( a^0 x0 + a^1 x1 ) + a^2 ( a^0 x2 + a^1 x3 ) + ...
            (see `alpha_pows`, `alpha_pow_offset`, `num_reduced`)
        For the first point a matrix is opened at, the offset is multiplied into the powers of
        alpha the matrix is compressed with, so those rows need no separate multiplication.
            (see `offset_alpha_powers`)

        - For each unique point z, we precompute 1/(X-z) for the largest subgroup opened at this point.
        Since we compute it in bit-reversed order, smaller subgroups can simply truncate the vector.
            (see `inv_denoms`)

        - Then, for each matrix (with columns p_i) and opening point z, we want:
            for each row (corresponding to subgroup element X):
                reduced[X] += alpha_offset * sum_i [ alpha^i * inv_denom[X] * (p_i[X] - y[i]) ]

            We can factor out inv_denom, and expand what's left:
                reduced[X] += alpha_offset * inv_denom[X] * sum_i [ alpha^i * p_i[X] - alpha^i * y[i] ]

            And separate the sum:
                reduced[X] += alpha_offset * inv_denom[X] * [ sum_i [ alpha^i * p_i[X] ] - sum_i [ alpha^i * y[i] ] ]

            And now the last sum doesn't depend on X, so we can precompute that for the matrix, too.
            So the hot loop (that depends on both X and i) is just:
                sum_i [ alpha^i * p_i[X] ]

            with alpha^i an extension, p_i[X] a base

        */

        // Contained in each `Self::ProverData` is a list of matrices which have been committed to.
        // We extract those matrices to be able to refer to them directly.
        let mats_and_points = commitment_data_with_opening_points
            .iter()
            .map(
                |OpeningRequest {
                     prover_data: data,
                     points,
                 }| {
                    let mats = self
                        .mmcs
                        .get_matrices(data)
                        .into_iter()
                        .map(|m| m.as_view())
                        .collect_vec();
                    debug_assert_eq!(
                        mats.len(),
                        points.len(),
                        "each matrix should have a corresponding set of evaluation points"
                    );
                    (mats, points)
                },
            )
            .collect_vec();

        // Reject every committed height before absorbing claims or starting a driver.
        for (batch, (matrices, points)) in mats_and_points.iter().enumerate() {
            for (matrix, (mat, points_for_mat)) in matrices.iter().zip(points.iter()).enumerate() {
                self.fri
                    .validate_input_height(log2_strict_usize(mat.height()))?;
                // Why: the verifier rejects a matrix with no claim, since nothing pins its width.
                // A proof for it could never verify, so refuse before any transcript work.
                if points_for_mat.is_empty() {
                    return Err(FriProverError::MatrixWithoutOpeningPoints { batch, matrix });
                }
            }
        }

        // Find the maximum height and the maximum width of matrices in the batch.
        // These do not need to correspond to the same matrix.
        let (global_max_height, global_max_width) = mats_and_points
            .iter()
            .flat_map(|(mats, _)| mats.iter().map(|m| (m.height(), m.width())))
            .reduce(|(hmax, wmax), (h, w)| (hmax.max(h), wmax.max(w)))
            .expect("No Matrices Supplied?");
        let log_global_max_height = log2_strict_usize(global_max_height);

        // Get all values of the coset `gH` for the largest necessary subgroup `H`.
        // We also bit reverse which means that coset has the nice property that
        // `coset[..2^i]` contains the values of `gK` for `|K| = 2^i`.
        let coset = {
            let coset =
                TwoAdicMultiplicativeCoset::new(Val::GENERATOR, log_global_max_height).unwrap();
            let mut coset_points = coset.iter().collect();
            reverse_slice_index_bits(&mut coset_points);
            coset_points
        };

        // For each unique opening point z, we will find the largest degree bound
        // for that point, and precompute 1/(z - X) for the largest subgroup (in bitrev order).
        let inv_denoms = compute_inverse_denominators(&mats_and_points, &coset);
        drop(coset);

        // Precompute adjusted barycentric weights once per opening point.
        // adjusted[i] = 1/(z - x_i) - 1/z, reused across all matrices opened at z.
        // Every matrix opened at `z` interpolates over a prefix of at most
        // `denoms.len() >> log_blowup` weights (see `h` below), so that is all we compute.
        let adjusted_weights: LinearMap<Challenge, Vec<Challenge>> = inv_denoms
            .iter()
            .map(|(point, denoms)| {
                let prefix_len = denoms.len() >> self.fri.log_blowup;
                (
                    *point,
                    compute_adjusted_weights(*point, &denoms[..prefix_len]),
                )
            })
            .collect();

        // Evaluate coset representations and write openings to the challenger
        let all_opened_values = mats_and_points
            .iter()
            .map(|(mats, points)| {
                // For each collection of matrices
                izip!(mats.iter(), points.iter())
                    .map(|(mat, points_for_mat)| {
                        // Every committed matrix is assumed to be an LDE at `self.fri.log_blowup`;
                        // `commit`/`commit_ldes` enforce `height >= 1 << log_blowup`. A larger actual
                        // blowup is still sound, just slightly slower.
                        // Ideally, polynomials would be passed in with their blow-up factors known.

                        // The point of this correction is that each column of the matrix corresponds to a low degree polynomial.
                        // Hence we can save time by restricting the height of the matrix to be the minimal height which
                        // uniquely identifies the polynomial.
                        let h = mat.height() >> self.fri.log_blowup;

                        // `subgroup` and `mat` are both in bit-reversed order, so we can truncate.
                        let (low_coset, _) = mat.split_rows(h);

                        points_for_mat
                            .iter()
                            .map(|&point| {
                                let _guard =
                                    debug_span!("evaluate matrix", dims = %mat.dimensions())
                                        .entered();

                                // Use Barycentric interpolation to evaluate each column of the matrix at the given point.
                                debug_span!("compute opened values with Lagrange interpolation")
                                    .in_scope(|| {
                                        // Slice the precomputed adjusted weights to match this matrix's height.
                                        // Zero-allocation hot path: straight to the SIMD dot product.
                                        let adj = &adjusted_weights.get(&point).unwrap()[..h];
                                        low_coset.interpolate_coset_with_precomputation(
                                            Val::GENERATOR,
                                            point,
                                            adj,
                                        )
                                    })
                            })
                            .collect_vec()
                    })
                    .collect_vec()
            })
            .collect_vec();

        drop(adjusted_weights);

        // Describe the transcript before running it.
        //
        // Every number comes from the parameters and the matrices this prover holds.
        // The verifier builds the identical description from the claims it is handed.
        let mut transcript = PcsProverTranscript::<Challenger, Val, Challenge>::new(
            challenger,
            PcsShape::from_opened_values(&self.fri, &all_opened_values),
        );

        // Bind every claimed evaluation, in commitment, matrix and point order.
        transcript.claimed_openings(&all_opened_values);

        // Grind, then draw the challenge that batches the claims just bound.
        //
        // Why: the witness commits the prover to those openings before it learns the challenge.
        // Hunting for a challenge that makes a false batched claim look low degree costs
        // `2^batch_proof_of_work_bits` work per candidate.
        //
        // Soundness error: at minimum `k/|EF|`, over the linear combination
        //
        //     sum_i alpha^i * (f_i(zeta) - f_i(x)) / (zeta - x)
        //
        // where `k` counts every (function, opening point) pair.
        // For a univariate STARK that is twice the trace width plus the quotient chunk count.
        //
        // This site's error grows with the batch, unlike the query phase's.
        // On a wide instance over a small field it is what limits proven soundness.
        let (alpha, batch_pow_witness) = transcript.batch_phase();
        // A zero difficulty still occupies a slot in the proof, keeping its shape fixed.
        let batch_pow_witness = batch_pow_witness.unwrap_or(Val::ZERO);

        // We precompute the packed powers of alpha once, up to the widest matrix. Each matrix
        // compresses its rows (`rowwise_packed_dot_product`) against a prefix of these powers,
        // scaled by the alpha offset of the first point it is opened at (see
        // `offset_alpha_powers`); the per-opening combination below unpacks `alpha`'s powers
        // lazily via `alpha.powers()`, so we never materialize a full unpacked copy.
        let packed_alpha_powers =
            Challenge::ExtensionPacking::packed_ext_powers_capped(alpha, global_max_width)
                .collect_vec();

        // Now that we have sent the openings to the verifier, it remains to prove
        // that those openings are correct.

        // Given a low degree polynomial `f(x)` with claimed evaluation `f(zeta)`, we can check
        // that `f(zeta)` is correct by doing a low degree test on `(f(zeta) - f(x))/(zeta - x)`.
        // We will use `alpha` to batch together both different claimed openings `zeta` and
        // different polynomials `f` whose evaluation vectors have the same height.

        // TODO: If we allow different polynomials to have different blow_up factors
        // we may need to revisit this and to ensure it is safe to batch them together.

        // num_reduced records the number of (function, opening point) pairs for each `log_height`.
        // TODO: This should really be `[0; Val::TWO_ADICITY + 1]` but that runs into issues with generics.
        let mut num_reduced = [0; 33];

        // For each `log_height` from 2^1 -> 2^32, reduced_openings will contain either `None`
        // if there are no matrices of that height, or `Some(vec)` where `vec` is equal to
        // a weighted sum of `(f(zeta) - f(x))/(zeta - x)` over all `f`'s of that height and
        // for each `f`, all opening points `zeta`. The sum is weighted by powers of the challenge alpha.
        let mut reduced_openings: [_; 33] = core::array::from_fn(|_| None);

        for ((mats, points), openings_for_round) in
            mats_and_points.iter().zip(all_opened_values.iter())
        {
            for (mat, points_for_mat, openings_for_mat) in
                izip!(mats.iter(), points.iter(), openings_for_round.iter())
            {
                let _guard =
                    debug_span!("reduce matrix quotient", dims = %mat.dimensions()).entered();

                let log_height = log2_strict_usize(mat.height());

                // If this is our first matrix at this height, initialise reduced_openings to zero.
                // Otherwise, get a mutable reference to it.
                let reduced_opening_for_log_height = reduced_openings[log_height]
                    .get_or_insert_with(|| Challenge::zero_vec(mat.height()));
                debug_assert_eq!(reduced_opening_for_log_height.len(), mat.height());

                // The first point this matrix is opened at weights it by
                // `alpha^num_reduced[log_height]` (see below). Scaling the powers of alpha by
                // that offset folds the weight into the compression.
                let first_alpha_pow_offset = alpha.exp_u64(num_reduced[log_height] as u64);
                let offset_alpha_powers = packed_alpha_powers
                    [..mat.width().div_ceil(Val::Packing::WIDTH)]
                    .iter()
                    .map(|&power| power * first_alpha_pow_offset)
                    .collect_vec();

                // Treating our matrix M as the evaluations of functions f_0, f_1, ...
                // Compute the evaluations of `first_alpha_pow_offset * Mred(x)` where
                // `Mred(x) = f_0(x) + alpha*f_1(x) + ...`
                let mat_compressed = debug_span!("compress mat").in_scope(|| {
                    // This will be reused for all points z which M is opened at so we collect into a vector.
                    mat.rowwise_packed_dot_product::<Challenge>(&offset_alpha_powers)
                        .collect::<Vec<_>>()
                });

                for (point_index, (&point, openings)) in
                    points_for_mat.iter().zip(openings_for_mat).enumerate()
                {
                    // If we have multiple matrices at the same height, we need to scale alpha to combine them.
                    // This means that reduced_openings will contain:
                    // Mred_0(x) + alpha^{M_0.width()}Mred_1(x) + alpha^{M_0.width() + M_1.width()}Mred_2(x) + ...
                    // Where M_0, M_1, ... are the matrices of the same height.
                    let alpha_pow_offset = alpha.exp_u64(num_reduced[log_height] as u64);

                    // As we have all the openings `f_i(z)`, we can combine them using `alpha`
                    // in an identical way to before to compute `Mred(z)`.
                    let reduced_openings: Challenge =
                        dot_product(alpha.powers(), openings.iter().copied());
                    let weighted_openings = alpha_pow_offset * reduced_openings;

                    let rows = mat_compressed
                        .par_iter()
                        .zip(reduced_opening_for_log_height.par_iter_mut())
                        // inv_denoms contains `1/(z - x)` for `x` in a coset `gK`.
                        // If `|K| =/= mat.height()` we actually want a subset of this
                        // corresponding to the evaluations over `gH` for `|H| = mat.height()`.
                        // As inv_denoms is bit reversed, the evaluations over `gH` are exactly
                        // the evaluations over `gK` at the indices `0..mat.height()`.
                        // So zip will truncate to the desired smaller length.
                        .zip(inv_denoms.get(&point).unwrap().par_iter());

                    // Map the function `Mred(x) -> (Mred(z) - Mred(x))/(z - x)`
                    // across the evaluation vector of `Mred(x)`, weighted by `alpha_pow_offset`.
                    // The first point needs no rescale, saving an extension multiplication per row.
                    if point_index == 0 {
                        rows.for_each(|((&reduced_row, ro), &inv_denom)| {
                            *ro += (weighted_openings - reduced_row) * inv_denom;
                        });
                    } else {
                        // `alpha_pow_offset = first_alpha_pow_offset * rescale`, since every
                        // earlier point of this matrix advanced the offset by `mat.width()`.
                        let rescale = alpha.exp_u64((point_index * mat.width()) as u64);
                        rows.for_each(|((&reduced_row, ro), &inv_denom)| {
                            *ro += (weighted_openings - rescale * reduced_row) * inv_denom;
                        });
                    }
                    num_reduced[log_height] += mat.width();
                }
            }
        }

        drop(inv_denoms);

        // It remains to prove that all evaluation vectors in reduced_openings correspond to
        // low degree functions.
        let fri_input = reduced_openings.into_iter().rev().flatten().collect_vec();

        let folding: TwoAdicFriFoldingForMmcs<Val, InputMmcs> = TwoAdicFriFolding(PhantomData);

        // Produce the FRI proof, bracketed as a sub-protocol of this transcript.
        //
        // FRI seeds its own description from the sponge state reached here.
        let fri_proof = transcript.delegate(|challenger| {
            #[cfg(test)]
            {
                prover::prove_fri_with_schedule(
                    &folding,
                    &self.fri,
                    fri_input,
                    challenger,
                    log_global_max_height,
                    &commitment_data_with_opening_points,
                    &self.mmcs,
                    batch_pow_witness,
                    self.forged_fold_schedule.clone(),
                )
            }
            #[cfg(not(test))]
            {
                prover::prove_fri(
                    &folding,
                    &self.fri,
                    fri_input,
                    challenger,
                    log_global_max_height,
                    &commitment_data_with_opening_points,
                    &self.mmcs,
                    batch_pow_witness,
                )
            }
        });

        // A rejected run played fewer steps than it described.
        //
        // Release the driver rather than close it, since no proof is emitted.
        let fri_proof = match fri_proof {
            Ok(fri_proof) => fri_proof,
            Err(error) => {
                transcript.abort();
                return Err(error);
            }
        };

        // Every described step has now been played.
        transcript.finish();

        Ok((all_opened_values, fri_proof))
    }

    fn verify(
        &self,
        // For each commitment:
        commitments_with_opening_points: Vec<
            CommitmentOpening<Challenge, Self::Commitment, Self::Domain>,
        >,
        proof: &Self::Proof,
        challenger: &mut Challenger,
    ) -> Result<(), Self::Error> {
        // A zero grinding budget leaves the witness unread, so every field is pinned here
        // rather than by its grind.
        //
        //     bits = 0 -> prover emits zero, verifier reads nothing -> pin the field here
        //     bits > 0 -> prover grinds,     verifier resamples     -> the grind pins it
        //
        // The FRI verifier repeats it, since it can also be called on its own.
        verifier::check_canonical_pow_witnesses(&self.fri, proof)?;

        // Reject a grinding difficulty the base field cannot sample, before the batching grind.
        //
        // The FRI verifier repeats it, since it can also be called on its own.
        self.fri.check_pow_bits::<Challenger, _, _>()?;

        // Describe the transcript from the claims, which are this verifier's own input.
        //
        // The prover built the identical description from the matrices it opened.
        let mut transcript = PcsVerifierTranscript::<Challenger, Val, Challenge>::new(
            challenger,
            PcsShape::from_claims(&self.fri, &commitments_with_opening_points),
        );

        // Replay every claimed evaluation, in commitment, matrix and point order.
        //
        // A failure poisons the driver on its way out, so dropping it here is silent.
        transcript.claimed_openings(&commitments_with_opening_points)?;

        // Replay the grind and redraw the challenge that batches the claims.
        let alpha = transcript.batch_phase(Some(proof.batch_pow_witness))?;

        let folding: TwoAdicFriFoldingForMmcs<Val, InputMmcs> = TwoAdicFriFolding(PhantomData);

        // Run the low-degree test inside the bracket, lending it the sponge.
        //
        // Invariant: the bracket closes whichever way the delegated run goes.
        //
        //     delegate  -> Begin, run, End      (End is recorded on any outcome)
        //     finish    -> every described step replayed
        //     rejection -> propagated afterwards, never across an unfinished driver
        let result = transcript.delegate(|challenger| {
            verifier::verify_fri(
                &folding,
                &self.fri,
                proof,
                challenger,
                &commitments_with_opening_points,
                &self.mmcs,
                alpha,
            )
        });

        // Every described step has now been replayed.
        transcript.finish();

        result
    }
}

impl<Val, Dft, InputMmcs, FriMmcs, Challenge, Challenger> UnivariateStarkPcs<Challenge, Challenger>
    for TwoAdicFriPcs<Val, Dft, InputMmcs, FriMmcs>
where
    Val: TwoAdicField + PrimeField64,
    Dft: TwoAdicSubgroupDft<Val> + Sync,
    InputMmcs: Mmcs<Val, MultiProof: Sync, Error: Sync>,
    FriMmcs: Mmcs<Challenge>,
    Challenge: ExtensionField<Val>,
    Challenger:
        FieldChallenger<Val> + CanObserve<FriMmcs::Commitment> + GrindingChallenger<Witness = Val>,
{
    type EvaluationsOnDomain<'a> = BitReversedMatrixView<RowMajorMatrixCow<'a, Val>>;

    const ZK: bool = false;

    fn log_max_trace_height(&self) -> usize {
        // The committed LDE must still fit in a subgroup of the base field.
        Val::TWO_ADICITY.saturating_sub(self.fri.log_blowup)
    }

    fn log_min_trace_height(&self) -> usize {
        // Multiplicative coset selectors are defined at every height, down to a single row.
        0
    }

    fn get_quotient_ldes(
        &self,
        evaluations: impl IntoIterator<Item = (Self::Domain, RowMajorMatrix<Val>)>,
        _num_chunks: usize,
    ) -> Result<Vec<RowMajorMatrix<Val>>, Self::ProverError> {
        Ok(self.coset_ldes(evaluations))
    }

    fn commit_ldes(
        &self,
        ldes: Vec<RowMajorMatrix<Val>>,
    ) -> Result<(Self::Commitment, Self::ProverData), Self::ProverError> {
        // Opening assumes every committed matrix is an LDE at `self.fri.log_blowup` and recovers the
        // underlying polynomial degree as `height >> log_blowup`. A matrix shorter than the blowup
        // factor would silently yield a zero-height degree and a malformed proof, so reject it here.
        let min_height = 1 << self.fri.log_blowup;
        for lde in &ldes {
            assert!(
                lde.height() >= min_height,
                "committed LDE height {} is smaller than the blowup factor {min_height}",
                lde.height()
            );
        }
        Ok(self.mmcs.commit(ldes))
    }

    /// Given the evaluations on a domain `gH`, return the evaluations on a different domain `g'K`.
    ///
    /// Arguments:
    /// - `prover_data`: The prover data containing all committed evaluation matrices.
    /// - `idx`: The index of the matrix containing the evaluations we want. These evaluations
    ///   are assumed to be over the coset `gH` where `g = Val::GENERATOR`.
    /// - `domain`: The domain `g'K` on which to get evaluations on.
    ///
    /// When `g' = g` (i.e. `Val::GENERATOR`) and `K` is a subgroup of `H`, this is a simple
    /// truncation of the bit-reversed LDE. Otherwise, we recover the polynomial coefficients
    /// from the committed LDE and re-evaluate on the requested domain.
    fn get_evaluations_on_domain<'a>(
        &self,
        prover_data: &'a Self::ProverData,
        idx: usize,
        domain: Self::Domain,
    ) -> Self::EvaluationsOnDomain<'a> {
        let lde = self.mmcs.get_matrices(prover_data)[idx];
        if domain.shift() == Val::GENERATOR && lde.height() >= domain.size() {
            return lde.split_rows(domain.size()).0.as_cow().bit_reverse_rows();
        }

        // The committed LDE contains bit-reversed evaluations over `gH`. Its first
        // `poly_height` rows are exactly the bit-reversed evaluations over the
        // order-`poly_height` subgroup `gK` (bit-reversing an index below `poly_height`
        // within the larger domain equals bit-reversing it within the smaller one and
        // shifting the result up by `log_blowup` zero bits). Un-bit-reversing that prefix
        // and taking a `poly_height`-sized coset iDFT therefore recovers the polynomial's
        // coefficients directly, without touching the rest of the LDE.
        let poly_height = lde.height() >> self.fri.log_blowup;
        let lde_mat = lde
            .split_rows(poly_height)
            .0
            .bit_reverse_rows()
            .to_row_major_matrix();
        let mut coeffs = self.dft.coset_idft_batch(lde_mat, Val::GENERATOR);
        let width = coeffs.width();
        coeffs.values.resize(domain.size() * width, Val::ZERO);
        let result = self
            .dft
            .coset_dft_batch(coeffs, domain.shift())
            .bit_reverse_rows()
            .to_row_major_matrix();
        let result_width = result.width();

        RowMajorMatrixCow::new(Cow::Owned(result.values), result_width).bit_reverse_rows()
    }

    fn build_periodic_lde_table(
        &self,
        periodic_cols: &[Vec<Val>],
        trace_domain: Self::Domain,
        quotient_domain: Self::Domain,
    ) -> PeriodicLdeTable<Val> {
        build_periodic_lde_table_two_adic(&self.dft, periodic_cols, &trace_domain, &quotient_domain)
    }
}

/// Compute vectors of inverse denominators for each unique opening point.
///
/// Arguments:
/// - `mats_and_points` is a list of matrices and for each matrix a list of points. We assume that
///    the total number of distinct points is very small as several methods contained herein are `O(n^2)`
///    in the number of points.
/// - `coset` is the set of points `gH` where `H` a two-adic subgroup such that `|H|` is greater
///     than or equal to the largest height of any matrix in `mats_and_points`. The values
///     in `coset` must be in bit-reversed order.
///
/// For each point `z`, let `M` be the matrix of largest height which opens at `z`.
/// let `H_z` be the unique subgroup of order `M.height()`. Compute the vector of
/// `1/(z - x)` for `x` in `gH_z`.
///
/// Return a LinearMap which allows us to recover the computed vectors for each `z`.
#[instrument(skip_all)]
fn compute_inverse_denominators<F: TwoAdicField, EF: ExtensionField<F>, M: Matrix<F>>(
    mats_and_points: &[(Vec<M>, &Vec<Vec<EF>>)],
    coset: &[F],
) -> LinearMap<EF, Vec<EF>> {
    // For each `z`, find the maximal height of any matrix which we need to
    // open at `z`.
    let mut max_log_height_for_point: LinearMap<EF, usize> = LinearMap::new();
    for (mats, points) in mats_and_points {
        for (mat, points_for_mat) in izip!(mats, *points) {
            let log_height = log2_strict_usize(mat.height());
            for &z in points_for_mat {
                if let Some(lh) = max_log_height_for_point.get_mut(&z) {
                    *lh = core::cmp::max(*lh, log_height);
                } else {
                    max_log_height_for_point.insert(z, log_height);
                }
            }
        }
    }

    // Compute the inverse denominators for each point `z`.
    max_log_height_for_point
        .into_iter()
        .map(|(z, log_height)| {
            // As coset is stored in bit-reversed order, the prefix is the right subgroup.
            let xs = &coset[..(1 << log_height)];
            let mut inverses = EF::zero_vec(xs.len());
            batch_multiplicative_inverse_map(xs, |&x| z - x, &mut inverses);
            (z, inverses)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use p3_baby_bear::{BabyBear, Poseidon2BabyBear};
    use p3_challenger::DuplexChallenger;
    use p3_commit::ExtensionMmcs;
    use p3_dft::Radix2Dit;
    use p3_field::extension::BinomialExtensionField;
    use p3_field::{Field, PrimeCharacteristicRing};
    use p3_goldilocks::Goldilocks;
    use p3_matrix::dense::RowMajorMatrixView;
    use p3_merkle_tree::MerkleTreeMmcs;
    use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
    use rand::distr::{Distribution, StandardUniform};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::verifier::PowPhase;

    type F = BabyBear;
    type EF = BinomialExtensionField<BabyBear, 4>;

    type Perm = Poseidon2BabyBear<16>;
    type MyHash = PaddingFreeSponge<Perm, 16, 8, 8>;
    type MyCompress = TruncatedPermutation<Perm, 2, 8, 16>;
    type ValMmcs =
        MerkleTreeMmcs<<F as Field>::Packing, <F as Field>::Packing, MyHash, MyCompress, 2, 8>;
    type ChallengeMmcs = ExtensionMmcs<F, EF, ValMmcs>;
    type Challenger = DuplexChallenger<F, Perm, 16, 8>;
    type MyPcs = TwoAdicFriPcs<F, Radix2Dit<F>, ValMmcs, ChallengeMmcs>;
    type Commitment = <ValMmcs as Mmcs<F>>::Commitment;
    type Domain = TwoAdicMultiplicativeCoset<F>;
    type Claims = Vec<CommitmentWithOpeningPoints<EF, Commitment, Domain>>;
    type MyProof = <MyPcs as Pcs<EF, Challenger>>::Proof;
    type TestError = FriError<<ChallengeMmcs as Mmcs<EF>>::Error, <ValMmcs as Mmcs<F>>::Error>;

    // A wrong coset prefix, reused block offset, sign, or per-point height must disagree
    // with independently inverted elements of the point's own subgroup.
    #[test]
    fn inverse_denominators_match_individual_inverses() {
        fn check<Base: TwoAdicField, Ext: ExtensionField<Base>>()
        where
            StandardUniform: Distribution<Ext>,
        {
            let mut rng = SmallRng::seed_from_u64(23);
            let log_heights = [0, 1, 2, 3, 9, 10, 11, 12];
            for shift in [Base::ONE, Base::GENERATOR, Base::GENERATOR.square()] {
                let mut coset = Base::two_adic_generator(12)
                    .shifted_powers(shift)
                    .take(1 << 12)
                    .collect_vec();
                reverse_slice_index_bits(&mut coset);
                let points = (0..=log_heights.len())
                    .map(|_| {
                        loop {
                            let z: Ext = rng.random();
                            if coset.iter().all(|&x| z != Ext::from(x)) {
                                break z;
                            }
                        }
                    })
                    .collect_vec();
                let point_lists = log_heights
                    .iter()
                    .enumerate()
                    .map(|(i, _)| vec![points[i], points[8], points[8]])
                    .collect_vec();
                let first_points = point_lists[..4].to_vec();
                let last_points = point_lists[4..].to_vec();
                let mats = log_heights
                    .iter()
                    .map(|&log_height| RowMajorMatrix::new(vec![Base::ZERO; 1 << log_height], 1))
                    .collect_vec();
                let rounds = vec![
                    (mats[..4].to_vec(), &first_points),
                    (mats[4..].to_vec(), &last_points),
                ];
                let inverses = compute_inverse_denominators(&rounds, &coset);
                for (i, &z) in points.iter().enumerate() {
                    let log_height = log_heights[i.min(7)];
                    let expected = (0..1 << log_height)
                        .map(|j| {
                            let x = shift
                                * Base::two_adic_generator(log_height)
                                    .exp_u64(reverse_bits_len(j, log_height) as u64);
                            (z - x).inverse()
                        })
                        .collect_vec();
                    assert_eq!(inverses.get(&z), Some(&expected));
                }
                let keys = inverses.into_iter().map(|(z, _)| z).collect_vec();
                let expected_keys = [points[0], points[8]]
                    .into_iter()
                    .chain(points[1..8].iter().copied())
                    .collect_vec();
                assert_eq!(keys, expected_keys);
            }
        }
        check::<F, EF>();
        check::<F, F>();
        check::<Goldilocks, BinomialExtensionField<Goldilocks, 2>>();
    }

    #[test]
    #[should_panic(expected = "Tried to invert zero")]
    fn inverse_denominators_reject_zero_in_a_small_domain() {
        let points = vec![vec![EF::ONE]];
        let rounds = vec![(vec![RowMajorMatrix::new(vec![F::ZERO], 1)], &points)];
        compute_inverse_denominators(&rounds, &[F::ONE]);
    }

    #[test]
    #[should_panic(expected = "Tried to invert zero")]
    fn inverse_denominators_reject_zero_in_a_later_block() {
        let coset = F::two_adic_generator(11)
            .shifted_powers(F::GENERATOR)
            .take(1 << 11)
            .collect_vec();
        let points = vec![vec![EF::from(coset[1025])]];
        let rounds = vec![(
            vec![RowMajorMatrix::new(vec![F::ZERO; 1 << 11], 1)],
            &points,
        )];
        compute_inverse_denominators(&rounds, &coset);
    }

    /// Grinding difficulty the roundtrip fixture proves at.
    ///
    /// Positive so the witness is genuinely absorbed.
    /// A zero-bit check short-circuits without reading the witness at all.
    const BATCH_POW_BITS: usize = 1;

    /// Run a real prover roundtrip and return everything a verifier needs.
    ///
    /// One commitment, two matrices, one opening point each.
    ///
    /// The claimed openings therefore nest as:
    ///
    /// ```text
    ///     claims           = [commitment_0]         // 1 commitment
    ///     claims[0].1      = [matrix_0, matrix_1]   // 2 matrices
    ///     claims[0].1[i].1 = [point_0]              // 1 point each
    /// ```
    ///
    /// The challenger is advanced past the commitment, ready for `Pcs::verify`.
    fn make_pcs_fixture() -> (MyPcs, Claims, MyProof, Challenger) {
        make_pcs_fixture_at(BATCH_POW_BITS)
    }

    /// The same roundtrip at a caller-chosen batch difficulty.
    ///
    /// The difficulty reaches the transcript's description, so prover and verifier must
    /// be built from the same number for the replay to line up.
    fn make_pcs_fixture_at(batch_pow_bits: usize) -> (MyPcs, Claims, MyProof, Challenger) {
        // Fixed seed keeps the roundtrip deterministic.
        let mut rng = SmallRng::seed_from_u64(42);

        let perm = Perm::new_from_rng_128(&mut rng);
        let hash = MyHash::new(perm.clone());
        let compress = MyCompress::new(perm.clone());

        let val_mmcs = ValMmcs::new(hash.clone(), compress.clone(), 0);
        let challenge_mmcs = ChallengeMmcs::new(ValMmcs::new(hash, compress, 0));

        // Minimal sound parameters: blowup 2, binary folding, 2 queries.
        let fri_params = FriParameters {
            log_blowup: 1,
            log_final_poly_len: 0,
            max_log_arity: 1,
            num_queries: 2,
            batch_proof_of_work_bits: batch_pow_bits,
            commit_proof_of_work_bits: 0,
            query_proof_of_work_bits: 0,
            mmcs: challenge_mmcs,
        };
        let pcs = MyPcs::new(Radix2Dit::default(), val_mmcs, fri_params);

        // Two matrices of different widths, so moving a value between them is observable.
        let log_degree = 3;
        let domain =
            <MyPcs as Pcs<EF, Challenger>>::natural_domain_for_degree(&pcs, 1 << log_degree);
        let traces = [2, 3].map(|width| {
            (
                domain,
                RowMajorMatrix::<F>::rand_nonzero(&mut rng, 1 << log_degree, width),
            )
        });
        let (commitment, prover_data) =
            <MyPcs as Pcs<EF, Challenger>>::commit(&pcs, traces).unwrap();

        // Prover: observe the commitment, sample the point, open.
        let mut p_challenger = Challenger::new(perm.clone());
        p_challenger.observe(&commitment);
        let zeta: EF = p_challenger.sample_algebra_element();
        let (opened_values, proof) = pcs
            .open(
                vec![(&prover_data, vec![vec![zeta], vec![zeta]]).into()],
                &mut p_challenger,
            )
            .unwrap();

        // Verifier: replay up to the point sample so a valid proof must pass.
        let mut v_challenger = Challenger::new(perm);
        v_challenger.observe(&commitment);
        let v_zeta: EF = v_challenger.sample_algebra_element();
        assert_eq!(
            v_zeta, zeta,
            "prover and verifier must sample the same point"
        );

        let claims = vec![
            (
                commitment,
                opened_values[0]
                    .iter()
                    .map(|matrix| (domain, vec![(zeta, matrix[0].clone())]))
                    .collect(),
            )
                .into(),
        ];

        (pcs, claims, proof, v_challenger)
    }

    #[test]
    fn open_rejects_a_matrix_without_opening_points() {
        // Fixture state: one commitment of two 8-row matrices, the second opened at no point.
        //
        //     points = [[zeta], []]
        //
        // Invariant: the verifier pins each width to a claim, so the prover refuses up front.
        let mut rng = SmallRng::seed_from_u64(42);
        let perm = Perm::new_from_rng_128(&mut rng);
        let hash = MyHash::new(perm.clone());
        let compress = MyCompress::new(perm.clone());
        let val_mmcs = ValMmcs::new(hash.clone(), compress.clone(), 0);
        let challenge_mmcs = ChallengeMmcs::new(ValMmcs::new(hash, compress, 0));
        let pcs = MyPcs::new(
            Radix2Dit::default(),
            val_mmcs,
            FriParameters::new_testing(challenge_mmcs, 0),
        );
        let domain = <MyPcs as Pcs<EF, Challenger>>::natural_domain_for_degree(&pcs, 8);
        let traces = [2, 3].map(|width| {
            (
                domain,
                RowMajorMatrix::<F>::rand_nonzero(&mut rng, 8, width),
            )
        });
        let (commitment, prover_data) =
            <MyPcs as Pcs<EF, Challenger>>::commit(&pcs, traces).unwrap();

        let mut challenger = Challenger::new(perm);
        challenger.observe(&commitment);
        let zeta: EF = challenger.sample_algebra_element();

        // Mutation: dropping the guard lets the prover emit a proof the verifier rejects
        // with `FriError::MatrixWithoutOpeningPoints { batch: 0, matrix: 1 }`.
        let result = pcs.open(
            vec![(&prover_data, vec![vec![zeta], vec![]]).into()],
            &mut challenger,
        );
        assert_eq!(
            result.err(),
            Some(FriProverError::MatrixWithoutOpeningPoints {
                batch: 0,
                matrix: 1
            })
        );
    }

    /// Verify with fully qualified syntax so the type parameters are unambiguous.
    fn run_pcs_verify(
        pcs: &MyPcs,
        claims: Claims,
        proof: &MyProof,
        challenger: &mut Challenger,
    ) -> Result<(), TestError> {
        <MyPcs as Pcs<EF, Challenger>>::verify(pcs, claims, proof, challenger)
    }

    #[test]
    fn terminal_height_rejection_preserves_pcs_challenger() {
        for (heights, expected_log_height) in [(vec![2], 2), (vec![1], 1), (vec![8, 2], 2)] {
            let (mut pcs, _, _, mut challenger) = make_pcs_fixture();
            pcs.fri.log_final_poly_len = 1;
            let evaluations = heights
                .iter()
                .map(|&height| {
                    let domain =
                        <MyPcs as Pcs<EF, Challenger>>::natural_domain_for_degree(&pcs, height);
                    (domain, RowMajorMatrix::new(vec![F::ONE; height], 1))
                })
                .collect_vec();
            let (_, data) = <MyPcs as Pcs<EF, Challenger>>::commit(&pcs, evaluations).unwrap();
            let mut before = challenger.clone();
            let result = pcs.open(
                vec![(&data, vec![vec![EF::TWO]; heights.len()]).into()],
                &mut challenger,
            );
            assert!(matches!(result, Err(FriProverError::InputHeightTooSmall {
                log_input_height, log_final_height: 2,
            }) if log_input_height == expected_log_height));
            assert_eq!(
                challenger.sample_algebra_element::<EF>(),
                before.sample_algebra_element::<EF>()
            );
        }
    }

    #[test]
    fn terminal_height_rejection_preserves_core_challenger() {
        for (heights, max_log_height, min_log_height) in
            [(vec![4], 2, 2), (vec![2], 1, 1), (vec![16, 4], 4, 2)]
        {
            let (mut pcs, _, _, mut challenger) = make_pcs_fixture();
            pcs.fri.log_final_poly_len = 1;
            let mut before = challenger.clone();
            let folding: TwoAdicFriFoldingForMmcs<F, ValMmcs> = TwoAdicFriFolding(PhantomData);
            let proof = prover::prove_fri(
                &folding,
                &pcs.fri,
                heights
                    .into_iter()
                    .map(|height| vec![EF::ZERO; height])
                    .collect(),
                &mut challenger,
                max_log_height,
                &[],
                &pcs.mmcs,
                F::ZERO,
            );
            assert!(matches!(proof, Err(FriProverError::InputHeightTooSmall {
                log_input_height, log_final_height: 2,
            }) if log_input_height == min_log_height));
            assert_eq!(
                challenger.sample_algebra_element::<EF>(),
                before.sample_algebra_element::<EF>()
            );
        }
    }

    #[test]
    fn terminal_height_valid_boundaries_roundtrip() {
        for (height, log_final_poly_len) in [(4, 1), (1, 0)] {
            let (mut pcs, _, _, mut challenger) = make_pcs_fixture();
            pcs.fri.log_final_poly_len = log_final_poly_len;
            let domain = <MyPcs as Pcs<EF, Challenger>>::natural_domain_for_degree(&pcs, height);
            let (commitment, data) = <MyPcs as Pcs<EF, Challenger>>::commit(
                &pcs,
                [(domain, RowMajorMatrix::new(vec![F::ONE; height], 1))],
            )
            .unwrap();
            challenger.observe(&commitment);
            let mut verifier = challenger.clone();
            let (values, proof) = pcs
                .open(vec![(&data, vec![vec![EF::TWO]]).into()], &mut challenger)
                .unwrap();
            pcs.verify(
                vec![
                    (
                        commitment,
                        vec![(domain, vec![(EF::TWO, values[0][0][0].clone())])],
                    )
                        .into(),
                ],
                &proof,
                &mut verifier,
            )
            .unwrap();
        }
    }

    #[test]
    fn terminal_height_overflow_is_recoverable() {
        let (mut pcs, _, _, mut challenger) = make_pcs_fixture();
        pcs.fri.log_final_poly_len = usize::MAX;
        let mut before = challenger.clone();
        let folding: TwoAdicFriFoldingForMmcs<F, ValMmcs> = TwoAdicFriFolding(PhantomData);
        let proof = prover::prove_fri(
            &folding,
            &pcs.fri,
            vec![vec![EF::ZERO; 4]],
            &mut challenger,
            2,
            &[],
            &pcs.mmcs,
            F::ZERO,
        );
        assert!(matches!(proof, Err(FriProverError::FinalHeightOverflow)));
        assert_eq!(
            challenger.sample_algebra_element::<EF>(),
            before.sample_algebra_element::<EF>()
        );
    }

    #[test]
    fn a_valid_opening_proof_verifies() {
        // Baseline: the mutation tests below start from a genuinely valid proof.
        let (pcs, claims, proof, mut challenger) = make_pcs_fixture();

        run_pcs_verify(&pcs, claims, &proof, &mut challenger)
            .expect("an untouched opening proof must verify");
    }

    #[test]
    fn a_perturbed_claimed_evaluation_is_rejected() {
        // Every claimed evaluation is absorbed before `alpha` is drawn.
        //
        // Moving one moves the seed of the low-degree test that follows.
        // The reduced opening the verifier rebuilds then misses the committed codeword.
        let (pcs, mut claims, proof, mut challenger) = make_pcs_fixture();
        claims[0].matrices[0].points[0].values[0] += EF::ONE;

        run_pcs_verify(&pcs, claims, &proof, &mut challenger)
            .expect_err("a perturbed claimed evaluation must be rejected");
    }

    #[test]
    fn a_claimed_evaluation_moved_between_matrices_is_rejected() {
        // Invariant: the transcript sees one step per opening, of that opening's width.
        //
        //     described:  [2, 3]
        //     supplied:   [1, 4]   -> a different seed and a different step sequence
        //
        // Both sides derive that description from their own inputs, so the two disagree.
        let (pcs, mut claims, proof, mut challenger) = make_pcs_fixture();
        let moved = claims[0].matrices[0].points[0].values.pop().unwrap();
        claims[0].matrices[1].points[0].values.push(moved);

        run_pcs_verify(&pcs, claims, &proof, &mut challenger)
            .expect_err("a reshaped set of claims must be rejected");
    }

    #[test]
    fn a_tampered_batch_grinding_witness_is_rejected() {
        // Invariant: the grind is binding, not decorative.
        //
        // The witness must satisfy the proof-of-work predicate at the difficulty
        // the run was described with, even though the proof was produced at it.
        let (pcs, claims, mut proof, mut challenger) = make_pcs_fixture();
        // Fixed invalid candidate for this transcript seed. Adding one to a valid
        // 1-bit witness can produce another valid witness.
        proof.batch_pow_witness = F::TWO;

        let err = run_pcs_verify(&pcs, claims, &proof, &mut challenger)
            .expect_err("a tampered batch grinding witness must be rejected");

        match err {
            FriError::InvalidPowWitness(PowPhase::Batch) => {}
            other => panic!("wrong error variant: {other:?}"),
        }
    }

    #[test]
    fn a_batch_grinding_witness_below_the_configured_difficulty_is_rejected() {
        // A verifier demanding more work than the prover did must reject, and must
        // name the batch phase rather than one of the two witnesses FRI also carries.
        let (mut pcs, claims, proof, mut challenger) = make_pcs_fixture();
        pcs.fri.batch_proof_of_work_bits = 20;

        let err = run_pcs_verify(&pcs, claims, &proof, &mut challenger)
            .expect_err("a batch grinding witness below the difficulty must be rejected");

        match err {
            FriError::InvalidPowWitness(PowPhase::Batch) => {}
            other => panic!("wrong error variant: {other:?}"),
        }
    }

    #[test]
    fn a_batch_difficulty_past_the_field_order_is_rejected() {
        // Invariant: a batching difficulty the field cannot sample is a rejection, not a panic.
        //
        // Fixture state: BabyBear, p = 15 * 2^27 + 1 < 2^31.
        //
        // Mutation: verify under a batching difficulty of 31 bits.
        // The batching grind runs before the low-degree test, so it is checked first.
        let (mut pcs, claims, proof, mut challenger) = make_pcs_fixture();
        pcs.fri.batch_proof_of_work_bits = 31;

        let err = run_pcs_verify(&pcs, claims, &proof, &mut challenger)
            .expect_err("a 31-bit batching difficulty must be rejected over BabyBear");

        match err {
            FriError::UnsupportedPowBits {
                phase: PowPhase::Batch,
                bits: 31,
            } => {}
            other => panic!("wrong error variant: {other:?}"),
        }
    }

    #[test]
    fn a_noncanonical_batch_grinding_witness_at_zero_difficulty_is_rejected() {
        // Invariant: at zero difficulty only a canonical-value check binds the witness.
        //
        //     bits = 0 -> check_witness returns true, the step is elided -> unbound
        //     bits > 0 -> absorbed, bits resampled                       -> grind binds
        let (pcs, claims, mut proof, mut challenger) = make_pcs_fixture_at(0);

        // The honest prover writes zero when it pays no work.
        assert_eq!(proof.batch_pow_witness, F::ZERO);
        proof.batch_pow_witness = F::ONE;

        let err = run_pcs_verify(&pcs, claims, &proof, &mut challenger)
            .expect_err("a rewritten batch grinding witness must be rejected");

        match err {
            FriError::NonCanonicalPowWitness {
                phase: PowPhase::Batch,
            } => {}
            other => panic!("wrong error variant: {other:?}"),
        }
    }

    /// `fold_row`'s arity-2 closed form must agree with the generic barycentric path.
    #[test]
    fn fold_row_arity_two_matches_lagrange_interpolation() {
        let mut rng = SmallRng::seed_from_u64(0);
        let folding = TwoAdicFriFolding::<(), ()>(PhantomData);

        for log_height in 0..6 {
            for index in 0..(1 << log_height) {
                let beta: EF = rng.random();
                let evals: [EF; 2] = [rng.random(), rng.random()];

                // The interpolation points the generic path would build for this row.
                let subgroup_start = F::two_adic_generator(log_height + 1)
                    .exp_u64(reverse_bits_len(index, log_height) as u64);
                let xs = [subgroup_start, -subgroup_start];
                let expected = lagrange_interpolate_at(&xs, &evals, beta);

                let folded = FriFoldingStrategy::<F, EF>::fold_row(
                    &folding,
                    index,
                    log_height,
                    1,
                    beta,
                    evals.into_iter(),
                );
                assert_eq!(folded, expected);
            }
        }
    }

    /// Catch incorrect input permutations, inverse twiddles, coset shifts or normalization.
    #[test]
    fn fold_row_matches_direct_interpolation() {
        fn check<Base: TwoAdicField, Ext: ExtensionField<Base>>()
        where
            StandardUniform: Distribution<Ext>,
        {
            let mut rng = SmallRng::seed_from_u64(3);
            let folding = TwoAdicFriFolding::<(), ()>(PhantomData);
            for log_arity in 1..=4 {
                let arity = 1 << log_arity;
                for log_height in 0..=Base::TWO_ADICITY - log_arity {
                    let height = 1usize << log_height;
                    let indices: Vec<_> = if log_height <= 5 {
                        (0..height).collect()
                    } else {
                        vec![0, 1, 2, height / 2, height - 1]
                    };
                    for index in indices {
                        let s = Base::two_adic_generator(log_height + log_arity)
                            .exp_u64(reverse_bits_len(index, log_height) as u64);
                        let root = Base::two_adic_generator(log_arity);
                        let xs: Vec<_> = (0..arity)
                            .map(|i| s * root.exp_u64(reverse_bits_len(i, log_arity) as u64))
                            .collect();
                        let evals: Vec<Ext> = (0..arity).map(|_| rng.random()).collect();
                        for beta in [Ext::ZERO, rng.random()]
                            .into_iter()
                            .chain(xs.iter().copied().map(Ext::from))
                        {
                            // Direct Lagrange basis, independent of the barycentric and FFT paths.
                            let expected: Ext = (0..arity)
                                .map(|i| {
                                    let mut numerator = Ext::ONE;
                                    let mut denominator = Base::ONE;
                                    for j in 0..arity {
                                        if i != j {
                                            numerator *= beta - xs[j];
                                            denominator *= xs[i] - xs[j];
                                        }
                                    }
                                    evals[i] * numerator * denominator.inverse()
                                })
                                .sum();
                            assert_eq!(
                                FriFoldingStrategy::<Base, Ext>::fold_row(
                                    &folding,
                                    index,
                                    log_height,
                                    log_arity,
                                    beta,
                                    evals.iter().copied(),
                                ),
                                expected,
                                "log_arity={log_arity}, log_height={log_height}, index={index}",
                            );
                        }
                    }
                }
            }
        }
        check::<F, EF>();
        check::<Goldilocks, BinomialExtensionField<Goldilocks, 2>>();
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn fold_row_rejects_missing_and_excess_evaluations() {
        let folding = TwoAdicFriFolding::<(), ()>(PhantomData);
        for log_arity in 1..=4 {
            let arity = 1 << log_arity;
            for len in (0..=arity + 2).filter(|&len| len != arity) {
                // Filter hides the exact size, so validation cannot rely on a size hint.
                let result = std::panic::catch_unwind(|| {
                    FriFoldingStrategy::<F, EF>::fold_row(
                        &folding,
                        0,
                        0,
                        log_arity,
                        EF::ZERO,
                        (0..len).filter(|_| true).map(|_| EF::ONE),
                    )
                });
                assert!(result.is_err(), "log_arity={log_arity}, len={len}");
            }
        }
    }

    /// `fold_matrix` folds row `i` of its input exactly as `fold_row` folds that row on its own,
    /// below, at and above the packing width, both for fields that take the packed path and for
    /// fields that keep the scalar one.
    #[test]
    fn fold_matrix_matches_fold_row() {
        fn check<Base: TwoAdicField, Ext: ExtensionField<Base>>()
        where
            StandardUniform: Distribution<Ext>,
        {
            let folding = TwoAdicFriFolding::<(), ()>(PhantomData);
            check_fold_against_fold_row::<Base, Ext>(0, |beta, log_arity, m| {
                FriFoldingStrategy::<Base, Ext>::fold_matrix(&folding, beta, log_arity, m)
            });
        }

        check::<F, EF>();
        check::<F, F>();
        check::<Goldilocks, BinomialExtensionField<Goldilocks, 2>>();
    }

    /// Check that `fold` folds each row of random matrices exactly as `fold_row` folds that
    /// row on its own, for arities 2 to 16 and heights from `2^min_log_height` up to eight
    /// packing widths.
    fn check_fold_against_fold_row<Base, Ext>(
        min_log_height: usize,
        fold: impl Fn(Ext, usize, RowMajorMatrixView<'_, Ext>) -> Vec<Ext>,
    ) where
        Base: TwoAdicField,
        Ext: ExtensionField<Base>,
        StandardUniform: Distribution<Ext>,
    {
        let mut rng = SmallRng::seed_from_u64(2);
        let folding = TwoAdicFriFolding::<(), ()>(PhantomData);
        let log_width = log2_strict_usize(Base::Packing::WIDTH);

        for log_arity in 1..=4 {
            for log_height in min_log_height..=log_width + 3 {
                let beta: Ext = rng.random();
                let m = RowMajorMatrix::<Ext>::rand(&mut rng, 1 << log_height, 1 << log_arity);

                let folded = fold(beta, log_arity, m.as_view());
                assert_eq!(folded.len(), m.height());

                for (index, &expected) in folded.iter().enumerate() {
                    let row = m.row(index).unwrap().into_iter();
                    let folded_row = FriFoldingStrategy::<Base, Ext>::fold_row(
                        &folding, index, log_height, log_arity, beta, row,
                    );
                    assert_eq!(folded_row, expected);
                }
            }
        }
    }

    /// The packed kernel on its own matches `fold_row`, including for fields that
    /// `fold_matrix` keeps on the scalar path.
    #[test]
    fn fold_matrix_packed_matches_fold_row() {
        fn check<Base: TwoAdicField, Ext: ExtensionField<Base>>()
        where
            StandardUniform: Distribution<Ext>,
        {
            let log_width = log2_strict_usize(Base::Packing::WIDTH);
            check_fold_against_fold_row::<Base, Ext>(log_width, |beta, log_arity, m| {
                fold_matrix_packed(beta, log_arity, &m)
            });
        }

        check::<F, EF>();
        check::<F, F>();
        check::<Goldilocks, BinomialExtensionField<Goldilocks, 2>>();
    }

    /// Packings of a width the packed kernel cannot split into bit-reversed lanes keep the
    /// scalar paths, as do width-1 packings, heights below one packing width and wide fields.
    #[test]
    fn packed_fold_gate() {
        assert!(use_packed_fold(4, 4, 31));
        assert!(use_packed_fold(8, 1 << 10, 32));

        assert!(!use_packed_fold(3, 4, 31));
        assert!(!use_packed_fold(3, 8, 31));
        assert!(!use_packed_fold(6, 8, 31));
        assert!(!use_packed_fold(1, 8, 31));
        assert!(!use_packed_fold(8, 4, 31));
        assert!(!use_packed_fold(4, 8, 64));
    }

    /// Run the per-matrix LDEs one after another, in input order.
    fn sequential_ldes(
        pcs: &MyPcs,
        inputs: &[(Domain, RowMajorMatrix<F>)],
    ) -> Vec<RowMajorMatrix<F>> {
        inputs
            .iter()
            .map(|(domain, evals)| {
                pcs.dft
                    .coset_lde_batch(
                        evals.clone(),
                        pcs.fri.log_blowup,
                        F::GENERATOR / domain.shift(),
                    )
                    .bit_reverse_rows()
                    .to_row_major_matrix()
            })
            .collect()
    }

    /// Concurrent LDEs must hand the committer the same matrices in the same order as a
    /// sequential pass.
    ///
    /// The commitment depends on that order for matrices of equal height, and openings
    /// address matrices by their input position.
    /// Heights are neither sorted nor distinct, so the largest-first schedule has to be undone.
    #[test]
    fn concurrent_ldes_match_sequential_reference_in_input_order() {
        let mut rng = SmallRng::seed_from_u64(7);
        let perm = Perm::new_from_rng_128(&mut rng);
        let hash = MyHash::new(perm.clone());
        let compress = MyCompress::new(perm);
        let val_mmcs = ValMmcs::new(hash.clone(), compress.clone(), 0);
        let challenge_mmcs = ChallengeMmcs::new(ValMmcs::new(hash, compress, 0));
        let fri_params = FriParameters {
            log_blowup: 2,
            log_final_poly_len: 0,
            max_log_arity: 1,
            num_queries: 2,
            batch_proof_of_work_bits: 0,
            commit_proof_of_work_bits: 0,
            query_proof_of_work_bits: 0,
            mmcs: challenge_mmcs,
        };
        let pcs = MyPcs::new(Radix2Dit::default(), val_mmcs, fri_params);

        // Repeated heights with distinct widths: a swap between equal-height matrices
        // changes the matrices handed to the committer.
        let inputs: Vec<_> = [(10, 5), (11, 4), (10, 8), (11, 7), (10, 4), (11, 6)]
            .into_iter()
            .map(|(log_height, width)| {
                let domain = <MyPcs as Pcs<EF, Challenger>>::natural_domain_for_degree(
                    &pcs,
                    1 << log_height,
                );
                (
                    domain,
                    RowMajorMatrix::<F>::rand_nonzero(&mut rng, 1 << log_height, width),
                )
            })
            .collect();
        let expected = sequential_ldes(&pcs, &inputs);

        let (commitment, data) =
            <MyPcs as Pcs<EF, Challenger>>::commit(&pcs, inputs.clone()).unwrap();
        let (expected_commitment, expected_data) =
            <MyPcs as UnivariateStarkPcs<EF, Challenger>>::commit_ldes(&pcs, expected.clone())
                .unwrap();
        assert_eq!(commitment, expected_commitment);
        assert_eq!(
            pcs.mmcs.get_matrices(&data),
            pcs.mmcs.get_matrices(&expected_data)
        );

        let quotient_ldes = <MyPcs as UnivariateStarkPcs<EF, Challenger>>::get_quotient_ldes(
            &pcs,
            inputs,
            expected.len(),
        )
        .unwrap();
        assert_eq!(quotient_ldes, expected);
    }
}
