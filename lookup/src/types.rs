//! Core data types for lookup arguments.

use alloc::string::String;
use alloc::vec::Vec;
use alloc::{format, vec};
use core::ops::Deref;

use num_bigint::BigUint;
use p3_air::symbolic::AirLayout;
use p3_air::{Air, SymbolicExpression};
use p3_field::{ExtensionField, Field};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::builder::{SymbolicExclusiveInteraction, SymbolicInteraction, SymbolicLocalInteraction};
use crate::protocol::LookupProtocol;
use crate::symbolic::InteractionSymbolicBuilder;

/// Whether a lookup is confined to one AIR or shared across AIRs on a named bus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    /// Intra-AIR lookup.
    ///
    /// - Gets a fresh bus offset under the batch's one challenge pair, shared with no other lookup.
    /// - So its terminal contribution cannot cancel against another lookup.
    /// - The cross-AIR terminal sum forces it to balance on its own.
    /// - Its query-side count still carries a per-row weight bound, folded into
    ///   the multiplicity height-bound check like any global lookup.
    Local,
    /// Cross-AIR lookup on a named bus.
    ///
    /// - Lookups sharing a bus name share one bus offset.
    /// - Senders and receivers cancel only in the cross-AIR terminal sum.
    Global(String),
}

/// A single lookup argument: element tuples, multiplicities, and one
/// auxiliary column in the permutation trace.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Lookup<F: Field> {
    /// Local or global (with bus name).
    pub kind: Kind,
    /// Element tuples. Each inner `Vec` is one `(key0, key1, ...)` tuple.
    pub elements: Vec<Vec<SymbolicExpression<F>>>,
    /// Signed multiplicity per element tuple. Same length as `elements`.
    pub multiplicities: Vec<SymbolicExpression<F>>,
    /// Static per-row upper bound on the magnitude of this lookup's count.
    ///
    /// - One term of the multiplicity height-bound soundness check `sum_i w_i * h_i < p`.
    /// - Carried straight from the emitting interaction (global or local).
    /// - Sound only if the AIR constrains the count to respect it on every row.
    /// - Typically `1` for a query and `0` for a table entry being provided.
    /// - For a local lookup, the sum of every tuple's own declared weight.
    pub count_weight: u32,
    /// Slot index for this lookup within the AIR.
    ///
    /// - Selects the challenge pair at offsets `2*column` and `2*column + 1`.
    /// - Owns fraction column `column + 1` of the permutation trace.
    /// - Column `0` of the permutation trace is the shared accumulator.
    pub column: usize,
    /// Optional per-row selector flags that make this column mutually exclusive.
    ///
    /// - Without flags, the column sums one fraction per tuple.
    /// - Without flags, the denominator is the product of every tuple term, so degrees add.
    /// - With flags, at most one fires per row and selects one branch.
    /// - With flags, the denominator degree is the per-branch maximum, not the sum.
    /// - With flags, there is exactly one flag per tuple.
    ///
    /// # Soundness
    ///
    /// - The flags must be boolean.
    /// - The flags must sum to at most one on every row.
    /// - The AIR must enforce both rules.
    /// - This field only carries the flags.
    pub flags: Option<Vec<SymbolicExpression<F>>>,
}

impl<F: Field> Lookup<F> {
    /// Number of denominator slots this lookup occupies per row.
    ///
    /// - An additive lookup pins one denominator per tuple.
    /// - An exclusive lookup multiplexes its branches into a single denominator.
    pub(crate) const fn num_denoms(&self) -> usize {
        if self.flags.is_some() {
            1
        } else {
            self.elements.len()
        }
    }
}

/// Panics unless every tuple in `elements` shares one payload width.
///
/// # Why this matters
///
/// The LogUp combiner folds each tuple with Horner's rule aligned to its own
/// length (see [`crate::Challenges`]'s injectivity note), so a shorter tuple
/// is implicitly left-zero-padded and can fingerprint identically to a
/// longer tuple encoding the same value: `[x]` collides with `[0, x]`. Every
/// tuple folded into one fraction column — whether by one AIR's own local
/// lookup, or by several independently-authored AIRs sharing a named bus —
/// must therefore agree on tuple width.
///
/// # Arguments
///
/// - `elements` — every tuple folded into one lookup argument.
/// - `context` — identifies the lookup in the panic message.
pub fn assert_uniform_tuple_width<F>(
    elements: &[Vec<SymbolicExpression<F>>],
    context: &str,
) -> usize {
    assert_uniform_widths(elements.iter().map(Vec::len), context)
}

/// The width check itself, over tuple widths rather than the tuples.
///
/// Taking widths lets a caller holding the tuples in several places check them in place.
fn assert_uniform_widths(widths: impl IntoIterator<Item = usize>, context: &str) -> usize {
    let mut widths = widths.into_iter();
    let Some(width) = widths.next() else {
        return 0;
    };
    for other in widths {
        assert_eq!(
            other, width,
            "{context}: tuple widths {width} and {other} differ; every tuple folded into one \
             lookup must share a payload width, or a shorter tuple can alias a longer one",
        );
    }
    width
}

/// All lookups for one AIR, with column indices assigned.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent, bound = "")]
pub struct Lookups<F: Field>(Vec<Lookup<F>>);

impl<F: Field> Lookups<F> {
    /// Extract lookups from an AIR by running symbolic evaluation.
    ///
    /// # Errors
    ///
    /// The same as building from raw interactions.
    pub fn from_air<EF, A>(air: &A) -> Result<Self, LookupError>
    where
        EF: ExtensionField<F>,
        A: Air<InteractionSymbolicBuilder<F, EF>>,
        F: Clone + Send + Sync,
    {
        let mut builder = InteractionSymbolicBuilder::<F, EF>::new(AirLayout::from_air(air));
        air.eval(&mut builder);
        Self::from_builder(&builder)
    }

    /// Extract lookups from a builder that already evaluated one AIR.
    ///
    /// # Errors
    ///
    /// The same as building from raw interactions.
    pub fn from_builder<EF>(
        builder: &InteractionSymbolicBuilder<F, EF>,
    ) -> Result<Self, LookupError>
    where
        EF: ExtensionField<F>,
        F: Clone + Send + Sync,
    {
        Self::from_interactions(
            builder.global_interactions(),
            builder.local_interactions(),
            builder.exclusive_interactions(),
        )
    }

    /// Build from raw symbolic interactions.
    ///
    /// Local interactions first, then global, then exclusive — matching the LogUp column order.
    ///
    /// # Errors
    ///
    /// Returns an error if two tuples of one local or exclusive interaction differ in width.
    /// Also rejects a local interaction whose total count weight exceeds `u32::MAX`.
    pub fn from_interactions(
        global: &[SymbolicInteraction<F>],
        local: &[SymbolicLocalInteraction<F>],
        exclusive: &[SymbolicExclusiveInteraction<F>],
    ) -> Result<Self, LookupError> {
        let mut lookups = Vec::with_capacity(local.len() + global.len() + exclusive.len());
        let mut col = 0;

        for i in local {
            let mut elements = Vec::with_capacity(i.tuples.len());
            let mut multiplicities = Vec::with_capacity(i.tuples.len());
            // Each tuple carries its own declared weight; the table (provided)
            // side uses `Count::provided`, so only query-side weight adds up here.
            let count_weight = i.tuples.iter().try_fold(0u32, |acc, (fields, count)| {
                let (expr, weight) = count.clone().into_parts();
                elements.push(fields.clone());
                multiplicities.push(expr);
                // An overflowing sum must fail, not clamp.
                //
                // A clamped bound is below the true per-row weight, so the height check would pass.
                acc.checked_add(weight)
                    .ok_or(LookupError::CountWeightOverflow { column: col })
            })?;
            lookups.push(Lookup {
                kind: Kind::Local,
                elements,
                multiplicities,
                count_weight,
                column: col,
                flags: None,
            });
            col += 1;
        }

        for i in global {
            lookups.push(Lookup {
                kind: Kind::Global(i.bus_name.clone()),
                elements: vec![i.fields.clone()],
                multiplicities: vec![i.count.clone()],
                // Preserve the emitting interaction's weight for the height-bound check.
                count_weight: i.count_weight,
                column: col,
                flags: None,
            });
            col += 1;
        }

        for i in exclusive {
            // One branch per mutually-exclusive case: a flag, a payload, a signed count.
            let flags = i.branches.iter().map(|b| b.flag.clone()).collect();
            let elements = i.branches.iter().map(|b| b.fields.clone()).collect();
            let multiplicities = i.branches.iter().map(|b| b.count.clone()).collect();

            // At most one branch fires per row.
            // So the per-row bound is the max over branches, not the sum.
            let count_weight = i.branches.iter().map(|b| b.count_weight).max().unwrap_or(0);

            lookups.push(Lookup {
                kind: Kind::Global(i.bus_name.clone()),
                elements,
                multiplicities,
                count_weight,
                column: col,
                flags: Some(flags),
            });
            col += 1;
        }

        // The tuples of one interaction share a fraction column and its challenge powers.
        // Their widths come from the AIR alone, so a mismatch is a statement error.
        let lookups = Self(lookups);
        lookups.check_tuple_widths()?;
        Ok(lookups)
    }

    /// Check that the tuples of each lookup share one payload width.
    ///
    /// The tuples of one lookup are folded under the same challenge powers.
    ///
    /// A shorter tuple is therefore a longer one left-padded with zeros:
    ///
    /// ```text
    ///     [x]  and  [0, x]   ->   the same fingerprint
    /// ```
    ///
    /// A global lookup carries one tuple, so only local and exclusive lookups can fail.
    ///
    /// # Errors
    ///
    /// Returns an error naming the first lookup whose tuples differ in width.
    pub fn check_tuple_widths(&self) -> Result<(), LookupError> {
        for lookup in &self.0 {
            // The first tuple sets the width every later tuple must match.
            let mut widths = lookup.elements.iter().map(Vec::len);
            let Some(expected) = widths.next() else {
                continue;
            };
            if let Some(actual) = widths.find(|&width| width != expected) {
                return Err(LookupError::TupleWidthMismatch {
                    column: lookup.column,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }

    /// Fold global lookups on the same bus into shared fraction columns.
    ///
    /// One folded column carries several interactions as a single rational sum:
    /// ```text
    ///     f_col[r] = sum_j  m_j[r] / (prefix_bus - combine(payload_j[r]))
    /// ```
    ///
    /// - All folded interactions sit on one bus.
    /// - So they share one challenge pair, and the per-row sum is well defined.
    /// - A folded column never exceeds the fraction-pin degree `max_degree`.
    /// - Its combined count weight must also fit in a `u32`.
    /// - Local lookups are grouped by their author already, so they pass through.
    ///
    /// # Soundness
    ///
    /// - Folding only moves a fraction from its own column into a shared one.
    /// - The per-bus rational sum, and every committed terminal, is unchanged.
    /// - So the cross-AIR balance and the per-bus separation still hold.
    /// - Both sides fold in emission order, so they agree on the layout.
    ///
    /// # Performance
    ///
    /// - Folding raises only the merged column's fraction-pin degree.
    /// - The cap holds that degree within the AIR's spare quotient budget.
    /// - Fewer columns then cost strictly less to commit and open.
    ///
    /// # Arguments
    ///
    /// - `gadget` — reports the exact fraction-pin degree of a candidate column.
    /// - `max_degree` — the largest degree that leaves the quotient cost unchanged.
    #[must_use]
    pub fn pack_same_bus<LG: LookupProtocol>(self, gadget: &LG, max_degree: usize) -> Self {
        self.pack_same_bus_with_degree(max_degree, |lookup| gadget.constraint_degree(lookup))
    }

    /// Like [`Self::pack_same_bus`], with a domain-aware fraction-pin degree bound.
    ///
    /// `constraint_degree` must upper-bound the merged lookup's fraction-pin degree
    /// in the same units as `max_degree`.
    ///
    /// # Panics
    ///
    /// When two tuples on one bus declare different payload widths.
    ///
    /// Both are combined under the same powers, so the shorter would alias the longer.
    #[must_use]
    pub fn pack_same_bus_with_degree(
        self,
        max_degree: usize,
        constraint_degree: impl Fn(&Lookup<F>) -> usize,
    ) -> Self {
        // Locals keep their leading columns, untouched.
        let mut packed: Vec<Lookup<F>> = Vec::with_capacity(self.0.len());
        // Globals bucket by bus name, in first-appearance order.
        let mut buses: Vec<(String, Vec<Lookup<F>>)> = Vec::new();

        // Every tuple on a bus must share a width, exclusive branches included.
        //
        // The sweep runs before the sort below.
        //
        // That sort sends an exclusive lookup down a route nothing else looks at.
        assert_bus_widths(self.0.iter());

        // Sort each lookup: locals straight through, globals into their bus bucket.
        for lookup in self.0 {
            // Exclusive lookups already occupy one column under a distinct denominator algebra.
            // Folding them as additive tuples would change their meaning.
            // So pass them through untouched.
            if lookup.flags.is_some() {
                packed.push(lookup);
                continue;
            }
            match &lookup.kind {
                Kind::Local => packed.push(lookup),
                Kind::Global(name) => match buses.iter_mut().find(|(n, _)| n == name) {
                    // Bus already seen: append to its bucket.
                    Some((_, members)) => members.push(lookup),
                    None => {
                        // First sighting of this bus: clone the name, then open a bucket.
                        let bus = name.clone();
                        buses.push((bus, vec![lookup]));
                    }
                },
            }
        }

        // Fill columns greedily within each bus.
        // Seal a column when the next interaction would exceed its degree or weight limit.
        for (_name, members) in buses {
            let mut current: Option<Lookup<F>> = None;
            for member in members {
                match current.take() {
                    // A lone interaction always fits: its degree is the unpacked degree.
                    None => current = Some(member),
                    Some(mut cur) => {
                        // Trial-merge: append the candidate's tuples to the open column.
                        let pivot = cur.elements.len();
                        cur.elements.extend(member.elements.iter().cloned());
                        cur.multiplicities
                            .extend(member.multiplicities.iter().cloned());

                        // A merged weight must be exact. If it does not fit,
                        // seal the current column just as for excess degree.
                        if let Some(weight) = cur.count_weight.checked_add(member.count_weight)
                            && constraint_degree(&cur) <= max_degree
                        {
                            cur.count_weight = weight;
                            current = Some(cur);
                        } else {
                            // Over budget: undo the trial, seal the column, start a new one.
                            cur.elements.truncate(pivot);
                            cur.multiplicities.truncate(pivot);
                            packed.push(cur);
                            current = Some(member);
                        }
                    }
                }
            }
            // Flush the last open column for this bus.
            if let Some(cur) = current {
                packed.push(cur);
            }
        }

        // Slot i owns fraction column i + 1, so indices must stay contiguous.
        for (i, lookup) in packed.iter_mut().enumerate() {
            lookup.column = i;
        }

        Self(packed)
    }

    /// Sum of this AIR's lookup weights.
    ///
    /// Forms the `w_i` term in the height-bound check `sum_i w_i * h_i < p`.
    #[must_use]
    pub fn total_count_weight(&self) -> u64 {
        self.0.iter().map(|l| u64::from(l.count_weight)).sum()
    }
}

/// Widths of every tuple on each bus, grouped by bus name.
///
/// Exclusive branches are included, since each is one tuple folded on that bus.
fn bus_widths<'a, F: Field + 'a>(
    lookups: impl Iterator<Item = &'a Lookup<F>>,
) -> Vec<(&'a str, Vec<usize>)> {
    let mut buses: Vec<(&str, Vec<usize>)> = Vec::new();
    for lookup in lookups {
        let Kind::Global(name) = &lookup.kind else {
            continue;
        };
        let widths = lookup.elements.iter().map(Vec::len);
        match buses.iter_mut().find(|(seen, _)| *seen == name.as_str()) {
            Some((_, found)) => found.extend(widths),
            None => buses.push((name.as_str(), widths.collect())),
        }
    }
    buses
}

/// Panics unless every tuple on each bus shares a payload width.
fn assert_bus_widths<'a, F: Field + 'a>(lookups: impl Iterator<Item = &'a Lookup<F>>) {
    for (name, widths) in bus_widths(lookups) {
        assert_uniform_widths(widths, &format!("bus \"{name}\""));
    }
}

/// Enforce one payload width per bus, across every AIR sharing it.
///
/// # Why this exists
///
/// Payload elements are folded under successive powers of one challenge.
///
/// A shorter tuple is therefore a longer one left-padded with zeros:
///
/// ```text
///     [x]  and  [0, x]   ->   the same fingerprint
/// ```
///
/// A bus balances in the cross-AIR sum, so two tuples alias without ever sharing a column.
///
/// One AIR cannot see that, which is why the check takes every AIR at once.
///
/// # Returns
///
/// The widest global payload, or zero when no AIR declares a global lookup.
///
/// That is not yet the width a challenge table is built from.
///
/// A table sizes itself over local lookups too, and reserves a power for the bus offset.
///
/// So it starts from one rather than zero.
///
/// # Errors
///
/// When two tuples on one bus declare different widths.
pub fn check_bus_widths<F: Field>(lookups: &[Lookups<F>]) -> Result<usize, LookupError> {
    let mut buses: Vec<(&str, usize)> = Vec::new();
    let mut widest = 0;

    for air in lookups {
        for (name, widths) in bus_widths(air.iter()) {
            for width in widths {
                widest = widest.max(width);
                match buses.iter().find(|(seen, _)| *seen == name) {
                    Some(&(_, expected)) if expected != width => {
                        return Err(LookupError::BusWidthMismatch {
                            bus: String::from(name),
                            expected,
                            actual: width,
                        });
                    }
                    Some(_) => {}
                    None => buses.push((name, width)),
                }
            }
        }
    }

    Ok(widest)
}

/// Enforce the LogUp multiplicity height-bound `sum_i w_i * h_i < p`.
///
/// # Why this exists
///
/// - LogUp proves a multiset identity over a base field of characteristic `p`.
/// - A provided entry's multiplicity equals how many queries hit it.
/// - Counted honestly, that multiplicity never exceeds `sum_i w_i * h_i`.
/// - This holds only because each AIR constrains every query count to its weight.
/// - Holding the sum below `p` rules out any multiplicity wrapping modulo `p`.
/// - A wrap would let a prover forge multiplicities and break soundness.
/// - Only public weights and heights are read, so both parties agree on the result.
///
/// # Arguments
///
/// - `lookups` — one lookup set per AIR.
/// - `heights` — one trace height per AIR, aligned with `lookups`.
///
/// # Panics
///
/// - When the two slices have different lengths, which is an orchestration bug.
///
/// # Errors
///
/// - When the weighted sum reaches the field characteristic.
pub fn check_multiplicity_height_bound<F: Field>(
    lookups: &[Lookups<F>],
    heights: &[usize],
) -> Result<(), LookupError> {
    assert_eq!(
        lookups.len(),
        heights.len(),
        "lookups and heights must be aligned per AIR"
    );

    // Accumulate `sum_i w_i * h_i` exactly via `BigUint`, since this sum
    // feeds the soundness comparison below and must stay exact for every
    // supported field, including large ones like BN254 (`p ~ 2^254`).
    let weighted_height_sum = lookups
        .iter()
        .zip(heights)
        .fold(BigUint::ZERO, |acc, (air, &h)| {
            acc + BigUint::from(air.total_count_weight()) * BigUint::from(h)
        });

    // Compare against the exact characteristic `p`, valid for any prime size.
    if weighted_height_sum >= F::PrimeSubfield::order() {
        return Err(LookupError::MultiplicityHeightBoundExceeded {
            weighted_height_sum,
            field_bits: F::PrimeSubfield::bits(),
        });
    }
    Ok(())
}

impl<F: Field> Deref for Lookups<F> {
    type Target = [Lookup<F>];

    fn deref(&self) -> &[Lookup<F>] {
        &self.0
    }
}

impl<F: Field> AsRef<[Lookup<F>]> for Lookups<F> {
    fn as_ref(&self) -> &[Lookup<F>] {
        &self.0
    }
}

/// Single committed scalar summarising one AIR's lookup contribution.
///
/// # Semantics
///
/// - Holds the row-wise sum of every lookup's rational contribution.
/// - Committed once per AIR that declares at least one lookup.
/// - Absent (no commitment) when the AIR declares no lookup.
///
/// # Verification
///
/// - The verifier sums the present terminals across every AIR in a batch.
/// - A non-zero total signals an unbalanced lookup somewhere in the proof.
#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LookupTerminal<F>(pub F);

/// Lookup verification error.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LookupError {
    /// One local declaration exceeds the representable per-row count bound.
    #[error("lookup weight overflow in column {column}")]
    CountWeightOverflow {
        /// Index of the local lookup.
        column: usize,
    },
    /// Two tuples on one bus declare different payload widths.
    ///
    /// - Payload elements are folded under successive powers of one challenge.
    /// - A shorter tuple is then a longer one left-padded with zeros.
    /// - So `[x]` and `[0, x]` share a fingerprint, and the bus balances against an entry
    ///   that was never provided.
    #[error("bus {bus}: tuple widths {expected} and {actual} differ")]
    BusWidthMismatch {
        /// Name of the bus carrying both widths.
        bus: String,
        /// Width seen first on this bus.
        expected: usize,
        /// Width that disagrees with it.
        actual: usize,
    },
    /// Two tuples of one lookup declaration have different payload widths.
    ///
    /// - The tuples of one lookup are folded under the same challenge powers.
    /// - A shorter tuple is then a longer one left-padded with zeros.
    /// - So `[x]` and `[0, x]` share a fingerprint.
    #[error("lookup in slot {column}: tuple widths {expected} and {actual} differ")]
    TupleWidthMismatch {
        /// Slot of the lookup within its AIR.
        column: usize,
        /// Width of the lookup's first tuple.
        expected: usize,
        /// Width of the first tuple that disagrees with it.
        actual: usize,
    },
    /// Cross-AIR sum of committed lookup terminals is non-zero.
    ///
    /// - Any imbalance makes the sum non-zero with overwhelming probability.
    /// - The collapsed terminal names no bus on its own.
    /// - Debug builds pinpoint the bus, tuple, and row via the prover's replay.
    #[error("cross-AIR lookup terminal sum is non-zero")]
    TerminalSumNonZero,
    /// The auxiliary lookup commitment is present when no AIR declares a lookup, or absent when one does.
    ///
    /// - The commitment must be present exactly when some AIR declares a lookup.
    #[error("lookup commitment presence does not match lookup configuration")]
    CommitmentMismatch,
    /// An AIR's committed terminal presence disagrees with whether it declares a lookup.
    ///
    /// - An AIR with at least one lookup commits exactly one terminal.
    /// - An AIR with no lookup commits none.
    #[error(
        "air {air}: lookup terminal presence mismatch: expected_present={expected_present}, got_present={got_present}"
    )]
    TerminalPresenceMismatch {
        air: usize,
        expected_present: bool,
        got_present: bool,
    },
    /// The auxiliary local and next openings of an AIR have different lengths.
    #[error("air {air}: permutation local/next length mismatch")]
    PermutationLengthMismatch { air: usize },
    /// The auxiliary opening width of an AIR does not match the expected width.
    #[error("air {air}: permutation width mismatch: expected {expected}")]
    PermutationWidthMismatch { air: usize, expected: usize },
    /// The LogUp multiplicity height-bound `sum_i w_i * h_i < p` is violated.
    ///
    /// - A table-entry multiplicity could then wrap modulo the field characteristic.
    /// - A prover could exploit that wrap to forge multiplicities and break soundness.
    #[error(
        "LogUp multiplicity height-bound exceeded: weighted height sum {weighted_height_sum} reaches the ~2^{field_bits} field characteristic"
    )]
    MultiplicityHeightBoundExceeded {
        weighted_height_sum: BigUint,
        field_bits: usize,
    },
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use p3_air::symbolic::{BaseEntry, SymbolicVariable};
    use p3_baby_bear::BabyBear;
    use p3_field::{PrimeCharacteristicRing, PrimeField32};

    use super::*;
    use crate::builder::{SymbolicExclusiveBranch, SymbolicExclusiveInteraction};
    use crate::count::Count;
    use crate::logup::LogUpGadget;

    type F = BabyBear;

    /// Build one AIR's lookups from a list of global interaction weights.
    ///
    /// Field contents are irrelevant to the weight accounting, so they stay empty.
    fn global_lookups(weights: &[u32]) -> Lookups<F> {
        let global: Vec<SymbolicInteraction<F>> = weights
            .iter()
            .map(|&count_weight| SymbolicInteraction {
                bus_name: String::from("bus"),
                fields: vec![],
                count: SymbolicExpression::from(F::ONE),
                count_weight,
            })
            .collect();
        Lookups::from_interactions(&global, &[], &[]).unwrap()
    }

    /// One global interaction carrying a single degree-1 main-column payload.
    fn global_payload(bus: &str, weight: u32) -> SymbolicInteraction<F> {
        // A main-column payload has degree 1.
        // So a lone tuple pins at degree 2, and a fold of g tuples pins at degree g + 1.
        let col = SymbolicVariable::<F>::new(BaseEntry::Main { offset: 0 }, 0);
        SymbolicInteraction {
            bus_name: String::from(bus),
            fields: vec![SymbolicExpression::from(col)],
            count: SymbolicExpression::from(F::ONE),
            count_weight: weight,
        }
    }

    /// Unpacked lookups for several payload interactions on one bus.
    fn same_bus(bus: &str, count: usize) -> Lookups<F> {
        // Each interaction is identical; only their count drives the packing tests.
        let global: Vec<SymbolicInteraction<F>> =
            (0..count).map(|_| global_payload(bus, 1)).collect();
        Lookups::from_interactions(&global, &[], &[]).unwrap()
    }

    /// Column indices must stay `0..len` for the fraction-column mapping to hold.
    fn assert_contiguous_columns(lookups: &Lookups<F>) {
        // Slot at position i must own column i, with no gaps.
        for (i, l) in lookups.iter().enumerate() {
            assert_eq!(l.column, i, "columns must be contiguous after packing");
        }
    }

    #[test]
    fn assert_uniform_tuple_width_accepts_equal_widths() {
        let elements: Vec<Vec<SymbolicExpression<F>>> = vec![
            vec![
                SymbolicExpression::from(F::ONE),
                SymbolicExpression::from(F::TWO),
            ],
            vec![
                SymbolicExpression::from(F::ZERO),
                SymbolicExpression::from(F::ONE),
            ],
        ];
        assert_eq!(assert_uniform_tuple_width(&elements, "ctx"), 2);
    }

    #[test]
    #[should_panic = "tuple widths"]
    fn assert_uniform_tuple_width_rejects_mixed_widths() {
        // `[x]` and `[0, x]` would fingerprint identically once combined with beta,
        // so mixing widths on one lookup must be rejected outright.
        let elements: Vec<Vec<SymbolicExpression<F>>> = vec![
            vec![SymbolicExpression::from(F::ONE)],
            vec![
                SymbolicExpression::from(F::ZERO),
                SymbolicExpression::from(F::ONE),
            ],
        ];
        assert_uniform_tuple_width(&elements, "ctx");
    }

    #[test]
    fn from_interactions_rejects_local_tuple_width_mismatch() {
        // Fixture state: one local interaction in slot 0 with two tuples.
        //
        //     query   [1]      width 1
        //     table   [0, 1]   width 2
        //
        // Invariant: [x] would alias [0, x] in the combiner, so the widths must agree.
        let local: Vec<SymbolicLocalInteraction<F>> = vec![SymbolicLocalInteraction {
            tuples: vec![
                (
                    vec![SymbolicExpression::from(F::ONE)],
                    Count::bounded(SymbolicExpression::from(F::ONE), 1),
                ),
                (
                    vec![
                        SymbolicExpression::from(F::ZERO),
                        SymbolicExpression::from(F::ONE),
                    ],
                    Count::provided(SymbolicExpression::from(F::ONE)),
                ),
            ],
        }];
        let result = Lookups::from_interactions(&[], &local, &[]);
        let Err(LookupError::TupleWidthMismatch {
            column,
            expected,
            actual,
        }) = result
        else {
            panic!("expected a tuple width mismatch, got {result:?}");
        };
        assert_eq!((column, expected, actual), (0, 1, 2));
    }

    #[test]
    fn from_interactions_names_the_slot_of_the_mismatched_lookup() {
        // Fixture state: slot 0 is a uniform local lookup, slot 1 a global one.
        // Slot 2 is an exclusive group whose branches have widths 3 and 1.
        //
        //     slot 0   local       [1], [1]
        //     slot 1   global      [x]
        //     slot 2   exclusive   [x, x, x], [x]
        //
        // Invariant: the error names slot 2 and the widths in branch order.
        let uniform = vec![SymbolicLocalInteraction {
            tuples: vec![
                (
                    vec![SymbolicExpression::from(F::ONE)],
                    Count::bounded(SymbolicExpression::from(F::ONE), 1),
                ),
                (
                    vec![SymbolicExpression::from(F::ONE)],
                    Count::provided(SymbolicExpression::from(F::ONE)),
                ),
            ],
        }];
        let global = vec![global_of_width("a", 1)];
        let exclusive = vec![exclusive_group("a", &[3, 1])];

        let result = Lookups::from_interactions(&global, &uniform, &exclusive);
        let Err(LookupError::TupleWidthMismatch {
            column,
            expected,
            actual,
        }) = result
        else {
            panic!("expected a tuple width mismatch, got {result:?}");
        };
        assert_eq!((column, expected, actual), (2, 3, 1));
    }

    #[test]
    fn from_interactions_sums_local_weight_and_carries_global_weight() {
        // Layout: one local lookup (query weight 1, table weight 0), then a
        // global query (weight 1) and a global table entry (weight 0).
        // Local interactions are emitted first, matching the LogUp column order.
        let global: Vec<SymbolicInteraction<F>> = vec![
            SymbolicInteraction {
                bus_name: String::from("bus"),
                fields: vec![],
                count: SymbolicExpression::from(F::ONE),
                count_weight: 1,
            },
            SymbolicInteraction {
                bus_name: String::from("bus"),
                fields: vec![],
                count: SymbolicExpression::from(F::ONE),
                count_weight: 0,
            },
        ];
        let local: Vec<SymbolicLocalInteraction<F>> = vec![SymbolicLocalInteraction {
            tuples: vec![
                (vec![], Count::bounded(SymbolicExpression::from(F::ONE), 1)),
                (vec![], Count::provided(SymbolicExpression::from(F::ONE))),
            ],
        }];

        let lookups = Lookups::from_interactions(&global, &local, &[]).unwrap();

        //     index 0: local        → weight 1 (query side only, table side is provided)
        //     index 1: global query → weight 1
        //     index 2: global table → weight 0
        assert_eq!(lookups[0].count_weight, 1);
        assert_eq!(lookups[1].count_weight, 1);
        assert_eq!(lookups[2].count_weight, 0);

        // The local query and the global query both contribute to this AIR's weight.
        assert_eq!(lookups.total_count_weight(), 2);
    }

    #[test]
    fn total_count_weight_sums_every_lookup() {
        // Three queries and one table entry → weight 3.
        let lookups = global_lookups(&[1, 0, 1, 1]);
        assert_eq!(lookups.total_count_weight(), 3);
    }

    #[test]
    fn height_bound_accepts_sum_below_characteristic() {
        // Two AIRs, one query each, heights 2^20 → sum 2^21, far below the ~2^31 order.
        let lookups = [global_lookups(&[1]), global_lookups(&[1])];
        assert!(check_multiplicity_height_bound(&lookups, &[1 << 20, 1 << 20]).is_ok());

        // Zero-weight AIRs never trip the bound, whatever their height.
        let tables = [global_lookups(&[0]), global_lookups(&[0])];
        assert!(check_multiplicity_height_bound(&tables, &[1 << 30, 1 << 30]).is_ok());
    }

    #[test]
    fn height_bound_rejects_sum_reaching_characteristic() {
        // BabyBear order ~2.01e9 (~2^30.9).
        // Two AIRs, one query each, heights 2^30 → sum 2^31 > order → wrap risk.
        //
        //     weighted sum: 2^30 + 2^30 = 2^31 = 2147483648
        //     BabyBear p  :              ~2013265921
        //     2^31 >= p → reject
        let lookups = [global_lookups(&[1]), global_lookups(&[1])];
        let err = check_multiplicity_height_bound(&lookups, &[1 << 30, 1 << 30]).unwrap_err();

        match err {
            LookupError::MultiplicityHeightBoundExceeded {
                weighted_height_sum,
                field_bits,
            } => {
                assert_eq!(weighted_height_sum, BigUint::from(1u128 << 31));
                assert_eq!(
                    field_bits,
                    <F as PrimeCharacteristicRing>::PrimeSubfield::bits()
                );
            }
            other => panic!("wrong error variant: {other:?}"),
        }
    }

    #[test]
    fn height_bound_threshold_is_the_characteristic_exactly() {
        // Pin the `>= p` boundary: rejection starts exactly at the characteristic.
        // Raw row counts (not powers of two) let the sum land on p and p - 1 precisely.
        let p = F::ORDER_U32 as usize;
        let lookups = [global_lookups(&[1]), global_lookups(&[1])];

        //     sum == p     → reject: a multiplicity of p is indistinguishable from 0
        assert!(check_multiplicity_height_bound(&lookups, &[p - 1, 1]).is_err());

        //     sum == p - 1 → accept: still the largest representable honest count
        assert!(check_multiplicity_height_bound(&lookups, &[p - 2, 1]).is_ok());
    }

    #[test]
    #[should_panic = "aligned per AIR"]
    fn height_bound_panics_on_length_mismatch() {
        // One AIR of lookups but two heights is an orchestration bug, not bad input.
        let lookups = [global_lookups(&[1])];
        let _ = check_multiplicity_height_bound(&lookups, &[1, 2]);
    }

    #[test]
    fn pack_merges_same_bus_within_budget() {
        // Four width-1 interactions, budget 3.
        // A fold of g tuples pins at degree g + 1.
        // So g = 2 fits (degree 3) but g = 3 does not (degree 4).
        // Greedy packs two per column: ceil(4 / 2) = 2 columns.
        let packed = same_bus("a", 4).pack_same_bus(&LogUpGadget, 3);

        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].elements.len(), 2);
        assert_eq!(packed[1].elements.len(), 2);
        assert_contiguous_columns(&packed);
    }

    #[test]
    fn pack_seals_a_column_before_its_weight_overflows() {
        // Invariant: packing keeps every tuple and the exact per-row count bound.
        //
        // Fixture state: degree four admits all three tuples on one bus.
        // The first two fill a u32 exactly, so the third must start a new column.
        let global = [u32::MAX - 1, 1, 1].map(|weight| global_payload("a", weight));
        let unpacked = Lookups::from_interactions(&global, &[], &[]).unwrap();
        let packed = unpacked.pack_same_bus(&LogUpGadget, 4);

        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].count_weight, u32::MAX);
        assert_eq!(packed[0].elements.len(), 2);
        assert_eq!(packed[0].multiplicities.len(), 2);
        assert_eq!(packed[1].count_weight, 1);
        assert_eq!(packed[1].elements.len(), 1);
        assert_eq!(packed[1].multiplicities.len(), 1);
        assert_eq!(packed.total_count_weight(), u64::from(u32::MAX) + 1);
        assert_contiguous_columns(&packed);
    }

    #[test]
    fn pack_minimal_budget_leaves_every_interaction_alone() {
        // Budget 2 admits only a lone tuple (degree 2).
        // So no two interactions ever share a column.
        let packed = same_bus("a", 4).pack_same_bus(&LogUpGadget, 2);

        assert_eq!(packed.len(), 4);
        assert!(packed.iter().all(|l| l.elements.len() == 1));
        assert_contiguous_columns(&packed);
    }

    // One exclusive group on `bus`, with one branch per supplied payload width.
    fn exclusive_group(bus: &str, widths: &[usize]) -> SymbolicExclusiveInteraction<F> {
        let col = SymbolicVariable::<F>::new(BaseEntry::Main { offset: 0 }, 0);
        SymbolicExclusiveInteraction {
            bus_name: String::from(bus),
            branches: widths
                .iter()
                .map(|&width| SymbolicExclusiveBranch {
                    flag: SymbolicExpression::from(F::ONE),
                    count: SymbolicExpression::from(F::ONE),
                    fields: vec![SymbolicExpression::from(col); width],
                    count_weight: 1,
                })
                .collect(),
        }
    }

    // One global payload interaction on `bus`, with the given tuple width.
    fn global_of_width(bus: &str, width: usize) -> SymbolicInteraction<F> {
        let col = SymbolicVariable::<F>::new(BaseEntry::Main { offset: 0 }, 0);
        SymbolicInteraction {
            bus_name: String::from(bus),
            fields: vec![SymbolicExpression::from(col); width],
            count: SymbolicExpression::from(F::ONE),
            count_weight: 1,
        }
    }

    #[test]
    #[should_panic = "tuple widths"]
    fn pack_refuses_a_wide_exclusive_branch_beside_a_narrow_global() {
        // Invariant: the width sweep sees exclusive branches too.
        //
        // An exclusive lookup takes its own route, which a per-bus sweep never reaches.
        //
        // Fixture state: bus `a` carries a width-1 global and a width-2 exclusive branch.
        let global = vec![global_of_width("a", 1)];
        let exclusive = vec![exclusive_group("a", &[2])];
        let _ = Lookups::from_interactions(&global, &[], &exclusive)
            .unwrap()
            .pack_same_bus(&LogUpGadget, 16);
    }

    #[test]
    fn from_interactions_rejects_two_widths_inside_one_exclusive_group() {
        // Invariant: branches of one group are tuples on the same bus, so they share a width.
        //
        // Fixture state: one group in slot 0 whose branches are width 1 and width 2.
        let exclusive = vec![exclusive_group("a", &[1, 2])];
        let result = Lookups::from_interactions(&[], &[], &exclusive);
        let Err(LookupError::TupleWidthMismatch {
            column,
            expected,
            actual,
        }) = result
        else {
            panic!("expected a tuple width mismatch, got {result:?}");
        };
        assert_eq!((column, expected, actual), (0, 1, 2));
    }

    #[test]
    fn the_cross_air_check_sees_what_one_air_cannot() {
        // Invariant: a bus spans AIRs, so two tuples alias without sharing a column.
        //
        // Each AIR below is uniform on its own, and packing each one panics at nothing.
        //
        // Fixture state: AIR 0 sends width 1 on bus `a`, AIR 1 sends width 2 on bus `a`.
        let air0 = Lookups::from_interactions(&[global_of_width("a", 1)], &[], &[])
            .unwrap()
            .pack_same_bus(&LogUpGadget, 16);
        let air1 = Lookups::from_interactions(&[global_of_width("a", 2)], &[], &[])
            .unwrap()
            .pack_same_bus(&LogUpGadget, 16);

        assert!(matches!(
            check_bus_widths(&[air0, air1]),
            Err(LookupError::BusWidthMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ));

        // Two buses at different widths are fine, since a bus only balances against itself.
        let air0 = Lookups::from_interactions(&[global_of_width("a", 1)], &[], &[])
            .unwrap()
            .pack_same_bus(&LogUpGadget, 16);
        let air1 = Lookups::from_interactions(&[global_of_width("b", 3)], &[], &[])
            .unwrap()
            .pack_same_bus(&LogUpGadget, 16);

        // The widest payload is what a challenge table is built from.
        assert!(matches!(check_bus_widths(&[air0, air1]), Ok(3)));
    }

    #[test]
    fn the_cross_air_check_covers_unpacked_and_exclusive_lookups() {
        // Invariant: the check reads the lookups as they are, packed or not.
        //
        // Fixture state: one AIR never packed, one exclusive branch of another width.
        let loose = Lookups::from_interactions(&[global_of_width("a", 1)], &[], &[]).unwrap();
        let wide = Lookups::from_interactions(&[], &[], &[exclusive_group("a", &[2])]).unwrap();

        assert!(matches!(
            check_bus_widths(&[loose, wide]),
            Err(LookupError::BusWidthMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ));
    }

    #[test]
    #[should_panic = "tuple widths"]
    fn pack_refuses_two_tuple_widths_on_one_bus() {
        // Invariant: every tuple folded into one fraction column shares a payload width.
        //
        // Two widths on one bus let a short tuple alias a long one:
        //
        //     [x]  and  [0, x]   ->   the same fingerprint
        //
        // The bus then balances against an entry that was never provided.
        //
        // Before this check the rule was documented, and enforced only on the local path.
        //
        // Fixture state: one bus, one width-1 payload and one width-2 payload.
        let col = SymbolicVariable::<F>::new(BaseEntry::Main { offset: 0 }, 0);
        let wide = SymbolicInteraction {
            bus_name: String::from("a"),
            fields: vec![SymbolicExpression::from(col), SymbolicExpression::from(col)],
            count: SymbolicExpression::from(F::ONE),
            count_weight: 1,
        };
        let global = vec![global_payload("a", 1), wide];
        let _ = Lookups::from_interactions(&global, &[], &[])
            .unwrap()
            .pack_same_bus(&LogUpGadget, 16);
    }

    #[test]
    fn pack_never_merges_across_buses() {
        // Two buses, generous budget.
        // A column may fold one bus, never two.
        let global: Vec<SymbolicInteraction<F>> = vec![
            global_payload("a", 1),
            global_payload("b", 1),
            global_payload("a", 1),
            global_payload("b", 1),
        ];
        let packed = Lookups::from_interactions(&global, &[], &[])
            .unwrap()
            .pack_same_bus(&LogUpGadget, 16);

        // Each bus collapses to one column.
        // The two buses never share a column.
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].kind, Kind::Global(String::from("a")));
        assert_eq!(packed[1].kind, Kind::Global(String::from("b")));
        assert_eq!(packed[0].elements.len(), 2);
        assert_eq!(packed[1].elements.len(), 2);
    }

    #[test]
    fn pack_keeps_locals_leading_and_untouched() {
        // One local, then three same-bus globals, budget 3.
        // The local keeps column 0.
        // The three globals fold into two columns: two tuples, then one.
        let local = vec![SymbolicLocalInteraction {
            tuples: vec![(vec![], Count::bounded(SymbolicExpression::from(F::ONE), 1))],
        }];
        let global = vec![
            global_payload("a", 1),
            global_payload("a", 1),
            global_payload("a", 1),
        ];
        let packed = Lookups::from_interactions(&global, &local, &[])
            .unwrap()
            .pack_same_bus(&LogUpGadget, 3);

        assert_eq!(packed.len(), 3);
        assert_eq!(packed[0].kind, Kind::Local);
        assert_eq!(packed[0].elements.len(), 1);
        assert_eq!(packed[1].elements.len(), 2);
        assert_eq!(packed[2].elements.len(), 1);
        assert_contiguous_columns(&packed);
    }

    #[test]
    fn pack_preserves_total_count_weight() {
        // Folding adds the per-interaction weights.
        // So the AIR's height-bound term stays invariant.
        let global: Vec<SymbolicInteraction<F>> = [1, 0, 1, 1]
            .iter()
            .map(|&w| global_payload("a", w))
            .collect();
        let unpacked = Lookups::from_interactions(&global, &[], &[]).unwrap();
        let before = unpacked.total_count_weight();

        let packed = unpacked.pack_same_bus(&LogUpGadget, 5);
        assert_eq!(packed.total_count_weight(), before);
        assert_eq!(before, 3);
    }

    #[test]
    fn pack_sweep_preserves_invariants() {
        // Sweep interaction count against degree budget.
        // A width-1 column holds at most (budget - 1) tuples.
        // So the packed column count is exactly ceil(n / (budget - 1)).
        for n in 1..=16usize {
            for budget in 2..=8usize {
                let packed = same_bus("a", n).pack_same_bus(&LogUpGadget, budget);

                // Column count matches the closed form.
                let per_column = budget - 1;
                let expected_columns = n.div_ceil(per_column);
                assert_eq!(
                    packed.len(),
                    expected_columns,
                    "n={n} budget={budget}: column count"
                );

                // Folding moves tuples between columns but never drops one.
                let total_tuples: usize = packed.iter().map(|l| l.elements.len()).sum();
                assert_eq!(total_tuples, n, "n={n} budget={budget}: tuples conserved");

                // No packed column exceeds the degree budget.
                for l in packed.iter() {
                    assert!(
                        LogUpGadget.constraint_degree(l) <= budget,
                        "n={n} budget={budget}: degree within budget"
                    );
                }
                assert_contiguous_columns(&packed);
            }
        }
    }

    #[test]
    fn lookups_serde_round_trip() {
        // A representative LogUp set: one local lookup followed by two same-bus globals.
        let local = vec![SymbolicLocalInteraction {
            tuples: vec![(
                vec![SymbolicExpression::from(SymbolicVariable::<F>::new(
                    BaseEntry::Main { offset: 0 },
                    0,
                ))],
                Count::bounded(SymbolicExpression::from(F::ONE), 1),
            )],
        }];
        let global = vec![global_payload("bus", 1), global_payload("bus", 0)];
        let lookups = Lookups::from_interactions(&global, &local, &[]).unwrap();

        let json = serde_json::to_string(&lookups).unwrap();
        let decoded: Lookups<F> = serde_json::from_str(&json).unwrap();

        // Structural equality: the decoded set re-serializes identically.
        assert_eq!(serde_json::to_string(&decoded).unwrap(), json);

        // Spot-check the decoded fields against the original.
        assert_eq!(decoded.len(), lookups.len());
        assert_eq!(decoded.total_count_weight(), lookups.total_count_weight());
        for (a, b) in decoded.iter().zip(lookups.iter()) {
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.column, b.column);
            assert_eq!(a.count_weight, b.count_weight);
        }
    }

    #[test]
    fn lookup_terminal_serde_round_trip() {
        let terminal = LookupTerminal(F::new(123));
        let json = serde_json::to_string(&terminal).unwrap();
        let decoded: LookupTerminal<F> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.0, terminal.0);
    }
}
