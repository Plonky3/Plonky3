use p3_baby_bear::{
    BabyBear as F, Poseidon2BabyBear, default_babybear_poseidon2_16, default_babybear_poseidon2_32,
};
use p3_commit::{BatchOpeningRef, Mmcs};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::{Dimensions, Matrix};
use p3_merkle_tree::{MerkleTreeHidingMmcs, MerkleTreeMmcs};
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use rand::SeedableRng;
use rand::rngs::StdRng;

type Packing = <F as Field>::Packing;
type Hash = PaddingFreeSponge<Poseidon2BabyBear<16>, 16, 8, 8>;
type Quad = TruncatedPermutation<Poseidon2BabyBear<32>, 4, 8, 32>;
type Hiding = MerkleTreeHidingMmcs<Packing, Packing, Hash, Quad, StdRng, 4, 8, 4>;

fn matrices(shape: &[(usize, usize)]) -> (Vec<Dimensions>, Vec<RowMajorMatrix<F>>) {
    let inputs: Vec<_> = shape
        .iter()
        .enumerate()
        .map(|(i, &(height, width))| {
            let base = 1_000_003 * (i + 1);
            let values = (0..height * width)
                .map(|j| F::from_usize(base + 37 * (j / width) + j % width))
                .collect();
            RowMajorMatrix::new(values, width)
        })
        .collect();
    (inputs.iter().map(Matrix::dimensions).collect(), inputs)
}

fn digest(words: [u32; 8]) -> [F; 8] {
    words.map(F::from_u32)
}

const RAGGED_ROOT: [u32; 8] = [
    1295386013, 146281031, 1962448073, 834459398, 1422367004, 26161367, 1553286489, 623551253,
];
const TIED_ROOT: [u32; 8] = [
    251267095, 1115344625, 404293552, 851751590, 770167418, 1266807734, 590944709, 1148541374,
];

const EXPECTED: [[u32; 8]; 6] = [
    [
        281497788, 464221386, 1395737078, 1101954259, 966997245, 1315211634, 1673265103, 1256687207,
    ],
    [
        978212633, 1734622308, 469981081, 878422365, 2002336262, 1165276889, 192424353, 1059614058,
    ],
    [0; 8],
    [
        741033014, 689720445, 1562977818, 282731606, 521190238, 242445777, 239319938, 1106023773,
    ],
    [0; 8],
    [0; 8],
];

/// Two binary bridges precede the quad step. Padding occupies fixed slots in the proof.
#[test]
fn ragged_quad_bridges() {
    let (dims, inputs) = matrices(&[(7, 5), (4, 9), (2, 2), (1, 1)]);
    let hash = Hash::new(default_babybear_poseidon2_16());
    let compress = Quad::new(default_babybear_poseidon2_32());
    let mmcs = MerkleTreeMmcs::<Packing, Packing, _, _, 4, 8>::new(hash, compress, 0);
    let (cap, data) = mmcs.commit(inputs);
    assert_eq!(mmcs.proof_arity_schedule(&dims).unwrap(), [2, 2, 4]);
    assert_eq!(cap.roots(), [digest(RAGGED_ROOT)]);

    let queries = [6, 0, 3, 0, 6];
    let (rows, proof) = mmcs.open_multi_batch(&queries, &data);
    assert_eq!(proof.sibling_hashes, EXPECTED.map(digest));
    mmcs.verify_batch_pruned(&cap, &dims, &queries, &rows, &proof)
        .unwrap();
    let paths = mmcs
        .restore_and_recompute_paths(&dims, &queries, &rows, &proof)
        .unwrap();
    assert_eq!(paths.len(), queries.len());
    for (i, &leaf) in queries.iter().enumerate() {
        let single = mmcs.open_batch(leaf, &data);
        assert_eq!(paths[i].leaf_index, leaf);
        assert_eq!(rows[i], single.opened_values);
        assert_eq!(paths[i].siblings, single.opening_proof);
        let opening = BatchOpeningRef::new(&rows[i], &paths[i].siblings);
        mmcs.verify_batch(&cap, &dims, leaf, opening).unwrap();
    }
}

fn check_binary_cap(shape: &[(usize, usize)], depth: usize) {
    let (dims, inputs) = matrices(shape);
    let perm = default_babybear_poseidon2_16();
    let hash = Hash::new(perm.clone());
    let compress = TruncatedPermutation::<_, 2, 8, 16>::new(perm);
    let mmcs = MerkleTreeMmcs::<Packing, Packing, _, _, 2, 8>::new(hash, compress, depth);
    let (cap, data) = mmcs.commit(inputs);
    let levels = mmcs.proof_arity_schedule(&dims).unwrap().len();
    assert_eq!(cap.num_roots(), 8 >> levels);

    // A height-four injection can keep the cap one level above the leaves.
    let mixed_leaf_cut = depth == 3 && shape.iter().any(|&(h, _)| h == 4);
    assert!(levels == 3 - depth || (mixed_leaf_cut && levels == 1));
    if depth == 0 {
        assert_eq!(cap.roots(), [digest(TIED_ROOT)]);
    }

    // Sibling counts for zero, one, two and three levels below the cap.
    for (queries, counts) in [
        (&[][..], [0; 4]),
        (&[5], [0, 1, 2, 3]),
        (&[7, 0, 4, 0, 7], [0, 3, 4, 4]),
        (&[0, 1, 2, 3, 4, 5, 6, 7], [0; 4]),
    ] {
        let (rows, proof) = mmcs.open_multi_batch(queries, &data);
        assert_eq!(proof.sibling_hashes.len(), counts[levels]);
        mmcs.verify_multi_batch(&cap, &dims, queries, &rows, &proof)
            .unwrap();
        let paths = mmcs
            .restore_and_recompute_paths(&dims, queries, &rows, &proof)
            .unwrap();
        assert_eq!(paths.len(), queries.len());
        for (i, &leaf) in queries.iter().enumerate() {
            let single = mmcs.open_batch(leaf, &data);
            assert_eq!(paths[i].leaf_index, leaf);
            assert_eq!(paths[i].siblings, single.opening_proof);
            assert_eq!(rows[i], single.opened_values);
        }
    }
}

/// Each tie group must be hashed in input order, even when the cap cuts the path short.
#[test]
fn stable_height_ties_and_leaf_cap() {
    for depth in 0..=3 {
        check_binary_cap(&[(4, 1), (8, 3), (4, 6), (8, 9)], depth);
    }
    // With no shorter matrices to inject, the cap lands on the leaves.
    check_binary_cap(&[(8, 3), (8, 9)], 3);
}

/// Rows of unequal width keep their own salts when a query repeats.
#[test]
fn salted_wide_rows() {
    let (dims, inputs) = matrices(&[(16, 1), (8, 2), (8, 7), (16, 4)]);
    let hash = Hash::new(default_babybear_poseidon2_16());
    let compress = Quad::new(default_babybear_poseidon2_32());
    let mmcs = Hiding::new(hash, compress, 1, StdRng::seed_from_u64(7));
    let (cap, data) = mmcs.commit(inputs);
    assert_eq!(cap.num_roots(), 4);
    let queries = [3, 2, 13, 3];
    let (rows, proof) = mmcs.open_multi_batch(&queries, &data);
    mmcs.verify_multi_batch(&cap, &dims, &queries, &rows, &proof)
        .unwrap();
    for (i, &leaf) in queries.iter().enumerate() {
        let single = mmcs.open_batch(leaf, &data);
        assert_eq!(rows[i], single.opened_values);
        assert_eq!(proof.0[i], single.opening_proof.0);
        mmcs.verify_batch(&cap, &dims, leaf, (&single).into())
            .unwrap();
    }
}
