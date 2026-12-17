// A partition is a contiguous power-of-two range of leaves. Keep only
// its top layers and drop its node buffer before moving to the next range.
// No packed field element or digest is reserialized as a synthetic leaf.
fn build_cap<P: PackedField<Scalar = F>>(
    data: FieldSlice<'_, P>,
    log_leaf_size: usize,
    cut: usize,
) -> Cap {
    use binius_hash::{CompressionFunction, HashSuite};

    let depth = data.log_len() - log_leaf_size;
    assert!(cut <= depth);
    let split = depth.saturating_sub(18).clamp(6, 11).min(cut);
    let part_log = data.log_len() - split;
    let kept = cut - split;
    let pieces: Vec<_> = (0..1usize << split)
        .into_par_iter()
        .map(|part| {
            let (_, tree) = Tree::new().commit_field_buffer(data.chunk(part_log, part), log_leaf_size);
            let mut top = Vec::with_capacity((2 << kept) - 1);
            for level in 0..=kept {
                top.extend_from_slice(tree.layer(level).unwrap());
            }
            top
        })
        .collect();
    // Merge the saved layers in global breadth-first order. All new
    // parents use exactly the compression function of the selected suite.
    let mut nodes = vec![ProverDigest::<F, Tree>::default(); (2 << cut) - 1];
    for level in 0..=kept {
        let width = 1 << level;
        let base = (width << split) - 1;
        for (part, piece) in pieces.iter().enumerate() {
            let start = base + part * width;
            nodes[start..start + width].copy_from_slice(&piece[width - 1..2 * width - 1]);
        }
    }
    let hash = <OuterHashSuite as HashSuite>::Compression::default();
    for i in (0..(1 << split) - 1).rev() {
        nodes[i] = hash.compress([nodes[2 * i + 1], nodes[2 * i + 2]]);
    }
    Cap { log: cut, nodes: nodes.into_boxed_slice() }
}
