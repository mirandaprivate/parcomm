//! A second product for port placements. A port may change segment and
//! address on every call. Intern only the resolved (slot, word) patterns,
//! never assume that the first call determines later calls.
use super::{control_tiles::Tiles, *};

const MIN_TERMS: usize = 1 << 14;
const SLOT_BITS: usize = 7;
const WORD_BITS: usize = 6;

pub(super) fn factor(cs: &Implicit, parent: &mut Factors) -> Result<()> {
    let p = &parent.placement;
    let s = p.split;
    debug_assert!(s.ports && s.w == 0);
    if p.count < MIN_TERMS {
        return Ok(());
    }
    let slots = p
        .groups
        .iter()
        .map(|g| g.value.index() as usize + 1)
        .max()
        .context("missing port groups")?;
    let slot_bits = SLOT_BITS.min(slots.max(2).next_power_of_two().ilog2() as usize);
    if 1 + s.word_bits + slot_bits > 64 {
        return Ok(());
    }
    let slot_mask = (1 << slot_bits) - 1;
    let row_bits = s.row_bits - s.r;
    let mut blocks: Vec<Vec<usize>> = vec![];
    let mut ids = HashMap::new();
    let mut remap = Vec::with_capacity(p.groups.len());
    // For fixed run and phase, step * rows is divisible by 2^r. Equal
    // high rows at this phase stay equal at every subsequent occurrence.
    for (index, g) in p.groups.iter().enumerate() {
        let row = (g.first_row + g.phase * g.rows) >> s.r;
        let slot = g.value.index() as usize;
        let key = (g.run, g.phase, row, slot >> slot_bits);
        let block = *ids.entry(key).or_insert_with(|| {
            blocks.push(vec![]);
            blocks.len() - 1
        });
        blocks[block].push(index);
        remap.push((block << slot_bits) | (slot & slot_mask));
    }
    // Avoid a large, mostly empty sumcheck table on irregular templates.
    let span = blocks.len() << slot_bits;
    if span > (1 << 22) || span > p.groups.len() * 16 {
        return Ok(());
    }
    let block_bits = span.max(4).next_power_of_two().ilog2() as usize - slot_bits;
    let mut child = Factors::new(s.word_bits, row_bits + block_bits, false);
    let split = Split {
        term_bits: slot_bits,
        w: WORD_BITS.min(s.word_bits),
        r: 0,
        ..child.placement.split
    };
    child.placement.split = split;
    let word_mask = (1 << split.w) - 1;
    let mut tiles = Tiles::default();
    let mut band = Vec::new();
    for (block, indices) in blocks.iter().enumerate() {
        let first = &p.groups[indices[0]];
        for i in (first.phase..cs.families[first.family].instances).step_by(first.step) {
            let row = (first.first_row + i * first.rows) >> s.r;
            for &index in indices {
                let g = &p.groups[index];
                let (segment, word) = resolve(cs, &cs.families[g.family], i, g.value);
                let low = (remap[index] & slot_mask) | ((word & word_mask) << slot_bits);
                let column = u64::from(segment) | ((word >> split.w) as u64) << 1;
                band.push(low as u64 | column << split.low());
            }
            tiles.flush(
                split,
                0,
                row as u128 | (block as u128) << row_bits,
                &mut band,
            );
            if tiles.terms() > p.count / 2 {
                return Ok(());
            }
        }
    }
    // Only now change the parent group coordinates. Unused slots contribute
    // zero to both sides of the parent product.
    tiles.attach(&mut child);
    eprintln!(
        "port_terms={} port_blocks={} port_patterns={} route_template_terms={} route_placements={}",
        p.count,
        blocks.len(),
        child.placement.group_count(),
        child.template.len(),
        child.placement.count
    );
    let mask = (1u128 << s.low()) - 1;
    for addr in &mut parent.template {
        let group = remap[(*addr >> s.low()) as usize];
        *addr = (*addr & mask) | (group as u128) << s.low();
    }
    for (g, id) in parent.placement.groups.iter_mut().zip(remap) {
        g.id = id;
    }
    parent.placement.span = span;
    parent.routes = Some(Box::new(child));
    Ok(())
}
