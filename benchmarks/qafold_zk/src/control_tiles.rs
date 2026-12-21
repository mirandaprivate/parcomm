//! A short family can contain a very large, internally repetitive control
//! circuit. Intern equal submatrices at the same split already used by the
//! local shift tensor. Only public wiring participates in this computation.
use super::*;

const MIN_TERMS: usize = 1 << 15;

// Entries within one band are sorted by high word (including the segment),
// then by the complete low address. Hashing only indexes the dictionary:
// equality of the entire sorted pattern determines whether an ID is reused.
#[derive(Default)]
pub(super) struct Tiles {
    ids: HashMap<Box<[u64]>, usize>,
    template: Vec<u128>,
    placements: Vec<u128>,
    pattern: Vec<u64>,
}

impl Tiles {
    pub(super) fn attach(self, target: &mut Factors) {
        target.placement.tile_groups = self.ids.len();
        target.placement.count += self.placements.len();
        target.placement.tiles = self.placements;
        target.template.extend(self.template);
    }

    pub(super) fn flush(&mut self, split: Split, base: usize, row: u128, band: &mut Vec<u64>) {
        let low = split.low();
        let mask = (1u64 << low) - 1;
        band.sort_unstable();
        for tile in band.chunk_by(|x, y| x >> low == y >> low) {
            self.pattern.clear();
            for &entry in tile {
                let value = entry & mask;
                // Two equal references at a gate cancel in characteristic two.
                if self.pattern.last() == Some(&value) {
                    self.pattern.pop();
                } else {
                    self.pattern.push(value);
                }
            }
            if self.pattern.is_empty() {
                continue;
            }
            let id = match self.ids.get(self.pattern.as_slice()) {
                Some(&id) => id,
                None => {
                    let id = base + self.ids.len();
                    self.ids.insert(self.pattern.as_slice().into(), id);
                    self.template.extend(
                        self.pattern
                            .iter()
                            .map(|&v| u128::from(v) | (id as u128) << low),
                    );
                    id
                }
            };
            let word = u128::from(tile[0] >> low);
            self.placements
                .push(word | row << (1 + split.word_bits - split.w) | (id as u128) << split.high());
        }
        band.clear();
    }

    pub(super) fn terms(&self) -> usize {
        self.template.len() + self.placements.len()
    }
}

pub(super) fn factor(flat: &mut Flat<'_>, local: &mut Factors) -> Result<()> {
    let s = local.placement.split;
    let col_bits = 1 + s.word_bits - s.w;
    // Only take the packed path if the full temporary sort key fits.
    if flat.count < MIN_TERMS || s.low() + col_bits > 64 {
        return Ok(());
    }
    let base = local.placement.groups.len();
    let mut tiles = Tiles::default();
    let mut band = Vec::new();
    let mut row_high = 0;
    let word_mask = (1u128 << s.word_bits) - 1;
    let low_prefix = (1u128 << (TERM_BITS + s.w)) - 1;
    let budget = flat.count / 2;
    flat.visit(&mut |address| {
        if tiles.terms() > budget {
            return Ok(());
        }
        let row = address >> (1 + TERM_BITS + s.word_bits);
        let high = row >> s.r;
        if high != row_high {
            tiles.flush(s, base, row_high, &mut band);
            row_high = high;
        }
        let word = (address >> (1 + TERM_BITS)) & word_mask;
        let low = ((address >> 1) & low_prefix) | (row & ((1 << s.r) - 1)) << (TERM_BITS + s.w);
        let column = (address & 1) | ((word >> s.w) << 1);
        band.push((low | (column << s.low())) as u64);
        Ok(())
    })?;
    tiles.flush(s, base, row_high, &mut band);
    if tiles.terms() <= budget {
        eprintln!(
            "control_terms={} control_tiles={} control_patterns={} control_template_terms={}",
            flat.count,
            tiles.placements.len(),
            tiles.ids.len(),
            tiles.template.len()
        );
        tiles.attach(local);
        flat.count = 0;
    }
    Ok(())
}
