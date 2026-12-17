//! Fold aligned bucket addresses into a few 4-bit windows and a shared suffix.
//! Both the padded end K and every dyadic area are constrained layout wires.
use super::*;

// At window boundaries k, hold monomials for (K >> k) and its predecessor.
// The predecessor wraps within the remaining high bits when K >> k is zero.
// That wrapped value is never selected when K >> k = 0.
type Suffixes = Vec<[Control; 2]>;

pub(super) struct OffsetPlan {
    span: usize,
    tails: [Suffixes; 2],
}

impl Tensor<'_> {
    pub(super) fn offset_plan(
        &self,
        slots: usize,
        end: Wire,
        fold: &[Extension],
        z: &[Extension],
    ) -> Option<OffsetPlan> {
        assert!(slots.is_power_of_two());
        assert_eq!(fold.len(), z.len());
        assert_eq!(WINDOW, 4);

        // A tile of area S = 2^ell starts on an S boundary. All later
        // tiles have area <= S. In a single row strip the four column
        // widths halve at least twice and the fourth can equal the third.
        // Any suffix with areas <= S sums to <= 2*S, including ties.
        // Hence 0 < K - offset <= 8 * slots * S for a present tile.
        let t = slots.ilog2() as usize + 3;
        let span = (t + WINDOW - 1).div_ceil(WINDOW);
        if fold.len().div_ceil(WINDOW) <= span + 1 {
            return None;
        }
        let tails = [fold, z].map(|point| self.suffixes(point, end, span));
        Some(OffsetPlan { span, tails })
    }

    fn suffixes(&self, point: &[Extension], end: Wire, span: usize) -> Suffixes {
        // Recurse down from the empty product, even at K = 2^logical_log.
        // No inversions, so zero coordinates and zero suffixes are allowed.
        let mut current = self.ext.one();
        let mut previous = self.ext.one();
        let mut tails = Vec::new();
        for i in (span * WINDOW..point.len()).rev() {
            let bit = self.bit(end, i);
            let x = &point[i];
            let (with, pred_with) = if i + 1 == point.len() {
                (x.clone(), x.clone())
            } else {
                (self.ext.mul(&current, x), self.ext.mul(&previous, x))
            };
            previous = self.select(bit, &current, &pred_with);
            current = self.select(bit, &with, &current);
            if i % WINDOW == 0 {
                let pair = self.pack_point(&[current.clone(), previous.clone()]);
                tails.push([pair[0], pair[1]]);
            }
        }
        tails.reverse();
        tails
    }

    pub(super) fn offset_pair(
        &self,
        plan: &OffsetPlan,
        tile: &Bucket,
        tables: [&[Vec<Control>]; 2],
    ) -> [Extension; 2] {
        let b = self.builder;
        let n = tables[0].len();
        let m = plan.span;
        let zero = b.add_constant_64(0);
        let changed = b.bxor(tile.offset, tile.end);
        let mut present = b.icmp_ne(tile.area, zero);
        // g = floor(ell/4) is private. keep tests idx < g+m, boundary
        // tests idx == g+m. If the area is zero all flags are zero.
        let flags: Vec<_> = (m..n)
            .map(|idx| {
                let threshold = 1u64 << ((idx - m + 1) * WINDOW);
                let keep = b.icmp_uge(tile.area, b.add_constant_64(threshold));
                let boundary = b.bxor(present, keep);
                present = keep;
                let borrow = self.bit(changed, idx * WINDOW);
                (keep, boundary, borrow)
            })
            .collect();
        std::array::from_fn(|which| {
            let one = tables[which][0][0];
            let mut suffix = one;
            let mut acc = Vec::with_capacity(m);
            for (idx, table) in tables[which].iter().enumerate() {
                let x = self.window_choice(tile.offset, idx, table);
                if idx < m {
                    acc.push(x);
                    continue;
                }
                let (keep, boundary, borrow) = flags[idx - m];
                // The windows below g all evaluate to one by alignment.
                // Among retained windows of a given index mod m, at most
                // one can differ from one. XOR the differences from one.
                let delta = [b.bxor(x[0], one[0]), b.bxor(x[1], one[1])];
                let update = self.select_packed(keep, delta, [zero; 2]);
                for (dst, add) in acc[idx % m].iter_mut().zip(update) {
                    *dst = b.bxor(*dst, add);
                }

                // At k = 4(g+m) we have k >= ell+t. The high address
                // therefore equals K >> k or (K >> k) - 1. Their parity
                // differs, so a single XOR bit uniquely picks the suffix.
                let [same, prev] = plan.tails[which][idx - m];
                let tail = self.select_packed(borrow, prev, same);
                suffix = self.select_packed(boundary, tail, suffix);
            }
            acc.into_iter().fold(self.unpack(suffix), |product, x| {
                self.ext.mul(&product, &self.unpack(x))
            })
        })
    }
}
