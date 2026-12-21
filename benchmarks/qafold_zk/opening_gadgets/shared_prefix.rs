//! Precompute products on the shared padding point, before any private routing.
use super::*;

pub(super) struct Prefixes {
    pub(super) unshifted: Vec<Extension>,
    choices: Vec<Vec<Control>>,
    one: Control,
}

impl<'a> Tensor<'a> {
    pub(super) fn table(&self, z: &[Extension], dim: usize) -> Prefixes {
        // With j=log2(column width), P[j][k] = product_{i<k}(1+z[j+i]).
        // Missing coordinates are zero. No division when a factor vanishes.
        let mut choices = Vec::with_capacity(dim + 1);
        let mut unshifted = Vec::new();
        for j in 0..=dim {
            let suffix: Vec<_> = z
                .iter()
                .skip(j)
                .cloned()
                .chain(std::iter::repeat_with(|| self.ext.zero()))
                .take(dim)
                .collect();
            let p = self.products(&suffix);
            choices.push(self.pack_point(&p));
            if j == 0 {
                unshifted = p;
            }
        }
        Prefixes {
            one: choices[0][0],
            unshifted,
            choices,
        }
    }

    pub(super) fn select_prefixes(&self, table: &Prefixes, width: Wire) -> Vec<Extension> {
        // Never index by a private dimension. A missing column has zero
        // shifted point, hence every prefix (including the empty one) is one.
        let mut out = vec![table.one; table.choices.len()];
        for (j, row) in table.choices.iter().enumerate() {
            let bit = self.bit(width, j);
            for (dst, &x) in out[1..].iter_mut().zip(&row[1..]) {
                *dst = self.select_packed(bit, x, *dst);
            }
        }
        out.into_iter().map(|x| self.unpack(x)).collect()
    }
}
