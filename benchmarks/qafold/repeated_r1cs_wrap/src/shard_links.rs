//! The same hidden pair can be read by more than one control shard.
//! Link consecutive occurrences in a chain with a fresh power per edge.
//! Prefix powers are reserved for the digest and operation ports.
use crate::control_shards::Shard;
use anyhow::{Result, ensure};
use binius_field::{FieldOps, Ghash128b as F, arch::OptimalPackedB128 as Packed};
use binius_math::FieldBuffer;
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct Route {
    // (local packed position, global exponent)
    terms: Vec<(u32, u32)>,
}

pub(crate) fn route(
    shards: &[Shard],
    hidden: usize,
    prefix: usize,
    ids: Option<&[u32]>,
) -> Result<Vec<Arc<Route>>> {
    routes(
        shards.iter().map(|s| s.pairs.as_slice()),
        hidden.div_ceil(2),
        prefix / 2,
        ids,
    )
}

fn routes<'a>(
    maps: impl Iterator<Item = &'a [usize]>,
    pairs: usize,
    prefix: usize,
    ids: Option<&[u32]>,
) -> Result<Vec<Arc<Route>>> {
    ensure!(pairs >= prefix, "prefix exceeds control trace");
    let mut last = vec![None::<(usize, u32)>; pairs];
    // All logical selectors have distinct powers, even if they read
    // the same pair. Edges between shards start *after* that full range.
    let mut next = u32::try_from(ids.map_or(prefix, |p| p.len()))?;
    let mut out: Vec<Route> = vec![];
    for (shard, map) in maps.enumerate() {
        out.push(Route::default());
        for (local, &global) in map.iter().enumerate() {
            ensure!(global < pairs, "control index out of range");
            let local = u32::try_from(local)?;
            if let Some((prior, offset)) = last[global].replace((shard, local)) {
                ensure!(prior < shard, "duplicate control pair inside shard");
                out[prior].terms.push((offset, next));
                out[shard].terms.push((local, next));
                next = next
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("binding degree exceeds 32 bits"))?;
            } else if ids.is_none() && global < prefix {
                out[shard].terms.push((local, global as u32));
            }
        }
    }
    ensure!(
        last[..prefix].iter().all(Option::is_some),
        "missing public or chip port"
    );
    if let Some(ids) = ids {
        ensure!(ids.starts_with(&[0, 1]), "incorrect digest routing");
        // Apply the transpose of the binary gather to the projection.
        // Bind one occurrence of each source. The edge chain already
        // binds its other occurrences, so the last one suffices here.
        let mut used = 0;
        for (exponent, &source) in ids.iter().enumerate() {
            let source = source as usize;
            ensure!(source < prefix && source <= used, "invalid source pair");
            used = used.max(source + 1);
            let (shard, local) = last[source].unwrap();
            out[shard].terms.push((local, exponent as u32));
        }
        ensure!(used == prefix, "unused source pair");
    }
    Ok(out.into_iter().map(Arc::new).collect())
}

/// Split x^exponent into two small power tables, and eq(point,index)
/// into two short tensor factors. No full-size verifier vector is needed.
fn powers<E: FieldOps>(x: &E, n: usize) -> Vec<E> {
    std::iter::successors(Some(E::one()), |v| Some(v.clone() * x))
        .take(n)
        .collect()
}
fn eq<E: FieldOps>(point: &[E]) -> Vec<E> {
    let mut values = vec![E::one()];
    for coord in point {
        for i in 0..values.len() {
            let high = values[i].clone() * coord;
            values[i] = values[i].clone() - &high;
            values.push(high);
        }
    }
    values
}
impl Route {
    fn coefficients<'a, E: FieldOps + 'a>(
        &'a self,
        x: &E,
    ) -> impl Iterator<Item = (usize, E)> + 'a {
        let n = self
            .terms
            .iter()
            .map(|&(_, e)| e as usize + 1)
            .max()
            .unwrap_or(1);
        let width = 1usize << (n.next_power_of_two().ilog2() / 2);
        let lo = powers(x, width + 1);
        let hi = powers(&lo[width], n.div_ceil(width));
        self.terms.iter().map(move |&(local, exp)| {
            let e = exp as usize;
            (local as usize, lo[e % width].clone() * &hi[e / width])
        })
    }
    pub fn weights(&self, log_len: usize, x: F) -> FieldBuffer<Packed> {
        let mut out = FieldBuffer::<Packed>::zeros(log_len);
        for (index, coef) in self.coefficients(&x) {
            out.set(index, out.get(index) + coef);
        }
        out
    }
    pub fn evaluate<E: FieldOps>(&self, point: &[E], x: &E) -> E {
        let (a, b) = point.split_at(point.len() / 2);
        let lo = eq(a);
        let hi = eq(b);
        let mut value = E::zero();
        for (index, coef) in self.coefficients(x) {
            value += coef * &lo[index % lo.len()] * &hi[index / lo.len()];
        }
        value
    }

    /// The augmented gather has two digest pairs, then 128 single-use
    /// auxiliary sources, then the operation ports. Shard edges share the
    /// digest's alpha^2 coefficient, continuing its powers at z^2.
    fn projected_coefficients<'a, E: FieldOps + 'a>(
        &'a self,
        z: &E,
        alpha: &E,
        logical_pairs: usize,
    ) -> impl Iterator<Item = (usize, E)> + 'a {
        const DIGEST: usize = 2;
        const PORTS: usize = DIGEST + 128;
        assert!(logical_pairs >= PORTS, "missing auxiliary projection pairs");
        let exponent = move |e: usize| match e {
            0..DIGEST => e,
            _ if e < logical_pairs => e - DIGEST,
            _ => e - logical_pairs + DIGEST,
        };
        let n = self
            .terms
            .iter()
            .map(|&(_, e)| exponent(e as usize) + 1)
            .max()
            .unwrap_or(1);
        let width = 1usize << (n.next_power_of_two().ilog2() / 2);
        let lo = powers(z, width + 1);
        // Absorb each scale into a short high table. One multiplication
        // per occurrence then suffices, even for nonconsecutive reads.
        let hi: Vec<_> = powers(&lo[width], n.div_ceil(width))
            .into_iter()
            .map(|base| {
                let port = base.clone() * alpha;
                let link = port.clone() * alpha;
                let aux = base + &port;
                (link, aux, port)
            })
            .collect();
        self.terms.iter().map(move |&(local, raw)| {
            let e = raw as usize;
            let power = exponent(e);
            let (link, aux, port) = &hi[power / width];
            let scale = match e {
                0..DIGEST => link,
                DIGEST..PORTS => aux,
                _ if e < logical_pairs => port,
                _ => link,
            };
            (local as usize, lo[power % width].clone() * scale)
        })
    }

    pub(crate) fn projected_weights(
        &self,
        log_len: usize,
        z: F,
        alpha: F,
        logical_pairs: usize,
    ) -> FieldBuffer<Packed> {
        let mut out = FieldBuffer::<Packed>::zeros(log_len);
        for (index, coef) in self.projected_coefficients(&z, &alpha, logical_pairs) {
            out.set(index, out.get(index) + coef);
        }
        out
    }

    pub(crate) fn projected_evaluate<E: FieldOps>(
        &self,
        point: &[E],
        z: &E,
        alpha: &E,
        logical_pairs: usize,
    ) -> E {
        let (low, high) = point.split_at(point.len() / 2);
        let lo = eq(low);
        let hi = eq(high);
        let mut value = E::zero();
        for (index, coef) in self.projected_coefficients(z, alpha, logical_pairs) {
            value += coef * &lo[index % lo.len()] * &hi[index / lo.len()];
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binius_field::Field;

    #[test]
    fn projected_gather_separates_auxiliary_ports_digest_and_shard_edges() -> Result<()> {
        let mut ids: Vec<u32> = (0..130).collect();
        ids.extend([130, 131, 130, 132, 130]);
        // Port 130 and internal pair 133 each form a three-shard chain.
        let first: Vec<usize> = (0..=130).chain([133]).collect();
        let maps: [&[usize]; 3] = [&first, &[130, 131, 133], &[130, 132, 133]];
        let routed = routes(maps.into_iter(), 134, 133, Some(&ids))?;
        for (z, alpha) in [
            (F::new(271), F::new(37)),
            (F::new(271), F::ZERO),
            (F::new(271), F::ONE),
            (F::ZERO, F::new(37)),
        ] {
            let link = |e: u64| alpha * alpha * z.pow([e]);
            let port = |e: u64| alpha * z.pow([e]);
            let mut expected = [vec![F::ZERO; 256], vec![F::ZERO; 8], vec![F::ZERO; 4]];
            expected[0][0] = link(0);
            expected[0][1] = link(1);
            for i in 0..128 {
                expected[0][2 + i] = (F::ONE + alpha) * z.pow([i as u64]);
            }
            expected[0][130] = link(2);
            expected[0][131] = link(3);
            expected[1][0] = link(2) + link(4);
            expected[1][1] = port(129);
            expected[1][2] = link(3) + link(5);
            expected[2][0] = link(4) + port(128) + port(130) + port(132);
            expected[2][1] = port(131);
            expected[2][2] = link(5);
            for (route, mut dense) in routed.iter().zip(expected) {
                let log_len = dense.len().ilog2() as usize;
                let weights = route.projected_weights(log_len, z, alpha, ids.len());
                assert_eq!(weights.iter_scalars().collect::<Vec<_>>(), dense);
                let point: Vec<_> = (0..log_len).map(|i| F::new(53 + 29 * i as u128)).collect();
                for &coord in &point {
                    dense = dense
                        .chunks_exact(2)
                        .map(|v| v[0] + coord * (v[1] - v[0]))
                        .collect();
                }
                assert_eq!(
                    dense,
                    [route.projected_evaluate(&point, &z, &alpha, ids.len())]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn transpose_adds_each_read_and_keeps_edge_powers_disjoint() -> Result<()> {
        let maps: [&[usize]; 2] = [&[0, 1, 2], &[2, 3]];
        let ids = [0, 1, 2, 2, 3, 2];
        let routed = routes(maps.into_iter(), 4, 4, Some(&ids))?;
        let x = F::new(271);
        let first = routed[0].weights(2, x);
        let second = routed[1].weights(2, x);
        assert_eq!(first.get(2), x.pow([6]));
        assert_eq!(
            first.get(2) + second.get(0),
            x.pow([2]) + x.pow([3]) + x.pow([5])
        );
        assert_eq!(second.get(1), x.pow([4]));
        for bad in [
            &[1, 0, 2, 3][..],
            &[0, 1, 3, 2],
            &[0, 1, 2],
            &[0, 1, 2, 3, 4],
        ] {
            assert!(routes(maps.into_iter(), 4, 4, Some(bad)).is_err());
        }
        Ok(())
    }

    #[test]
    fn chains_bind_internal_pairs_and_digest_once() -> Result<()> {
        let maps: [&[usize]; 3] = [&[0, 1, 4], &[0, 2, 4], &[1, 3, 4]];
        let r = routes(maps.into_iter(), 5, 4, None)?;
        let x = F::new(337);
        let mut sums = [F::ZERO; 5];
        for (route, map) in r.iter().zip(maps) {
            let mut values = route.weights(3, x).iter_scalars().collect::<Vec<_>>();
            for (index, &g) in map.iter().enumerate() {
                assert_ne!(values[index], F::ZERO);
                sums[g] += values[index];
            }
            let point = [F::new(53), F::new(29), F::new(11)];
            for coord in point {
                values = values
                    .chunks_exact(2)
                    .map(|v| v[0] + coord * (v[1] - v[0]))
                    .collect();
            }
            assert_eq!(values, [route.evaluate(&point, &x)]);
        }
        assert_eq!(sums, [F::ONE, x, x * x, x * x * x, F::ZERO]);
        assert!(routes(maps.into_iter().take(2), 5, 4, None).is_err());
        Ok(())
    }
}
