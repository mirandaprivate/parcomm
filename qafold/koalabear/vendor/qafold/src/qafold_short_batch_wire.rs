//! Lossless transport compression; authentication still uses the original verifier.
use super::*;
use std::collections::BTreeMap;

const LIMIT: usize = 256 * 1024 * 1024;

pub(super) fn compact<B: ShortBaseField>(wire: &[u8]) -> Result<Vec<u8>, Error> {
    if wire.len() > LIMIT { return Err(Error::EncodingError); }
    let mut reader = ByteReader::new(wire);
    if reader.take(8)? != b"QAFOLDB1" { return Err(Error::EncodingError); }
    let blocks = reader.read_len()?;
    let mut output = b"QAFOLDB2".to_vec();
    write_len(&mut output, blocks)?;
    let mut seen = BTreeMap::<[u8; 32], usize>::new();
    let mut ranges = Vec::<(usize, usize)>::new();
    for _ in 0..=blocks {
        let start = reader.cursor;
        let payload = reader.read_base_rows::<B>()?;
        let end = reader.cursor;
        let digest: [u8; 32] = ProtocolHash::digest(&wire[start..end]).into();
        if let Some(&previous) = seen.get(&digest) {
            let (lo, hi) = ranges[previous];
            if wire[lo..hi] == wire[start..end] {
                output.push(2);
                write_len(&mut output, previous)?;
                ranges.push((start, end));
                continue;
            }
        }
        seen.insert(digest, ranges.len());
        ranges.push((start, end));
        match payload {
            ShortQaBaseRows::AllRows { .. } => output.extend_from_slice(&wire[start..end]),
            ShortQaBaseRows::Partial(queries) => {
                output.push(0);
                let mut ids = BTreeMap::new();
                let mut hashes = Vec::new();
                for query in &queries {
                    for &hash in &query.path.siblings {
                        if !ids.contains_key(&hash) {
                            ids.insert(hash, hashes.len() as u32);
                            hashes.push(hash);
                        }
                    }
                }
                write_len(&mut output, hashes.len())?;
                for hash in hashes { output.extend_from_slice(&hash); }
                write_len(&mut output, queries.len())?;
                for query in queries {
                    write_len(&mut output, query.row.len())?;
                    for value in query.row { write_base::<B>(&mut output, value)?; }
                    write_len(&mut output, query.path.siblings.len())?;
                    for hash in query.path.siblings {
                        output.extend_from_slice(&ids[&hash].to_le_bytes());
                    }
                }
            }
        }
    }
    if reader.remaining() != 0 { return Err(Error::EncodingError); }
    // Keep V1 when dictionaries would cost more than they save.
    Ok(if output.len() < wire.len() { output } else { wire.to_vec() })
}

pub(super) fn expand<B: ShortBaseField>(
    wire: &[u8], blocks: usize, rows: usize, cols: usize, queries: usize,
) -> Result<Vec<u8>, Error> {
    let mut reader = ByteReader::new(wire);
    if reader.take(8)? != b"QAFOLDB2" || reader.read_len()? != blocks {
        return Err(Error::InvalidCommitment);
    }
    let mut output = b"QAFOLDB1".to_vec();
    write_len(&mut output, blocks)?;
    let mut ranges = Vec::<(usize, usize)>::new();
    for _ in 0..=blocks {
        let start = output.len();
        match reader.take(1)?[0] {
            2 => {
                let reference = reader.read_len()?;
                let &(lo, hi) = ranges.get(reference).ok_or(Error::InvalidCommitment)?;
                if output.len().checked_add(hi - lo).is_none_or(|n| n > LIMIT) {
                    return Err(Error::InvalidCommitment);
                }
                output.extend_from_within(lo..hi);
            }
            1 => {
                let n_rows = reader.read_len()?;
                let n_cols = reader.read_len()?;
                let len = reader.read_len()?;
                if n_rows != rows || n_cols != cols || Some(len) != rows.checked_mul(cols) {
                    return Err(Error::InvalidCommitment);
                }
                let bytes = len.checked_mul(B::CANONICAL_BYTES).ok_or(Error::InvalidCommitment)?;
                if output.len().checked_add(25).and_then(|n| n.checked_add(bytes)).is_none_or(|n| n > LIMIT) {
                    return Err(Error::InvalidCommitment);
                }
                output.push(1);
                write_len(&mut output, rows)?;
                write_len(&mut output, cols)?;
                write_len(&mut output, len)?;
                output.extend_from_slice(reader.take(bytes)?);
            }
            0 => {
                let count = reader.read_len()?;
                let height = rows.ilog2() as usize;
                if count > queries.checked_mul(height).ok_or(Error::InvalidCommitment)? {
                    return Err(Error::InvalidCommitment);
                }
                let pool = reader.take(count.checked_mul(32).ok_or(Error::InvalidCommitment)?)?;
                if reader.read_len()? != queries { return Err(Error::InvalidCommitment); }
                let row_bytes = cols.checked_mul(B::CANONICAL_BYTES).ok_or(Error::InvalidCommitment)?;
                let expanded = queries.checked_mul(16 + row_bytes + height * 32)
                    .and_then(|n| n.checked_add(9)).ok_or(Error::InvalidCommitment)?;
                if expanded > LIMIT - output.len() { return Err(Error::InvalidCommitment); }
                output.push(0);
                write_len(&mut output, queries)?;
                for _ in 0..queries {
                    if reader.read_len()? != cols { return Err(Error::InvalidCommitment); }
                    write_len(&mut output, cols)?;
                    output.extend_from_slice(reader.take(row_bytes)?);
                    if reader.read_len()? != height { return Err(Error::InvalidCommitment); }
                    write_len(&mut output, height)?;
                    for _ in 0..height {
                        let id = u32::from_le_bytes(reader.take(4)?.try_into().unwrap()) as usize;
                        if id >= count { return Err(Error::InvalidCommitment); }
                        output.extend_from_slice(&pool[id * 32..(id + 1) * 32]);
                    }
                }
            }
            _ => return Err(Error::InvalidCommitment),
        }
        ranges.push((start, output.len()));
    }
    if reader.remaining() != 0 { return Err(Error::InvalidCommitment); }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    type B = crate::Prime65521;

    #[test]
    fn compact_wire_preserves_every_byte_and_rejects_bad_references() {
        let mut legacy = b"QAFOLDB1".to_vec();
        write_len(&mut legacy, 2).unwrap();
        for _ in 0..3 {
            legacy.push(0);
            write_len(&mut legacy, 3).unwrap();
            for query in 0..3 {
                write_len(&mut legacy, 2).unwrap();
                write_base::<B>(&mut legacy, B::from_u64(query)).unwrap();
                write_base::<B>(&mut legacy, B::from_u64(query + 1)).unwrap();
                write_len(&mut legacy, 3).unwrap();
                for _ in 0..3 { legacy.extend_from_slice(&[17; 32]); }
            }
        }
        let compressed = compact::<B>(&legacy).unwrap();
        assert!(compressed.len() < legacy.len() / 2);
        assert_eq!(expand::<B>(&compressed, 2, 8, 2, 3).unwrap(), legacy);
        let mut invalid = compressed.clone();
        let len = invalid.len();
        invalid[len - 8..].copy_from_slice(&999u64.to_le_bytes());
        assert!(expand::<B>(&invalid, 2, 8, 2, 3).is_err());
        let mut invalid = compressed.clone();
        invalid.extend_from_slice(&[0]);
        assert!(expand::<B>(&invalid, 2, 8, 2, 3).is_err());
        assert!(expand::<B>(&compressed[..compressed.len()-1], 2, 8, 2, 3).is_err());
        assert!(expand::<B>(&compressed, 4, 8, 2, 3).is_err());
        assert!(expand::<B>(&compressed, 2, 8, 4, 3).is_err());
    }
}
