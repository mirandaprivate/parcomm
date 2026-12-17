//! One measurement per cache tile. No PCS or model timing claim.
use mikros_qafold::{ShortBaseField, ShortFieldElement};
use mikros_qafold::qafold_short::ShortQaCode;
use parcomm_qafold_koalabear_8b::field::F;
use rayon::prelude::*;
use mikros_qafold::{ProtocolHash,Digest};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let log_n: usize = args.get(1).map_or("20",String::as_str).parse()?;
    let threads: usize = args.get(2).map_or("6",String::as_str).parse()?;
    assert!((16..=23).contains(&log_n));
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let n=1usize<<log_n;
    let columns=8;
    let code=ShortQaCode::<F>::sample_systematic(n,2,[73;32])?;
    let mut output: Vec<F>=(0..n*columns*2).into_par_iter().map(|_|F::zero()).collect();
    let reset=|output: &mut [F]| {
        output[..n*columns].par_chunks_mut(columns).enumerate().for_each(|(row,values)| {
            for (column,target) in values.iter_mut().enumerate() {
                *target=F::from_coefficients(std::array::from_fn(|lane| {
                    let mut word=(((column*n+row) as u64)<<3)+lane as u64+0x9e3779b97f4a7c15;
                    word=(word^(word>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    word=(word^(word>>27)).wrapping_mul(0x94d049bb133111eb);
                    mikros_qafold::ShortBaseField::from_u64(word^(word>>31))
                }));
            }
        });
    };
    let mut expected=None;
    // Original 64 KiB policy is a control, not another model run.
    for tile_kib in [64,128,256,512,1024,0] {
        reset(&mut output);
        let mut copy=0.; let mut multiply=0.; let mut seconds=0.;
        if tile_kib>0 {
            let timer=Instant::now();
            let p=code.encode_base_rows_profiled_with_tile(&mut output,columns,tile_kib*1024/core::mem::size_of::<F>())?;
            seconds=timer.elapsed().as_secs_f64();
            copy=p.copy_wht.as_secs_f64(); multiply=p.multiplication_wht.as_secs_f64();
        } else {
            // Actually encode all eight columns sequentially, not one timing * 8.
            // Gather/scatter are outside the encoding-only timer and are disclosed.
            let mut column: Vec<F>=(0..2*n).into_par_iter().map(|_|F::zero()).collect();
            for offset in 0..columns {
                column[..n].par_iter_mut().enumerate().for_each(|(row,target)| *target=output[row*columns+offset]);
                let timer=Instant::now();
                let p=code.encode_base_rows_profiled(&mut column,1)?;
                seconds+=timer.elapsed().as_secs_f64();
                copy+=p.copy_wht.as_secs_f64();multiply+=p.multiplication_wht.as_secs_f64();
                output.par_chunks_mut(columns).zip(&column).for_each(|(row,value)|row[offset]=*value);
            }
        }
        let mut hash=ProtocolHash::new();
        let mut bytes=[0u8;16];
        for &value in &output { <F as ShortBaseField>::write_canonical_bytes(value,&mut bytes)?;hash.update(bytes); }
        let digest=format!("{:x}",hash.finalize());
        if let Some(ref first)=expected { assert_eq!(first,&digest); } else { expected=Some(digest.clone()); }
        println!("{}",serde_json::json!({"field":F::NAME,"threads":threads,"log_n":log_n,"columns":columns,
            "tile_kib":tile_kib,"mode":if tile_kib==0 {"eight-sequential-columns"}else{"eight-row-major-columns"},
            "encoding_seconds":seconds,"copy_wht_seconds":copy,"multiply_wht_seconds":multiply,
            "codeword_blake3":digest,"runs":1,
            "scope":"encoding-only; excludes setup/input/hash and sequential gather/scatter; not PCS/model time"}));
    }
    Ok(())
}
