//! Differential benchmark over synthetic words. The unmasked test channel is never used by model_zk.
use binius_alloc::GlobalAllocator;
use binius_core::word::Word;
use binius_field::{Ghash128b as F, PackedField, PackedGhash1x128b, PackedGhash2x128b, PackedGhash4x128b};
use binius_iop::channel::{OracleSpec, naive::NaiveVerifierChannel};
use binius_iop_prover::channel::naive::NaiveProverChannel;
use binius_prover::{OptimalPackedB128, protocols::intmul::prove};
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::{config::StdChallenger, protocols::intmul::{common::LIMB_BITS, verify}};
use std::{env,fs,io::Write,path::Path,time::Instant};

fn trial<P: PackedField<Scalar = F>>(count: usize, zero: bool, dir: &Path, compare: bool) {
    let mut seed = 0x61d27a104eec31d7u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut cols = std::array::from_fn::<_,4,_>(|_|Vec::with_capacity(count));
    for i in 0..count {
        let (x,y) = match (zero,i%16) {
            (true,_) => (0,0),
            (_,0) => (u64::MAX,u64::MAX),
            (_,1) => (1 << 63,2),
            (_,2) => (0,next()),
            (_,3) => (0x8000_0000_ffff_0000,0xaaaa_5555_aaaa_5555),
            _ => (next(),next()),
        };
        let z = (x as u128)*(y as u128);
        for (col,v) in cols.iter_mut().zip([x,y,z as u64,(z>>64) as u64]) {col.push(Word::from_u64(v));}
    }
    let specs = [OracleSpec::new(1 << LIMB_BITS)];
    let mut tx = ProverTranscript::<StdChallenger>::default();
    let mut channel = NaiveProverChannel::<F,_>::new(&mut tx, specs.to_vec());
    let start=Instant::now();
    let output = prove::<_, F, P, _>(cols.each_ref().map(Vec::as_slice),&mut channel,&GlobalAllocator).unwrap();
    channel.finish();
    let elapsed=start.elapsed().as_secs_f64();
    let bytes = tx.finalize();
    let file=dir.join(format!("n{count}-w{}-z{zero}.bin",P::WIDTH));
    if compare {
        assert!(fs::read(file).unwrap()==bytes,"integer transcript differs");
    } else {
        fs::File::create_new(file).unwrap().write_all(&bytes).unwrap();
    }
    let mut transcript = VerifierTranscript::new(StdChallenger::default(),bytes);
    let mut verifier = NaiveVerifierChannel::new(&mut transcript,&specs);
    let expected = verify(count.next_power_of_two().ilog2() as usize,&mut verifier).unwrap();
    verifier.finish();
    assert_eq!(expected,output);
    transcript.finalize().unwrap();
    println!("n={count} width={} zero={zero} compared={compare} proof_s={elapsed:.9} verified=true",P::WIDTH);
}
fn main() {
    let args=env::args().collect::<Vec<_>>();
    let dir=Path::new(&args[1]);
    let cmp=match args[2].as_str() {"record"=>false,"compare"=>true,_=>panic!("record or compare")};
    if let Some(n)=args.get(3) {
        return trial::<OptimalPackedB128>(n.parse().unwrap(),false,dir,cmp);
    }
    for (n,zero) in [(3,true),(3,false),(5,false),(32,false),(65,false),(4099,false)] {
        trial::<PackedGhash1x128b>(n,zero,dir,cmp);
        trial::<PackedGhash2x128b>(n,zero,dir,cmp);
        trial::<PackedGhash4x128b>(n,zero,dir,cmp);
    }
}
