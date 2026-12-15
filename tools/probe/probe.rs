use std::arch::{asm,aarch64::*}; use std::time::Instant; use std::sync::{Barrier,Arc};
#[link(name="kernel32")] unsafe extern "system" { fn SetThreadAffinityMask(h:isize,m:usize)->usize; fn GetCurrentThread()->isize;
 fn VirtualAlloc(a:*mut u8,n:usize,t:u32,p:u32)->*mut u8; }
fn pin(c:usize){unsafe{SetThreadAffinityMask(GetCurrentThread(),1<<c);}}
macro_rules! clob{($($t:tt)*)=>{asm!($($t)*,out("v0") _,out("v1") _,out("v2") _,out("v3") _,out("v4") _,out("v5") _,out("v6") _,out("v7") _,out("v8") _,out("v9") _,out("v10") _,out("v11") _,out("v12") _,out("v13") _,out("v14") _,out("v15") _,out("v16") _,out("v17") _,out("v18") _,out("v19") _,out("v20") _,out("v21") _,out("v22") _,out("v23") _,out("v24") _,out("v25") _,out("v26") _,out("v27") _,out("v28") _,out("v29") _,out("v30") _,out("v31") _,out("p0") _,out("p1") _,
 // smstart and smstop clear every predicate register, so p2 to p15 are lost too
 out("p2") _,out("p3") _,out("p4") _,out("p5") _,out("p6") _,out("p7") _,out("p8") _,out("p9") _,out("p10") _,out("p11") _,out("p12") _,out("p13") _,out("p14") _,out("p15") _)}}
// 4 tiles smopa, loading fresh data: a (2 vecs) x b (2 vecs) per step
unsafe fn sme(a:*const u8,b:*const u8,k:usize,reps:usize){unsafe{clob!(".arch_extension sme","smstart","ptrue p0.b","2:","mov {x},{a}","mov {y},{b}","mov {i},{k}","zero {{za}}","3:",
 "ld1b z0.b,p0/z,[{x}]","ld1b z1.b,p0/z,[{x},#1,mul vl]","ld1b z2.b,p0/z,[{y}]","ld1b z3.b,p0/z,[{y},#1,mul vl]",
 "smopa za0.s,p0/m,p0/m,z0.b,z2.b","smopa za1.s,p0/m,p0/m,z0.b,z3.b","smopa za2.s,p0/m,p0/m,z1.b,z2.b","smopa za3.s,p0/m,p0/m,z1.b,z3.b",
 "add {x},{x},#128","add {y},{y},#128","subs {i},{i},#1","b.ne 3b","subs {r},{r},#1","b.ne 2b","smstop",
 a=in(reg) a,b=in(reg) b,k=in(reg) k,r=inout(reg) reps=>_,x=out(reg) _,y=out(reg) _,i=out(reg) _);}}
unsafe fn mmla(a:*const i8,b:*const i8,k:usize,reps:usize)->i32{unsafe{let mut s=[vdupq_n_s32(0);16];
 for _ in 0..reps{for i in 0..k{let p=a.add(i*64);let q=b.add(i*64);
  let w=[vld1q_s8(p),vld1q_s8(p.add(16)),vld1q_s8(p.add(32)),vld1q_s8(p.add(48))];let v=[vld1q_s8(q),vld1q_s8(q.add(16)),vld1q_s8(q.add(32)),vld1q_s8(q.add(48))];
  for x in 0..4{for y in 0..4{{let q=&mut s[x*4+y]; asm!(".arch_extension i8mm","smmla {a:v}.4s,{b:v}.16b,{c:v}.16b",a=inout(vreg) *q,b=in(vreg) w[x],c=in(vreg) v[y],options(pure,nomem,nostack));}}}}}
 let mut t=0;for v in s{t^=vaddvq_s32(v);}t}}
// q8 sdot of one stream, 8 rows interleaved style: pure read+sdot by lane
#[target_feature(enable="dotprod")] unsafe fn sdot(p:*const i8,n:usize)->i32{unsafe{let x=vdupq_n_s8(3);let mut s=[vdupq_n_s32(0);8];
 let mut i=0;while i<n{for j in 0..8{s[j]=vdotq_s32(s[j],vld1q_s8(p.add(i+j*16)),x);}i+=128;}let mut t=0;for v in s{t^=vaddvq_s32(v);}t}}
fn par(c:&[usize],f:impl Fn(usize)+Sync+Send+Clone+'static)->f64{let b=Arc::new(Barrier::new(c.len()));let h:Vec<_>=c.iter().enumerate().map(|(i,&c)|{let f=f.clone();let b=b.clone();std::thread::spawn(move||{pin(c);f(i);b.wait();let t=Instant::now();f(i);let e=t.elapsed().as_secs_f64();b.wait();e})}).collect();h.into_iter().map(|x|x.join().unwrap()).fold(0.,f64::max)}
fn main(){
 let sets:&[(&str,Vec<usize>)]=&[("c0",vec![0]),("c6",vec![6]),("c12",vec![12]),("0,1",vec![0,1]),("6,7",vec![6,7]),("0,6",vec![0,6]),("6,12",vec![6,12]),("0,6,12",vec![0,6,12]),("0-5",(0..6).collect()),("6-11",(6..12).collect()),("all",(0..18).collect())];
 for (n,c) in sets{ let k=64;let r=200000; let t=par(c,move|_|{let a=vec![1u8;k*128+64];let b=vec![2u8;k*128+64];unsafe{sme(a.as_ptr(),b.as_ptr(),k,r)}}); println!("SME smopa {n:8} {:8.2} TMAC/s",(c.len()*k*r*4*1024) as f64/t/1e12);
  let r=200000;let t=par(c,move|_|{let a=vec![1i8;k*64];let b=vec![2i8;k*64];std::hint::black_box(unsafe{mmla(a.as_ptr(),b.as_ptr(),k,r)});}); println!("NEON smmla {n:7} {:8.2} TMAC/s",(c.len()*k*r*16*32) as f64/t/1e12);}
 let sz=4usize<<30; let p=unsafe{VirtualAlloc(std::ptr::null_mut(),sz,0x3000,4)} as usize; assert!(p!=0);
 par(&(0..18).collect::<Vec<_>>(),move|i|unsafe{let n=sz/18&!127;std::ptr::write_bytes((p+i*n) as *mut u8,i as u8,n)});
 for (n,c) in [("6 (0-5)",(0..6).collect::<Vec<_>>()),("6 (6-11)",(6..12).collect()),("6 (12-17)",(12..18).collect()),("6 (2 each)",vec![0,1,6,7,12,13]),("9 (3 each)",vec![0,1,2,6,7,8,12,13,14]),("12 (4 each)",vec![0,1,2,3,6,7,8,9,12,13,14,15]),("12 (0-11)",(0..12).collect()),("12 (6-17)",(6..18).collect()),("15 (5 each)",(0..18).filter(|x|x%6!=5).collect()),("18",(0..18).collect())]{
  let k=c.len();let mut best=f64::MAX;let mut v=vec![];for _ in 0..5{let t=par(&c,move|i|{let n=sz/k&!127;std::hint::black_box(unsafe{sdot((p+i*n) as *const i8,n)});});v.push(t);best=best.min(t);} v.sort_by(|a,b|a.total_cmp(b));println!("read+sdot {n:12} {:6.1} GB/s median {:6.1}",sz as f64/best/1e9,sz as f64/v[2]/1e9);}
}
