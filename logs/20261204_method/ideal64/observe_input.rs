// Ordered pairs preserve mixed admissions and clipped verify widths. A single
// writer serves the single source replica, with one compressed stream per run.
struct InputStream {
    out: std::io::BufWriter<zstd::stream::write::Encoder<'static, std::fs::File>>,
    last: Vec<u32>,
}
impl InputStream {
    fn new() -> Self {
        let path = std::env::var("M4_INPUTS").expect("observer output path");
        let enc = zstd::stream::write::Encoder::new(std::fs::File::create(path).unwrap(),1).unwrap();
        Self { out: std::io::BufWriter::with_capacity(1 << 20,enc), last: Vec::new() }
    }
    fn step(&mut self, now: Time, dt: Time, rows: impl Iterator<Item=(u32,u32,bool)>) {
        use std::io::Write;
        let duration = dt.as_ms();
        let overlap = (now.as_ms()+duration).min(10_800_000.) - now.as_ms().max(3_600_000.);
        if overlap <= 0. {return;}
        let pairs: Vec<_> = rows.collect();
        self.out.write_all(&(overlap/duration).to_le_bytes()).unwrap();
        self.out.write_all(&(pairs.len() as u32).to_le_bytes()).unwrap();
        self.last.resize(pairs.len(),0);
        // Leave the high byte for the width and admission bit. Delta coding
        // operates on a copy and is lossless even when requests enter or leave.
        for (last,(kv,q,pre)) in self.last.iter_mut().zip(pairs) {
            assert!(q<128 && kv<1<<24);
            let word = kv | (q<<24) | (u32::from(pre)<<31);
            self.out.write_all(&word.wrapping_sub(*last).to_le_bytes()).unwrap();
            *last = word;
        }
    }
}
impl Drop for InputStream {
    fn drop(&mut self) {
        use std::io::Write;
        self.out.flush().unwrap();
        self.out.get_mut().do_finish().unwrap();
    }
}
