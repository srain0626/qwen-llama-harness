//! Pure-Rust GGUF v2/v3 parser with automatic multi-shard discovery and
//! a synthetic `GgufBuilder` for unit/integration testing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::os::MmapFile;
use crate::quant::GgmlType;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[allow(dead_code)]
impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) if *v >= 0 => Some(*v as u32),
            Self::U64(v) => Some(*v as u32),
            Self::I64(v) if *v >= 0 => Some(*v as u32),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U32(v) => Some(*v as usize),
            Self::I32(v) if *v >= 0 => Some(*v as usize),
            Self::U64(v) => Some(*v as usize),
            Self::I64(v) if *v >= 0 => Some(*v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            Self::U32(v) => Some(*v as f32),
            Self::I32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str_array(&self) -> Option<Vec<String>> {
        match self {
            Self::Arr(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    if let Self::Str(s) = it {
                        out.push(s.clone());
                    } else {
                        return None;
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn as_u32_array(&self) -> Option<Vec<u32>> {
        match self {
            Self::Arr(items) => items.iter().map(|it| it.as_u32()).collect(),
            _ => None,
        }
    }

    pub fn as_bool_array(&self) -> Option<Vec<bool>> {
        match self {
            Self::Arr(items) => items
                .iter()
                .map(|it| match it {
                    Self::Bool(b) => Some(*b),
                    Self::U32(v) => Some(*v != 0),
                    Self::I32(v) => Some(*v != 0),
                    Self::U8(v) => Some(*v != 0),
                    Self::I8(v) => Some(*v != 0),
                    Self::U16(v) => Some(*v != 0),
                    Self::I16(v) => Some(*v != 0),
                    Self::U64(v) => Some(*v != 0),
                    Self::I64(v) => Some(*v != 0),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        match self {
            Self::Arr(items) => items
                .iter()
                .map(|it| match it {
                    Self::I32(v) => Some(*v),
                    Self::U32(v) => Some(*v as i32),
                    Self::I64(v) => Some(*v as i32),
                    Self::U64(v) => Some(*v as i32),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    pub fn as_u64_array(&self) -> Option<Vec<u64>> {
        match self {
            Self::Arr(items) => items
                .iter()
                .map(|it| match it {
                    Self::U64(v) => Some(*v),
                    Self::I64(v) => Some(*v as u64),
                    Self::U32(v) => Some(*v as u64),
                    Self::I32(v) => Some(*v as u64),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        match self {
            Self::Arr(items) => items.iter().map(|it| it.as_f32()).collect(),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>, // ne[0], ne[1], ne[2], ... (GGML order: ne[0] is contiguous)
    pub qtype: GgmlType,
    pub shard_idx: usize,
    pub data_offset: usize,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product::<usize>().max(1)
    }

    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(1)
    }

    pub fn rows(&self) -> usize {
        if self.dims.len() >= 2 {
            self.dims[1]
        } else {
            1
        }
    }
}

#[allow(dead_code)]
pub struct GgufModelFile {
    pub path: PathBuf,
    pub version: u32,
    pub shards: Vec<MmapFile>,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub total_bytes: u64,
}

impl GgufModelFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let first = path.as_ref().to_path_buf();
        let shard_paths = discover_shards(&first);
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();
        let mut version = 3u32;
        let mut total_bytes = 0u64;

        for (s_idx, sp) in shard_paths.iter().enumerate() {
            let mm = MmapFile::open(sp)?;
            total_bytes += mm.len() as u64;
            let data = mm.as_slice();
            let (ver, kvs, tinfos) = parse_shard(data, s_idx)?;
            if s_idx == 0 {
                version = ver;
                metadata = kvs;
            } else {
                for (k, v) in kvs {
                    metadata.entry(k).or_insert(v);
                }
            }
            for ti in tinfos {
                tensors.insert(ti.name.clone(), ti);
            }
            shards.push(mm);
        }

        Ok(Self {
            path: first,
            version,
            shards,
            metadata,
            tensors,
            total_bytes,
        })
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let shard = self.shards[info.shard_idx].as_slice();
        &shard[info.data_offset..info.data_offset + info.byte_len]
    }

    pub fn prefetch_tensor_ranges(&self, info: &TensorInfo, ranges: &[(usize, usize)]) {
        if ranges.is_empty() || info.shard_idx >= self.shards.len() {
            return;
        }
        let mut buf = [(0usize, 0usize); 64];
        let mut n = 0usize;
        for &(rel_off, len) in ranges {
            if len == 0 || rel_off >= info.byte_len {
                continue;
            }
            let clamped = len.min(info.byte_len - rel_off);
            buf[n] = (info.data_offset.saturating_add(rel_off), clamped);
            n += 1;
            if n == buf.len() {
                self.shards[info.shard_idx].prefetch_ranges(&buf[..n]);
                n = 0;
            }
        }
        if n > 0 {
            self.shards[info.shard_idx].prefetch_ranges(&buf[..n]);
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(|v| v.as_u32())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    pub fn arch(&self) -> String {
        self.get_str("general.architecture")
            .unwrap_or("llama")
            .to_string()
    }
}

fn discover_shards(first: &Path) -> Vec<PathBuf> {
    let fname = match first.file_name().and_then(|s| s.to_str()) {
        Some(n) => n,
        None => return vec![first.to_path_buf()],
    };
    // Detect pattern: <prefix>-00001-of-00002.gguf
    if let Some(pos) = fname.rfind("-of-") {
        let after = &fname[pos + 4..];
        let digits_end = after.find(".gguf").unwrap_or(after.len());
        let total_s = &after[..digits_end];
        let before = &fname[..pos];
        if let Some(dash) = before.rfind('-') {
            let num_s = &before[dash + 1..];
            if !num_s.is_empty()
                && num_s.bytes().all(|b| b.is_ascii_digit())
                && !total_s.is_empty()
                && total_s.bytes().all(|b| b.is_ascii_digit())
            {
                if let Ok(total) = total_s.parse::<usize>() {
                    if total >= 2 && total <= 64 {
                        let width = num_s.len();
                        let prefix = &before[..dash];
                        let dir = first.parent().unwrap_or_else(|| Path::new("."));
                        let mut found = Vec::with_capacity(total);
                        for idx in 1..=total {
                            let cand = dir.join(format!(
                                "{}-{:0w$}-of-{:0w$}.gguf",
                                prefix,
                                idx,
                                total,
                                w = width
                            ));
                            if cand.is_file() {
                                found.push(cand);
                            }
                        }
                        if found.len() == total {
                            return found;
                        }
                    }
                }
            }
        }
    }
    vec![first.to_path_buf()]
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!(
                "GGUF truncated at offset {} (need {} of {})",
                self.pos,
                n,
                self.data.len()
            ));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let b = self.take(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        Ok(match vtype {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.u8()? as i8),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.u16()? as i16),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.u32()? as i32),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let ln = self.u64()? as usize;
                let mut arr = Vec::with_capacity(ln.min(1_048_576));
                for _ in 0..ln {
                    arr.push(self.value(et)?);
                }
                GgufValue::Arr(arr)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.u64()? as i64),
            12 => GgufValue::F64(self.f64()?),
            _ => return Err(format!("unknown GGUF metadata type {}", vtype)),
        })
    }
}

fn parse_shard(
    data: &[u8],
    shard_idx: usize,
) -> Result<(u32, HashMap<String, GgufValue>, Vec<TensorInfo>), String> {
    let mut c = Cursor::new(data);
    let magic = c.take(4)?;
    if magic != GGUF_MAGIC {
        return Err("not a valid GGUF file (bad magic)".to_string());
    }
    let version = c.u32()?;
    if version != 2 && version != 3 {
        return Err(format!("unsupported GGUF version {}", version));
    }
    let n_tensors = c.u64()? as usize;
    let n_kv = c.u64()? as usize;
    let mut metadata = HashMap::with_capacity(n_kv);
    for _ in 0..n_kv {
        let k = c.string()?;
        let vt = c.u32()?;
        let val = c.value(vt)?;
        metadata.insert(k, val);
    }
    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_usize())
        .unwrap_or(32)
        .max(1);

    let mut raw_tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let n_dims = c.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(c.u64()? as usize);
        }
        let qraw = c.u32()?;
        let qtype = GgmlType::from_u32(qraw)
            .ok_or_else(|| format!("tensor {} uses unsupported ggml type {}", name, qraw))?;
        let rel_off = c.u64()? as usize;
        raw_tensors.push((name, dims, qtype, rel_off));
    }
    let data_start = (c.pos + alignment - 1) & !(alignment - 1);
    let mut out = Vec::with_capacity(raw_tensors.len());
    for (name, dims, qtype, rel_off) in raw_tensors {
        let cols = dims.first().copied().unwrap_or(1);
        let other_rows: usize = dims.iter().skip(1).product::<usize>().max(1);
        let byte_len = qtype.row_bytes(cols) * other_rows;
        let data_offset = data_start + rel_off;
        if data_offset + byte_len > data.len() {
            return Err(format!(
                "tensor {} exceeds shard size ({}+{} > {})",
                name,
                data_offset,
                byte_len,
                data.len()
            ));
        }
        out.push(TensorInfo {
            name,
            dims,
            qtype,
            shard_idx,
            data_offset,
            byte_len,
        });
    }
    Ok((version, metadata, out))
}

// ---------------------------------------------------------------------------
// GGUF v3 writer (used by unit tests & synthetic smoke fixtures)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
pub struct GgufBuilder {
    kvs: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}

#[allow(dead_code)]
impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn kv_str(mut self, k: &str, v: &str) -> Self {
        self.kvs.push((k.to_string(), GgufValue::Str(v.to_string())));
        self
    }

    pub fn kv_u32(mut self, k: &str, v: u32) -> Self {
        self.kvs.push((k.to_string(), GgufValue::U32(v)));
        self
    }

    pub fn kv_f32(mut self, k: &str, v: f32) -> Self {
        self.kvs.push((k.to_string(), GgufValue::F32(v)));
        self
    }

    pub fn kv_arr(mut self, k: &str, v: Vec<GgufValue>) -> Self {
        self.kvs.push((k.to_string(), GgufValue::Arr(v)));
        self
    }

    pub fn tensor_f32(mut self, name: &str, dims: Vec<usize>, data: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors
            .push((name.to_string(), dims, GgmlType::F32, bytes));
        self
    }

    pub fn tensor_raw(mut self, name: &str, dims: Vec<usize>, qt: GgmlType, bytes: Vec<u8>) -> Self {
        self.tensors.push((name.to_string(), dims, qt, bytes));
        self
    }

    pub fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            write_str(&mut out, k);
            write_val(&mut out, v);
        }
        let mut offset = 0usize;
        for (name, dims, qt, bytes) in &self.tensors {
            offset = (offset + 31) & !31;
            write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&qt.spirv_id().to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset += bytes.len();
        }
        let pad = ((out.len() + 31) & !31) - out.len();
        out.resize(out.len() + pad, 0);
        let data_base = out.len();
        let mut cur = 0usize;
        for (_, _, _, bytes) in &self.tensors {
            cur = (cur + 31) & !31;
            if out.len() < data_base + cur {
                out.resize(data_base + cur, 0);
            }
            out.extend_from_slice(bytes);
            cur += bytes.len();
        }
        out
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_val(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.push(*x);
        }
        GgufValue::I8(x) => {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.push(*x as u8);
        }
        GgufValue::U16(x) => {
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I16(x) => {
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I32(x) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::Bool(x) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(if *x { 1 } else { 0 });
        }
        GgufValue::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            write_str(out, s);
        }
        GgufValue::Arr(items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            let et = match items.first() {
                Some(GgufValue::U8(_)) => 0u32,
                Some(GgufValue::I8(_)) => 1,
                Some(GgufValue::U16(_)) => 2,
                Some(GgufValue::I16(_)) => 3,
                Some(GgufValue::U32(_)) => 4,
                Some(GgufValue::I32(_)) => 5,
                Some(GgufValue::F32(_)) => 6,
                Some(GgufValue::Bool(_)) => 7,
                Some(GgufValue::Str(_)) => 8,
                Some(GgufValue::U64(_)) => 10,
                Some(GgufValue::I64(_)) => 11,
                Some(GgufValue::F64(_)) => 12,
                _ => 4,
            };
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                match it {
                    GgufValue::Str(s) => write_str(out, s),
                    GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
                    GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
                    GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
                    GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
                    GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
                    GgufValue::U8(x) => out.push(*x),
                    GgufValue::Bool(x) => out.push(if *x { 1 } else { 0 }),
                    _ => {}
                }
            }
        }
        GgufValue::U64(x) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I64(x) => {
            out.extend_from_slice(&11u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F64(x) => {
            out.extend_from_slice(&12u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
}
