//! Pure-Rust SPIR-V 1.3 binary bytecode emitter for ultra-lightweight Vulkan
//! quantized GEMV compute shaders (ZERO external SDK, glslc, or shaderc needed!).
//!
//! Each workgroup computes 1 output row with `LOCAL_SIZE = 64` threads using
//! workgroup shared-memory tree reduction (`OpControlBarrier`), avoiding
//! vendor-specific subgroup quirks across AMD RDNA (Wave32/64), NVIDIA (Warp32),
//! and Intel Xe. Uses only SPIR-V 1.3 core + `GLSL.std.450` `UnpackHalf2x16`.

use crate::quant::GgmlType;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_3: u32 = 0x0001_0300;

// SPIR-V opcodes
const OP_CAPABILITY: u16 = 17;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_IADD: u16 = 128;
const OP_ISUB: u16 = 130;
const OP_IMUL: u16 = 132;
const OP_UDIV: u16 = 134;
const OP_FADD: u16 = 129;
const OP_FSUB: u16 = 131;
const OP_FMUL: u16 = 133;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_AND: u16 = 199;
const OP_ULESS_THAN: u16 = 176;
const OP_IEQUAL: u16 = 170;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// GLSL.std.450 instruction
const GLSL_UNPACK_HALF_2X16: u32 = 62;

// Storage classes
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

pub const LOCAL_SIZE: u32 = 64;

struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    entries: Vec<u32>,
    decs: Vec<u32>,
    types: Vec<u32>,
    fn_header: Vec<u32>,
    fn_vars: Vec<u32>,
    body: Vec<u32>,
}

fn push_str(out: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let words = (bytes.len() + 4) / 4;
    for wi in 0..words {
        let mut w = 0u32;
        for bi in 0..4 {
            let idx = wi * 4 + bi;
            if idx < bytes.len() {
                w |= (bytes[idx] as u32) << (bi * 8);
            }
        }
        out.push(w);
    }
}

fn inst(out: &mut Vec<u32>, op: u16, words: &[u32]) {
    let wc = (words.len() + 1) as u32;
    out.push((wc << 16) | (op as u32));
    out.extend_from_slice(words);
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            exts: Vec::new(),
            entries: Vec::new(),
            decs: Vec::new(),
            types: Vec::new(),
            fn_header: Vec::new(),
            fn_vars: Vec::new(),
            body: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let r = self.next_id;
        self.next_id += 1;
        r
    }

    fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(64 + self.types.len() + self.body.len());
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_3);
        out.push(0);
        out.push(self.next_id);
        out.push(0);
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.exts);
        // OpMemoryModel Logical GLSL450
        inst(&mut out, OP_MEMORY_MODEL, &[0, 1]);
        out.extend_from_slice(&self.entries);
        out.extend_from_slice(&self.decs);
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.fn_header);
        out.extend_from_slice(&self.fn_vars);
        out.extend_from_slice(&self.body);
        out
    }

    fn ext_import(&mut self, name: &str) -> u32 {
        let id = self.id();
        let mut w = vec![id];
        push_str(&mut w, name);
        inst(&mut self.exts, OP_EXT_INST_IMPORT, &w);
        id
    }

    fn entry_point(&mut self, func: u32, name: &str, iface: &[u32]) {
        let mut w = vec![5 /* GLCompute */, func];
        push_str(&mut w, name);
        w.extend_from_slice(iface);
        inst(&mut self.entries, OP_ENTRY_POINT, &w);
        inst(&mut self.entries, OP_EXECUTION_MODE, &[func, 17 /* LocalSize */, LOCAL_SIZE, 1, 1]);
    }

    fn const_u32(&mut self, t_u32: u32, v: u32) -> u32 {
        let id = self.id();
        inst(&mut self.types, OP_CONSTANT, &[t_u32, id, v]);
        id
    }

    fn const_f32(&mut self, t_f32: u32, v: f32) -> u32 {
        let id = self.id();
        inst(&mut self.types, OP_CONSTANT, &[t_f32, id, v.to_bits()]);
        id
    }
}

/// Common SPIR-V preamble returning all needed type/var/constant IDs.
struct Common {
    b: std::cell::RefCell<SpvBuilder>,
    glsl: u32,
    t_bool: u32,
    t_u32: u32,
    t_f32: u32,
    t_vec2f: u32,
    t_ptr_f32_wg: u32,
    t_ptr_u32_sb: u32,
    t_ptr_f32_sb: u32,
    t_ptr_u32_pc: u32,
    t_ptr_u32_fn: u32,
    t_ptr_f32_fn: u32,
    var_w: u32,
    var_x: u32,
    var_y: u32,
    var_pc: u32,
    var_lid: u32,
    var_wgid: u32,
    var_smem: u32,
    c0_u: u32,
    c1_u: u32,
    c2_u: u32,
    c4_u: u32,
    c8_u: u32,
    c16_u: u32,
    c0_f: u32,
    c_ls: u32,
}

impl Common {
    fn new() -> Self {
        let mut b = SpvBuilder::new();
        inst(&mut b.caps, OP_CAPABILITY, &[1 /* Shader */]);
        let glsl = b.ext_import("GLSL.std.450");

        let t_void = b.id(); inst(&mut b.types, OP_TYPE_VOID, &[t_void]);
        let t_bool = b.id(); inst(&mut b.types, OP_TYPE_BOOL, &[t_bool]);
        let t_u32 = b.id(); inst(&mut b.types, OP_TYPE_INT, &[t_u32, 32, 0]);
        let t_f32 = b.id(); inst(&mut b.types, OP_TYPE_FLOAT, &[t_f32, 32]);
        let t_vec2f = b.id(); inst(&mut b.types, OP_TYPE_VECTOR, &[t_vec2f, t_f32, 2]);
        let t_vec3u = b.id(); inst(&mut b.types, OP_TYPE_VECTOR, &[t_vec3u, t_u32, 3]);

        let c0_u = b.const_u32(t_u32, 0);
        let c1_u = b.const_u32(t_u32, 1);
        let c2_u = b.const_u32(t_u32, 2);
        let c4_u = b.const_u32(t_u32, 4);
        let c8_u = b.const_u32(t_u32, 8);
        let c16_u = b.const_u32(t_u32, 16);
        let c_ls = b.const_u32(t_u32, LOCAL_SIZE);
        let c0_f = b.const_f32(t_f32, 0.0);

        // Runtime arrays & storage buffer structs
        let t_rta_u32 = b.id(); inst(&mut b.types, OP_TYPE_RUNTIME_ARRAY, &[t_rta_u32, t_u32]);
        inst(&mut b.decs, OP_DECORATE, &[t_rta_u32, DEC_ARRAY_STRIDE, 4]);
        let t_sb_u32 = b.id(); inst(&mut b.types, OP_TYPE_STRUCT, &[t_sb_u32, t_rta_u32]);
        inst(&mut b.decs, OP_DECORATE, &[t_sb_u32, DEC_BLOCK]);
        inst(&mut b.decs, OP_MEMBER_DECORATE, &[t_sb_u32, 0, DEC_OFFSET, 0]);

        let t_rta_f32 = b.id(); inst(&mut b.types, OP_TYPE_RUNTIME_ARRAY, &[t_rta_f32, t_f32]);
        inst(&mut b.decs, OP_DECORATE, &[t_rta_f32, DEC_ARRAY_STRIDE, 4]);
        let t_sb_f32 = b.id(); inst(&mut b.types, OP_TYPE_STRUCT, &[t_sb_f32, t_rta_f32]);
        inst(&mut b.decs, OP_DECORATE, &[t_sb_f32, DEC_BLOCK]);
        inst(&mut b.decs, OP_MEMBER_DECORATE, &[t_sb_f32, 0, DEC_OFFSET, 0]);

        // Push constant struct { cols, row_off, row_count, y_off }
        let t_pc = b.id(); inst(&mut b.types, OP_TYPE_STRUCT, &[t_pc, t_u32, t_u32, t_u32, t_u32]);
        inst(&mut b.decs, OP_DECORATE, &[t_pc, DEC_BLOCK]);
        for i in 0..4u32 {
            inst(&mut b.decs, OP_MEMBER_DECORATE, &[t_pc, i, DEC_OFFSET, i * 4]);
        }

        let t_arr_smem = b.id(); inst(&mut b.types, OP_TYPE_ARRAY, &[t_arr_smem, t_f32, c_ls]);

        let t_ptr_sb_u_s = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_sb_u_s, SC_STORAGE_BUFFER, t_sb_u32]);
        let t_ptr_sb_f_s = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_sb_f_s, SC_STORAGE_BUFFER, t_sb_f32]);
        let t_ptr_u32_sb = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_u32_sb, SC_STORAGE_BUFFER, t_u32]);
        let t_ptr_f32_sb = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_f32_sb, SC_STORAGE_BUFFER, t_f32]);
        let t_ptr_pc_s = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_pc_s, SC_PUSH_CONSTANT, t_pc]);
        let t_ptr_u32_pc = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_u32_pc, SC_PUSH_CONSTANT, t_u32]);
        let t_ptr_vec3u_in = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_vec3u_in, SC_INPUT, t_vec3u]);
        let t_ptr_smem = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_smem, SC_WORKGROUP, t_arr_smem]);
        let t_ptr_f32_wg = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_f32_wg, SC_WORKGROUP, t_f32]);
        let t_ptr_u32_fn = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_u32_fn, SC_FUNCTION, t_u32]);
        let t_ptr_f32_fn = b.id(); inst(&mut b.types, OP_TYPE_POINTER, &[t_ptr_f32_fn, SC_FUNCTION, t_f32]);

        let var_w = b.id(); inst(&mut b.types, OP_VARIABLE, &[t_ptr_sb_u_s, var_w, SC_STORAGE_BUFFER]);
        inst(&mut b.decs, OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
        inst(&mut b.decs, OP_DECORATE, &[var_w, DEC_BINDING, 0]);
        let var_x = b.id(); inst(&mut b.types, OP_VARIABLE, &[t_ptr_sb_f_s, var_x, SC_STORAGE_BUFFER]);
        inst(&mut b.decs, OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
        inst(&mut b.decs, OP_DECORATE, &[var_x, DEC_BINDING, 1]);
        let var_y = b.id(); inst(&mut b.types, OP_VARIABLE, &[t_ptr_sb_f_s, var_y, SC_STORAGE_BUFFER]);
        inst(&mut b.decs, OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
        inst(&mut b.decs, OP_DECORATE, &[var_y, DEC_BINDING, 2]);
        let var_pc = b.id(); inst(&mut b.types, OP_VARIABLE, &[t_ptr_pc_s, var_pc, SC_PUSH_CONSTANT]);
        let var_lid = b.id(); inst(&mut b.types, OP_VARIABLE, &[t_ptr_vec3u_in, var_lid, SC_INPUT]);
        inst(&mut b.decs, OP_DECORATE, &[var_lid, DEC_BUILT_IN, BUILTIN_LOCAL_INVOCATION_ID]);
        let var_wgid = b.id(); inst(&mut b.types, OP_VARIABLE, &[t_ptr_vec3u_in, var_wgid, SC_INPUT]);
        inst(&mut b.decs, OP_DECORATE, &[var_wgid, DEC_BUILT_IN, BUILTIN_WORKGROUP_ID]);
        let var_smem = b.id(); inst(&mut b.types, OP_VARIABLE, &[t_ptr_smem, var_smem, SC_WORKGROUP]);

        let t_fn = b.id(); inst(&mut b.types, OP_TYPE_FUNCTION, &[t_fn, t_void]);
        let main_fn = b.id();
        b.entry_point(main_fn, "main", &[var_lid, var_wgid]);
        inst(&mut b.fn_header, OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
        let entry_lbl = b.id();
        inst(&mut b.fn_header, OP_LABEL, &[entry_lbl]);

        Self {
            b: std::cell::RefCell::new(b), glsl, t_bool, t_u32, t_f32, t_vec2f,
            t_ptr_f32_wg, t_ptr_u32_sb, t_ptr_f32_sb, t_ptr_u32_pc,
            t_ptr_u32_fn, t_ptr_f32_fn,
            var_w, var_x, var_y, var_pc, var_lid, var_wgid, var_smem,
            c0_u, c1_u, c2_u, c4_u, c8_u, c16_u, c0_f, c_ls,
        }
    }

    fn id(&self) -> u32 { self.b.borrow_mut().id() }
    fn const_u32(&self, v: u32) -> u32 { self.b.borrow_mut().const_u32(self.t_u32, v) }
    fn const_f32(&self, v: f32) -> u32 { self.b.borrow_mut().const_f32(self.t_f32, v) }
    fn eb(&self, op: u16, words: &[u32]) { inst(&mut self.b.borrow_mut().body, op, words); }
    fn et(&self, op: u16, words: &[u32]) { inst(&mut self.b.borrow_mut().types, op, words); }
    fn ev(&self, op: u16, words: &[u32]) { inst(&mut self.b.borrow_mut().fn_vars, op, words); }
    fn finish(self) -> Vec<u32> { self.b.into_inner().finish() }

    fn fn_var_u32(&self, init: u32) -> u32 {
        let v = self.id();
        self.ev(OP_VARIABLE, &[self.t_ptr_u32_fn, v, SC_FUNCTION]);
        self.eb(OP_STORE, &[v, init]);
        v
    }

    fn fn_var_f32(&self, init: u32) -> u32 {
        let v = self.id();
        self.ev(OP_VARIABLE, &[self.t_ptr_f32_fn, v, SC_FUNCTION]);
        self.eb(OP_STORE, &[v, init]);
        v
    }

    fn load_u(&self, ptr: u32) -> u32 {
        let r = self.id();
        self.eb(OP_LOAD, &[self.t_u32, r, ptr]);
        r
    }

    fn load_f(&self, ptr: u32) -> u32 {
        let r = self.id();
        self.eb(OP_LOAD, &[self.t_f32, r, ptr]);
        r
    }

    fn load_pc(&self, field_c: u32) -> u32 {
        let p = self.id();
        self.eb(OP_ACCESS_CHAIN, &[self.t_ptr_u32_pc, p, self.var_pc, field_c]);
        self.load_u(p)
    }

    fn load_w_word(&self, word_idx: u32) -> u32 {
        let p = self.id();
        self.eb(OP_ACCESS_CHAIN, &[self.t_ptr_u32_sb, p, self.var_w, self.c0_u, word_idx]);
        self.load_u(p)
    }

    fn load_w_byte(&self, byte_addr: u32) -> u32 {
        let wi = self.shr(byte_addr, self.c2_u);
        let word = self.load_w_word(wi);
        let c3 = self.const_u32(3);
        let rem = self.band(byte_addr, c3);
        let sh = self.shl(rem, self.const_u32(3));
        let shifted = self.shr(word, sh);
        self.band(shifted, self.const_u32(0xff))
    }

    fn load_w_u16(&self, byte_addr: u32) -> u32 {
        let b0 = self.load_w_byte(byte_addr);
        let b1 = self.load_w_byte(self.iadd(byte_addr, self.c1_u));
        self.iadd(b0, self.shl(b1, self.c8_u))
    }

    fn unpack_f16(&self, u16_val: u32) -> u32 {
        let vec = self.id();
        self.eb(OP_EXT_INST, &[self.t_vec2f, vec, self.glsl, GLSL_UNPACK_HALF_2X16, u16_val]);
        let r = self.id();
        self.eb(OP_COMPOSITE_EXTRACT, &[self.t_f32, r, vec, 0]);
        r
    }

    fn load_x(&self, idx: u32) -> u32 {
        let p = self.id();
        self.eb(OP_ACCESS_CHAIN, &[self.t_ptr_f32_sb, p, self.var_x, self.c0_u, idx]);
        self.load_f(p)
    }

    fn store_y(&self, idx: u32, val: u32) {
        let p = self.id();
        self.eb(OP_ACCESS_CHAIN, &[self.t_ptr_f32_sb, p, self.var_y, self.c0_u, idx]);
        self.eb(OP_STORE, &[p, val]);
    }

    fn iadd(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_IADD, &[self.t_u32, r, a, b]); r }
    fn isub(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_ISUB, &[self.t_u32, r, a, b]); r }
    fn imul(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_IMUL, &[self.t_u32, r, a, b]); r }
    fn udiv(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_UDIV, &[self.t_u32, r, a, b]); r }
    fn shr(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_SHIFT_RIGHT_LOGICAL, &[self.t_u32, r, a, b]); r }
    fn shl(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_SHIFT_LEFT_LOGICAL, &[self.t_u32, r, a, b]); r }
    fn band(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_BITWISE_AND, &[self.t_u32, r, a, b]); r }
    fn bor(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(197, &[self.t_u32, r, a, b]); r }
    fn fadd(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_FADD, &[self.t_f32, r, a, b]); r }
    fn fsub(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_FSUB, &[self.t_f32, r, a, b]); r }
    fn fmul(&self, a: u32, b: u32) -> u32 { let r = self.id(); self.eb(OP_FMUL, &[self.t_f32, r, a, b]); r }
    fn u2f(&self, a: u32) -> u32 { let r = self.id(); self.eb(OP_CONVERT_U_TO_F, &[self.t_f32, r, a]); r }
    fn i8_to_f(&self, byte_u32: u32) -> u32 {
        // Universal unsigned-only i8 sign extension: ((b & 0xff) ^ 0x80) as f32 - 128.0
        // Avoids vendor OpBitFieldSExtract signedness quirks across NVIDIA/AMD/Intel drivers.
        let c128 = self.const_u32(0x80);
        let c128_f = self.const_f32(128.0);
        let xored = self.id();
        self.eb(198 /* OpBitwiseXor */, &[self.t_u32, xored, byte_u32, c128]);
        self.fsub(self.u2f(xored), c128_f)
    }
    fn u32_to_f_bits(&self, bits: u32) -> u32 {
        let r = self.id();
        self.eb(OP_BITCAST, &[self.t_f32, r, bits]);
        r
    }

    fn lid_x(&self) -> u32 {
        let t_ptr_in_u = self.id();
        self.et(OP_TYPE_POINTER, &[t_ptr_in_u, SC_INPUT, self.t_u32]);
        let p = self.id();
        self.eb(OP_ACCESS_CHAIN, &[t_ptr_in_u, p, self.var_lid, self.c0_u]);
        self.load_u(p)
    }

    fn wgid_x(&self) -> u32 {
        let t_ptr_in_u = self.id();
        self.et(OP_TYPE_POINTER, &[t_ptr_in_u, SC_INPUT, self.t_u32]);
        let p = self.id();
        self.eb(OP_ACCESS_CHAIN, &[t_ptr_in_u, p, self.var_wgid, self.c0_u]);
        self.load_u(p)
    }

    fn reduce_and_store(&self, lid: u32, wgid: u32, acc_var: u32) {
        let acc_v = self.load_f(acc_var);
        let ps = self.id();
        self.eb(OP_ACCESS_CHAIN, &[self.t_ptr_f32_wg, ps, self.var_smem, lid]);
        self.eb(OP_STORE, &[ps, acc_v]);
        let c_scope_wg = self.c2_u;
        let c_sem = self.const_u32(0x108);
        self.eb(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem]);

        let stride_v = self.fn_var_u32(self.const_u32(LOCAL_SIZE / 2));
        let lh = self.id();
        let lb = self.id();
        let lc = self.id();
        let lm = self.id();
        self.eb(OP_BRANCH, &[lh]);
        self.eb(OP_LABEL, &[lh]);
        let st = self.load_u(stride_v);
        let cond = self.id();
        self.eb(172 /* UGreaterThan */, &[self.t_bool, cond, st, self.c0_u]);
        self.eb(OP_LOOP_MERGE, &[lm, lc, 0]);
        self.eb(OP_BRANCH_CONDITIONAL, &[cond, lb, lm]);

        self.eb(OP_LABEL, &[lb]);
        let in_half = self.id();
        self.eb(OP_ULESS_THAN, &[self.t_bool, in_half, lid, st]);
        let ithen = self.id();
        let iend = self.id();
        self.eb(OP_SELECTION_MERGE, &[iend, 0]);
        self.eb(OP_BRANCH_CONDITIONAL, &[in_half, ithen, iend]);

        self.eb(OP_LABEL, &[ithen]);
        let pa = self.id();
        self.eb(OP_ACCESS_CHAIN, &[self.t_ptr_f32_wg, pa, self.var_smem, lid]);
        let other = self.iadd(lid, st);
        let pb = self.id();
        self.eb(OP_ACCESS_CHAIN, &[self.t_ptr_f32_wg, pb, self.var_smem, other]);
        let va = self.load_f(pa);
        let vb = self.load_f(pb);
        let vs = self.fadd(va, vb);
        self.eb(OP_STORE, &[pa, vs]);
        self.eb(OP_BRANCH, &[iend]);

        self.eb(OP_LABEL, &[iend]);
        self.eb(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem]);
        self.eb(OP_BRANCH, &[lc]);

        self.eb(OP_LABEL, &[lc]);
        let next_st = self.shr(st, self.c1_u);
        self.eb(OP_STORE, &[stride_v, next_st]);
        self.eb(OP_BRANCH, &[lh]);

        self.eb(OP_LABEL, &[lm]);
        let is0 = self.id();
        self.eb(OP_IEQUAL, &[self.t_bool, is0, lid, self.c0_u]);
        let wthen = self.id();
        let wend = self.id();
        self.eb(OP_SELECTION_MERGE, &[wend, 0]);
        self.eb(OP_BRANCH_CONDITIONAL, &[is0, wthen, wend]);
        self.eb(OP_LABEL, &[wthen]);
        let p0 = self.id();
        self.eb(OP_ACCESS_CHAIN, &[self.t_ptr_f32_wg, p0, self.var_smem, self.c0_u]);
        let final_v = self.load_f(p0);
        let y_off = self.load_pc(self.const_u32(3));
        let y_idx = self.iadd(y_off, wgid);
        self.store_y(y_idx, final_v);
        self.eb(OP_BRANCH, &[wend]);
        self.eb(OP_LABEL, &[wend]);
        self.eb(OP_RETURN, &[]);
        self.eb(OP_FUNCTION_END, &[]);
    }

    fn loop_for<F>(&self, start: u32, end: u32, step: u32, mut body_fn: F)
    where
        F: FnMut(&Self, u32),
    {
        let iv = self.fn_var_u32(start);
        let lh = self.id();
        let lb = self.id();
        let lc = self.id();
        let lm = self.id();
        self.eb(OP_BRANCH, &[lh]);
        self.eb(OP_LABEL, &[lh]);
        let cur = self.load_u(iv);
        let cond = self.id();
        self.eb(OP_ULESS_THAN, &[self.t_bool, cond, cur, end]);
        self.eb(OP_LOOP_MERGE, &[lm, lc, 0]);
        self.eb(OP_BRANCH_CONDITIONAL, &[cond, lb, lm]);
        self.eb(OP_LABEL, &[lb]);
        body_fn(self, cur);
        self.eb(OP_BRANCH, &[lc]);
        self.eb(OP_LABEL, &[lc]);
        let nxt = self.iadd(cur, step);
        self.eb(OP_STORE, &[iv, nxt]);
        self.eb(OP_BRANCH, &[lh]);
        self.eb(OP_LABEL, &[lm]);
    }
}

/// Emit a valid SPIR-V 1.3 GEMV compute shader for the requested GGML tensor type.
pub fn emit_gemv_spirv(qtype: GgmlType) -> Vec<u32> {
    let c = Common::new();
    let cols = c.load_pc(c.c0_u);
    let row_off = c.load_pc(c.c1_u);
    let w_off_bytes = c.c0_u;
    let lid = c.lid_x();
    let wgid = c.wgid_x();
    let row = c.iadd(row_off, wgid);
    let acc = c.fn_var_f32(c.c0_f);

    match qtype {
        GgmlType::F32 => {
            let row_base = c.imul(row, cols);
            c.loop_for(lid, cols, c.c_ls, |c, i| {
                let wi = c.load_w_word(c.iadd(row_base, i));
                let wf = c.u32_to_f_bits(wi);
                let xv = c.load_x(i);
                let next = c.fadd(c.load_f(acc), c.fmul(wf, xv));
                c.eb(OP_STORE, &[acc, next]);
            });
        }
        GgmlType::F16 | GgmlType::BF16 => {
            let base = c.iadd(w_off_bytes, c.imul(row, c.shl(cols, c.c1_u)));
            let is_bf16 = qtype == GgmlType::BF16;
            c.loop_for(lid, cols, c.c_ls, |c, i| {
                let u16v = c.load_w_u16(c.iadd(base, c.shl(i, c.c1_u)));
                let wf = if is_bf16 {
                    c.u32_to_f_bits(c.shl(u16v, c.c16_u))
                } else {
                    c.unpack_f16(u16v)
                };
                let xv = c.load_x(i);
                let next = c.fadd(c.load_f(acc), c.fmul(wf, xv));
                c.eb(OP_STORE, &[acc, next]);
            });
        }
        GgmlType::Q8_0 => {
            let c32 = c.const_u32(32);
            let c34 = c.const_u32(34);
            let c3 = c.const_u32(3);
            let c16 = c.const_u32(16);
            let nb = c.udiv(cols, c32);
            let base = c.iadd(w_off_bytes, c.imul(row, c.imul(nb, c34)));
            // 4 threads per 32-elem block (j0 = sub * 8, 8 elements per thread)
            let sub = c.band(lid, c3);
            let bi_start = c.shr(lid, c.c2_u);
            let j0 = c.shl(sub, c.const_u32(3));
            let j_end = c.iadd(j0, c.c8_u);
            c.loop_for(bi_start, nb, c16, |c, bi| {
                let blk = c.iadd(base, c.imul(bi, c34));
                let d = c.unpack_f16(c.load_w_u16(blk));
                let qbase = c.iadd(blk, c.c2_u);
                let xbase = c.imul(bi, c32);
                let bacc = c.fn_var_f32(c.c0_f);
                c.loop_for(j0, j_end, c.c1_u, |c, j| {
                    let qf = c.i8_to_f(c.load_w_byte(c.iadd(qbase, j)));
                    let xv = c.load_x(c.iadd(xbase, j));
                    let p = c.fadd(c.load_f(bacc), c.fmul(qf, xv));
                    c.eb(OP_STORE, &[bacc, p]);
                });
                let tot = c.fadd(c.load_f(acc), c.fmul(d, c.load_f(bacc)));
                c.eb(OP_STORE, &[acc, tot]);
            });
        }
        GgmlType::Q4_0 | GgmlType::IQ4NL => {
            let c32 = c.const_u32(32);
            let c18 = c.const_u32(18);
            let c15 = c.const_u32(15);
            let c3 = c.const_u32(3);
            let c16 = c.const_u32(16);
            let c8_f = c.const_f32(8.0);
            let is_nl = qtype == GgmlType::IQ4NL;
            let lut_var = if is_nl {
                let t_arr = c.id();
                c.et(OP_TYPE_ARRAY, &[t_arr, c.t_f32, c.c16_u]);
                let t_ptr_arr = c.id();
                c.et(OP_TYPE_POINTER, &[t_ptr_arr, SC_FUNCTION, t_arr]);
                let lv = c.id();
                c.ev(OP_VARIABLE, &[t_ptr_arr, lv, SC_FUNCTION]);
                for (idx, &val) in crate::quant::KVALUES_IQ4NL.iter().enumerate() {
                    let ic = c.const_u32(idx as u32);
                    let vf = c.const_f32(val as f32);
                    let p = c.id();
                    c.eb(OP_ACCESS_CHAIN, &[c.t_ptr_f32_fn, p, lv, ic]);
                    c.eb(OP_STORE, &[p, vf]);
                }
                lv
            } else {
                0
            };
            let nb = c.udiv(cols, c32);
            let base = c.iadd(w_off_bytes, c.imul(row, c.imul(nb, c18)));
            // 4 threads per 32-elem block (j0 = sub * 4, 4 packed bytes = 8 weights per thread)
            let sub = c.band(lid, c3);
            let bi_start = c.shr(lid, c.c2_u);
            let j0 = c.shl(sub, c.c2_u);
            let j_end = c.iadd(j0, c.c4_u);
            c.loop_for(bi_start, nb, c16, |c, bi| {
                let blk = c.iadd(base, c.imul(bi, c18));
                let d = c.unpack_f16(c.load_w_u16(blk));
                let qbase = c.iadd(blk, c.c2_u);
                let xbase = c.imul(bi, c32);
                let bacc = c.fn_var_f32(c.c0_f);
                c.loop_for(j0, j_end, c.c1_u, |c, j| {
                    let byte = c.load_w_byte(c.iadd(qbase, j));
                    let lo_n = c.band(byte, c15);
                    let hi_n = c.shr(byte, c.c4_u);
                    let (w0, w1) = if is_nl {
                        let p0 = c.id();
                        c.eb(OP_ACCESS_CHAIN, &[c.t_ptr_f32_fn, p0, lut_var, lo_n]);
                        let p1 = c.id();
                        c.eb(OP_ACCESS_CHAIN, &[c.t_ptr_f32_fn, p1, lut_var, hi_n]);
                        (c.load_f(p0), c.load_f(p1))
                    } else {
                        (c.fsub(c.u2f(lo_n), c8_f), c.fsub(c.u2f(hi_n), c8_f))
                    };
                    let x0 = c.load_x(c.iadd(xbase, j));
                    let x1 = c.load_x(c.iadd(xbase, c.iadd(j, c.c16_u)));
                    let nv = c.fadd(c.load_f(bacc), c.fadd(c.fmul(w0, x0), c.fmul(w1, x1)));
                    c.eb(OP_STORE, &[bacc, nv]);
                });
                let tot = c.fadd(c.load_f(acc), c.fmul(d, c.load_f(bacc)));
                c.eb(OP_STORE, &[acc, tot]);
            });
        }
        GgmlType::Q4_1 => {
            let c32 = c.const_u32(32);
            let c20 = c.const_u32(20);
            let c15 = c.const_u32(15);
            let nb = c.udiv(cols, c32);
            let base = c.iadd(w_off_bytes, c.imul(row, c.imul(nb, c20)));
            c.loop_for(lid, nb, c.c_ls, |c, bi| {
                let blk = c.iadd(base, c.imul(bi, c20));
                let d = c.unpack_f16(c.load_w_u16(blk));
                let m = c.unpack_f16(c.load_w_u16(c.iadd(blk, c.c2_u)));
                let qbase = c.iadd(blk, c.c4_u);
                let xbase = c.imul(bi, c32);
                let bacc = c.fn_var_f32(c.c0_f);
                c.loop_for(c.c0_u, c.c16_u, c.c1_u, |c, j| {
                    let byte = c.load_w_byte(c.iadd(qbase, j));
                    let w0 = c.fadd(c.fmul(c.u2f(c.band(byte, c15)), d), m);
                    let w1 = c.fadd(c.fmul(c.u2f(c.shr(byte, c.c4_u)), d), m);
                    let x0 = c.load_x(c.iadd(xbase, j));
                    let x1 = c.load_x(c.iadd(xbase, c.iadd(j, c.c16_u)));
                    let nv = c.fadd(c.load_f(bacc), c.fadd(c.fmul(w0, x0), c.fmul(w1, x1)));
                    c.eb(OP_STORE, &[bacc, nv]);
                });
                let tot = c.fadd(c.load_f(acc), c.load_f(bacc));
                c.eb(OP_STORE, &[acc, tot]);
            });
        }
        GgmlType::IQ4XS => {
            let c256 = c.const_u32(256);
            let c136 = c.const_u32(136);
            let c32 = c.const_u32(32);
            let c15 = c.const_u32(15);
            let c3 = c.const_u32(3);
            let c24 = c.const_u32(24);
            let c255 = c.const_u32(0xff);
            let c32_f = c.const_f32(32.0);
            let t_arr = c.id();
            c.et(OP_TYPE_ARRAY, &[t_arr, c.t_f32, c.c16_u]);
            let t_ptr_arr = c.id();
            c.et(OP_TYPE_POINTER, &[t_ptr_arr, SC_FUNCTION, t_arr]);
            let lut_var = c.id();
            c.ev(OP_VARIABLE, &[t_ptr_arr, lut_var, SC_FUNCTION]);
            for (idx, &val) in crate::quant::KVALUES_IQ4NL.iter().enumerate() {
                let ic = c.const_u32(idx as u32);
                let vf = c.const_f32(val as f32);
                let p = c.id();
                c.eb(OP_ACCESS_CHAIN, &[c.t_ptr_f32_fn, p, lut_var, ic]);
                c.eb(OP_STORE, &[p, vf]);
            }
            let nb = c.udiv(cols, c256);
            let base = c.iadd(w_off_bytes, c.imul(row, c.imul(nb, c136)));
            // 16 threads per 256-elem superblock; IQ4_XS is 4-byte aligned so load 2 u32 words (8 packed bytes)
            let sub = c.band(lid, c15);
            let bi_start = c.shr(lid, c.c4_u);
            let ib = c.shr(sub, c.c1_u);
            let j0 = c.shl(c.band(sub, c.c1_u), c.const_u32(3));
            let shifts = [c.c0_u, c.c8_u, c.c16_u, c24];
            c.loop_for(bi_start, nb, c.c4_u, |c, bi| {
                let blk = c.iadd(base, c.imul(bi, c136));
                let d = c.unpack_f16(c.load_w_u16(blk));
                let sh = c.load_w_u16(c.iadd(blk, c.c2_u));
                let sl_base = c.iadd(blk, c.c4_u);
                let sl_b = c.load_w_byte(c.iadd(sl_base, c.shr(ib, c.c1_u)));
                let lo_ls = c.band(c.shr(sl_b, c.imul(c.band(ib, c.c1_u), c.c4_u)), c15);
                let hi_ls = c.shl(c.band(c.shr(sh, c.shl(ib, c.c1_u)), c3), c.c4_u);
                let ls = c.bor(lo_ls, hi_ls);
                let dl = c.fmul(d, c.fsub(c.u2f(ls), c32_f));
                let q_addr = c.iadd(c.iadd(blk, c.c8_u), c.iadd(c.imul(ib, c.c16_u), j0));
                let q_wi = c.shr(q_addr, c.c2_u);
                let x_ib = c.iadd(c.imul(bi, c256), c.iadd(c.imul(ib, c32), j0));
                let bacc = c.fn_var_f32(c.c0_f);
                for wi in 0..2u32 {
                    let word = c.load_w_word(if wi == 0 { q_wi } else { c.iadd(q_wi, c.c1_u) });
                    let base_j = c.const_u32(wi * 4);
                    for (bi_idx, &sh_c) in shifts.iter().enumerate() {
                        let byte = c.band(if bi_idx == 0 { word } else { c.shr(word, sh_c) }, c255);
                        let p0 = c.id();
                        c.eb(OP_ACCESS_CHAIN, &[c.t_ptr_f32_fn, p0, lut_var, c.band(byte, c15)]);
                        let p1 = c.id();
                        c.eb(OP_ACCESS_CHAIN, &[c.t_ptr_f32_fn, p1, lut_var, c.shr(byte, c.c4_u)]);
                        let jj = c.iadd(base_j, c.const_u32(bi_idx as u32));
                        let x0 = c.load_x(c.iadd(x_ib, jj));
                        let x1 = c.load_x(c.iadd(x_ib, c.iadd(jj, c.c16_u)));
                        let nv = c.fadd(c.load_f(bacc), c.fadd(c.fmul(c.load_f(p0), x0), c.fmul(c.load_f(p1), x1)));
                        c.eb(OP_STORE, &[bacc, nv]);
                    }
                }
                let tot = c.fadd(c.load_f(acc), c.fmul(dl, c.load_f(bacc)));
                c.eb(OP_STORE, &[acc, tot]);
            });
        }
        GgmlType::Q4K | GgmlType::Q5K => {
            let is_q5 = qtype == GgmlType::Q5K;
            let c256 = c.const_u32(256);
            let b_sz = c.const_u32(if is_q5 { 176 } else { 144 });
            let c64 = c.const_u32(64);
            let c32 = c.const_u32(32);
            let c63 = c.const_u32(63);
            let c15 = c.const_u32(15);
            let c6 = c.const_u32(6);
            let nb = c.udiv(cols, c256);
            let base = c.iadd(w_off_bytes, c.imul(row, c.imul(nb, b_sz)));
            // 16 threads per 256-elem superblock (j = sub >> 2 in 0..3, l0 = (sub & 3) * 8)
            let sub = c.band(lid, c15);
            let bi_start = c.shr(lid, c.c4_u);
            let j = c.shr(sub, c.c2_u);
            let l0 = c.shl(c.band(sub, c.const_u32(3)), c.const_u32(3));
            let l_end = c.iadd(l0, c.c8_u);
            let is0 = c.shl(j, c.c1_u);
            let is1 = c.iadd(is0, c.c1_u);
            let u1 = c.shl(c.c1_u, is0);
            let u2 = c.shl(c.c1_u, is1);
            c.loop_for(bi_start, nb, c.c4_u, |c, bi| {
                let blk = c.iadd(base, c.imul(bi, b_sz));
                let d = c.unpack_f16(c.load_w_u16(blk));
                let dmin = c.unpack_f16(c.load_w_u16(c.iadd(blk, c.c2_u)));
                let sc_base = c.iadd(blk, c.c4_u);
                let qh_base = c.iadd(blk, c.c16_u);
                let qs_base = c.iadd(blk, c.const_u32(if is_q5 { 48 } else { 16 }));
                let x_blk = c.imul(bi, c256);
                let cond_lt = c.id();
                c.eb(OP_ULESS_THAN, &[c.t_bool, cond_lt, is0, c.c4_u]);
                let lt_lbl = c.id();
                let ge_lbl = c.id();
                let mg_lbl = c.id();
                let sc0_v = c.fn_var_u32(c.c0_u);
                let mn0_v = c.fn_var_u32(c.c0_u);
                let sc1_v = c.fn_var_u32(c.c0_u);
                let mn1_v = c.fn_var_u32(c.c0_u);
                c.eb(OP_SELECTION_MERGE, &[mg_lbl, 0]);
                c.eb(OP_BRANCH_CONDITIONAL, &[cond_lt, lt_lbl, ge_lbl]);
                c.eb(OP_LABEL, &[lt_lbl]);
                let v0 = c.band(c.load_w_byte(c.iadd(sc_base, is0)), c63);
                let v1 = c.band(c.load_w_byte(c.iadd(sc_base, c.iadd(is0, c.c4_u))), c63);
                let v2 = c.band(c.load_w_byte(c.iadd(sc_base, is1)), c63);
                let v3 = c.band(c.load_w_byte(c.iadd(sc_base, c.iadd(is1, c.c4_u))), c63);
                c.eb(OP_STORE, &[sc0_v, v0]);
                c.eb(OP_STORE, &[mn0_v, v1]);
                c.eb(OP_STORE, &[sc1_v, v2]);
                c.eb(OP_STORE, &[mn1_v, v3]);
                c.eb(OP_BRANCH, &[mg_lbl]);
                c.eb(OP_LABEL, &[ge_lbl]);
                for (idx_s, sv, mv) in [(is0, sc0_v, mn0_v), (is1, sc1_v, mn1_v)] {
                    let q_p4 = c.load_w_byte(c.iadd(sc_base, c.iadd(idx_s, c.c4_u)));
                    let q_m4 = c.load_w_byte(c.iadd(sc_base, c.isub(idx_s, c.c4_u)));
                    let q_0 = c.load_w_byte(c.iadd(sc_base, idx_s));
                    let sc_x = c.bor(c.band(q_p4, c15), c.shl(c.shr(q_m4, c6), c.c4_u));
                    let mn_x = c.bor(c.shr(q_p4, c.c4_u), c.shl(c.shr(q_0, c6), c.c4_u));
                    c.eb(OP_STORE, &[sv, sc_x]);
                    c.eb(OP_STORE, &[mv, mn_x]);
                }
                c.eb(OP_BRANCH, &[mg_lbl]);
                c.eb(OP_LABEL, &[mg_lbl]);

                let d1 = c.fmul(d, c.u2f(c.load_u(sc0_v)));
                let mm1 = c.fmul(dmin, c.u2f(c.load_u(mn0_v)));
                let d2 = c.fmul(d, c.u2f(c.load_u(sc1_v)));
                let mm2 = c.fmul(dmin, c.u2f(c.load_u(mn1_v)));
                let q_chunk = c.iadd(qs_base, c.imul(j, c32));
                let x_chunk = c.iadd(x_blk, c.imul(j, c64));
                c.loop_for(l0, l_end, c.c1_u, |c, l| {
                    let byte = c.load_w_byte(c.iadd(q_chunk, l));
                    let mut q1 = c.band(byte, c15);
                    let mut q2 = c.shr(byte, c.c4_u);
                    if is_q5 {
                        let hbyte = c.load_w_byte(c.iadd(qh_base, l));
                        let b1 = c.shr(c.band(hbyte, u1), is0);
                        let b2 = c.shr(c.band(hbyte, u2), is1);
                        q1 = c.iadd(q1, c.shl(b1, c.c4_u));
                        q2 = c.iadd(q2, c.shl(b2, c.c4_u));
                    }
                    let w1 = c.fsub(c.fmul(d1, c.u2f(q1)), mm1);
                    let w2 = c.fsub(c.fmul(d2, c.u2f(q2)), mm2);
                    let x1 = c.load_x(c.iadd(x_chunk, l));
                    let x2 = c.load_x(c.iadd(x_chunk, c.iadd(l, c32)));
                    let nv = c.fadd(c.load_f(acc), c.fadd(c.fmul(w1, x1), c.fmul(w2, x2)));
                    c.eb(OP_STORE, &[acc, nv]);
                });
            });
        }
        GgmlType::Q6K => {
            let c256 = c.const_u32(256);
            let c210 = c.const_u32(210);
            let c208 = c.const_u32(208);
            let c192 = c.const_u32(192);
            let c128 = c.const_u32(128);
            let c96 = c.const_u32(96);
            let c64 = c.const_u32(64);
            let c32 = c.const_u32(32);
            let c15 = c.const_u32(15);
            let c6 = c.const_u32(6);
            let c3 = c.const_u32(3);
            let c32_f = c.const_f32(32.0);
            let nb = c.udiv(cols, c256);
            let base = c.iadd(w_off_bytes, c.imul(row, c.imul(nb, c210)));
            // 16 threads per 256-elem superblock (half = sub >> 3, l0 = (sub & 7) * 4)
            let sub = c.band(lid, c15);
            let bi_start = c.shr(lid, c.c4_u);
            let half = c.shr(sub, c.const_u32(3));
            let l0 = c.shl(c.band(sub, c.const_u32(7)), c.c2_u);
            let l_end = c.iadd(l0, c.c4_u);
            let is = c.shr(l0, c.c4_u);
            c.loop_for(bi_start, nb, c.c4_u, |c, bi| {
                let blk = c.iadd(base, c.imul(bi, c210));
                let ql_h = c.iadd(blk, c.imul(half, c64));
                let qh_h = c.iadd(c.iadd(blk, c128), c.imul(half, c32));
                let sc_h = c.iadd(c.iadd(blk, c192), c.imul(half, c.c8_u));
                let d = c.unpack_f16(c.load_w_u16(c.iadd(blk, c208)));
                let x_h = c.iadd(c.imul(bi, c256), c.imul(half, c128));
                let s0 = c.fmul(d, c.i8_to_f(c.load_w_byte(c.iadd(sc_h, is))));
                let s1 = c.fmul(d, c.i8_to_f(c.load_w_byte(c.iadd(sc_h, c.iadd(is, c.c2_u)))));
                let s2 = c.fmul(d, c.i8_to_f(c.load_w_byte(c.iadd(sc_h, c.iadd(is, c.c4_u)))));
                let s3 = c.fmul(d, c.i8_to_f(c.load_w_byte(c.iadd(sc_h, c.iadd(is, c6)))));
                c.loop_for(l0, l_end, c.c1_u, |c, l| {
                    let ql0 = c.load_w_byte(c.iadd(ql_h, l));
                    let ql1 = c.load_w_byte(c.iadd(ql_h, c.iadd(l, c32)));
                    let qh0 = c.load_w_byte(c.iadd(qh_h, l));
                    let q1 = c.fsub(c.u2f(c.bor(c.band(ql0, c15), c.shl(c.band(qh0, c3), c.c4_u))), c32_f);
                    let q2 = c.fsub(c.u2f(c.bor(c.band(ql1, c15), c.shl(c.band(c.shr(qh0, c.c2_u), c3), c.c4_u))), c32_f);
                    let q3 = c.fsub(c.u2f(c.bor(c.shr(ql0, c.c4_u), c.shl(c.band(c.shr(qh0, c.c4_u), c3), c.c4_u))), c32_f);
                    let q4 = c.fsub(c.u2f(c.bor(c.shr(ql1, c.c4_u), c.shl(c.band(c.shr(qh0, c6), c3), c.c4_u))), c32_f);
                    let p0 = c.fmul(c.fmul(s0, q1), c.load_x(c.iadd(x_h, l)));
                    let p1 = c.fmul(c.fmul(s1, q2), c.load_x(c.iadd(x_h, c.iadd(l, c32))));
                    let p2 = c.fmul(c.fmul(s2, q3), c.load_x(c.iadd(x_h, c.iadd(l, c64))));
                    let p3 = c.fmul(c.fmul(s3, q4), c.load_x(c.iadd(x_h, c.iadd(l, c96))));
                    let nv = c.fadd(c.load_f(acc), c.fadd(c.fadd(p0, p1), c.fadd(p2, p3)));
                    c.eb(OP_STORE, &[acc, nv]);
                });
            });
        }
    }

    c.reduce_and_store(lid, wgid, acc);
    c.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_header_and_id_bound_valid() {
        for qt in [
            GgmlType::F32, GgmlType::F16, GgmlType::BF16,
            GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1,
            GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K,
            GgmlType::IQ4NL, GgmlType::IQ4XS,
        ] {
            let words = emit_gemv_spirv(qt);
            assert!(words.len() > 80, "{:?} too short", qt);
            assert_eq!(words[0], SPIRV_MAGIC);
            assert_eq!(words[1], SPIRV_VERSION_1_3);
            assert!(words[3] > 20, "invalid bound for {:?}", qt);
            // Walk instruction lengths to confirm structural integrity
            let mut i = 5usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                assert!(wc >= 1 && i + wc <= words.len(), "{:?} bad word count at {}", qt, i);
                i += wc;
            }
            assert_eq!(i, words.len());
        }
    }
}
