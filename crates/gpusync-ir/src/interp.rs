//! Reference interpreter of the IR (§6.3): test oracle, debug mode, "cpu" backend.
//!
//! Runs the kernel sequentially, element by element, on the arrays' bytes (same
//! representation as on the GPU). Slow, but always available and unambiguous.

use std::collections::HashMap;
use std::sync::{Condvar, Mutex};

use crate::*;

/// Kernel argument: bytes of an array (native order) or scalar value.
pub enum Arg<'a> {
    Array(&'a [u8]),
    Scalar(Const),
    /// `gs.Out` array (explicit mode): written by atomic operations. Raw pointer:
    /// the interpreter is sequential, and the memory belongs to the caller during `run`.
    Writable(*mut u8, usize),
}

enum Flow {
    Normal,
    Break,
    Continue,
    Return(Vec<Const>),
}

/// Runs `kernel` over a grid of `n` threads; `outs[k]` receives `n` values of output `k`.
pub fn run(kernel: &Kernel, n: usize, args: &[Arg], outs: &mut [&mut [u8]]) -> Result<(), String> {
    if args.len() != kernel.params.len() {
        return Err(format!(
            "{} argument(s) expected, {} received",
            kernel.params.len(),
            args.len()
        ));
    }
    if outs.len() != kernel.outputs.len() {
        return Err(format!(
            "{} output(s) expected, {} received",
            kernel.outputs.len(),
            outs.len()
        ));
    }
    if kernel.grid == Grid::Elementwise {
        for (p, a) in kernel.params.iter().zip(args) {
            if let (ParamKind::Array, Arg::Array(bytes)) = (p.kind, a) {
                if bytes.len() < n * p.ty.size() {
                    return Err(format!("array '{}' too short", p.name));
                }
            }
        }
    }
    let scalar = |p: usize| match args.get(p) {
        Some(Arg::Scalar(c)) => match convert(*c, Scalar::I32) {
            Const::I32(v) => v.max(0) as usize,
            _ => 0,
        },
        _ => 0,
    };
    // Block of rows (indexed kernels): first row and output offset.
    let (row0, obase) = match &kernel.grid {
        Grid::Indexed { row0, obase, .. } => (
            scalar(*row0),
            match args.get(*obase) {
                Some(Arg::Scalar(c)) => match convert(*c, Scalar::U32) {
                    Const::U32(v) => v as usize,
                    _ => 0,
                },
                _ => 0,
            },
        ),
        Grid::Elementwise => (0, 0),
    };
    for (o, t) in outs.iter().zip(&kernel.outputs) {
        if o.len() < (obase + n) * t.size() {
            return Err("output array too short".into());
        }
    }
    // Size of the grid axes (indexed kernels).
    let axes: Vec<usize> = match &kernel.grid {
        Grid::Elementwise => vec![],
        Grid::Indexed { axes, .. } => axes
            .iter()
            .map(|p| match args[*p] {
                Arg::Scalar(c) => match convert(c, Scalar::I32) {
                    Const::I32(v) => Ok(v.max(0) as usize),
                    _ => Err("invalid dimension".to_string()),
                },
                _ => Err("invalid dimension".to_string()),
            })
            .collect::<Result<_, _>>()?,
    };
    if let Some(g) = kernel.group {
        return run_groups(kernel, n, args, outs, g as usize, &axes, row0, obase);
    }
    let mut locals: Vec<Const> = kernel.locals.iter().map(|l| zero(l.ty)).collect();
    let mut arrays = private_arrays(kernel);
    for i in 0..n {
        for (a, l) in arrays.iter_mut().zip(&kernel.locals) {
            a.fill(zero(l.ty)); // local arrays zero-filled again for each thread
        }
        let mut st = State {
            kernel,
            args,
            i,
            coords: coords_of(i, &axes, row0),
            locals: &mut locals,
            arrays: &mut arrays,
            lane: 0,
            group: None,
            cell_out: None,
        };
        let values = match st.block(&kernel.body)? {
            Flow::Return(v) => v,
            _ if kernel.outputs.is_empty() => vec![], // explicit mode: no return required
            _ => {
                return Err(format!("kernel '{}' ended without a return", kernel.name));
            }
        };
        for ((v, o), t) in values.into_iter().zip(outs.iter_mut()).zip(&kernel.outputs) {
            let j = i + obase;
            store_as(*t, v, &mut o[j * t.size()..(j + 1) * t.size()]);
        }
    }
    Ok(())
}

struct State<'a, 'b> {
    kernel: &'a Kernel,
    args: &'a [Arg<'a>],
    i: usize,
    coords: Vec<usize>,
    locals: &'b mut Vec<Const>,
    arrays: &'b mut Vec<Vec<Const>>,
    /// Position in the group and shared memory of the group (kernels with `group=`).
    lane: usize,
    group: Option<&'b Group>,
    /// `cells=`: output (address, bytes) and first cell of the thread, for `gs.store`.
    cell_out: Option<CellOut>,
}

/// Output written by `gs.store`: each thread writes only its own cells.
#[derive(Clone, Copy)]
struct CellOut {
    ptr: usize,
    len: usize,
    first: usize,
    stride: usize,
    cells: usize,
}

/// Local arrays private to a thread (shared arrays are in `Group`).
fn private_arrays(kernel: &Kernel) -> Vec<Vec<Const>> {
    kernel
        .locals
        .iter()
        .map(|l| {
            vec![
                zero(l.ty);
                if l.shared {
                    0
                } else {
                    l.len.unwrap_or(0) as usize
                }
            ]
        })
        .collect()
}

/// Coordinates of thread `i` on the grid (first axis offset by `row0`).
fn coords_of(i: usize, axes: &[usize], row0: usize) -> Vec<usize> {
    let mut coords = vec![0usize; axes.len()];
    let mut rest = i;
    for a in (1..axes.len()).rev() {
        coords[a] = rest % axes[a].max(1);
        rest /= axes[a].max(1);
    }
    if !axes.is_empty() {
        coords[0] = rest + row0;
    }
    coords
}

// ───────────────────── groups: shared memory and barriers ─────────────────────

/// Access of a phase (between two barriers) to a shared-memory cell: the writer and the first two
/// distinct readers (enough to name another thread on a conflict).
#[derive(Default)]
struct CellLog {
    writer: Option<usize>,
    readers: [Option<usize>; 2],
}

struct GroupMem {
    /// One array per local (empty if it is not shared).
    arrays: Vec<Vec<Const>>,
    /// Accesses of the current phase, by (local, index).
    log: HashMap<(usize, usize), CellLog>,
}

/// Barrier of the threads of a group, which can be interrupted (a thread's error) and which checks
/// that they all reach it at the same place.
struct Group {
    size: usize,
    index: Mutex<usize>,
    mem: Mutex<GroupMem>,
    state: Mutex<BarrierState>,
    cv: Condvar,
    error: Mutex<Option<String>>,
}

#[derive(Default)]
struct BarrierState {
    arrived: usize,
    generation: u64,
    site: Option<usize>,
    stopped: bool,
}

impl Group {
    fn fail(&self, e: String) {
        let mut err = self.error.lock().unwrap_or_else(|e| e.into_inner());
        if err.is_none() {
            *err = Some(e);
        }
        drop(err);
        self.state.lock().unwrap_or_else(|e| e.into_inner()).stopped = true;
        self.cv.notify_all();
    }

    /// Waits for every thread of the group at barrier `site` (0: end of the group); the last
    /// one to arrive runs `last` before releasing the others. `Err` if the group was interrupted.
    fn wait(&self, site: usize, last: impl FnOnce(&Group)) -> Result<(), ()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.stopped {
            return Err(());
        }
        match st.site {
            None => st.site = Some(site),
            Some(s) if s != site => {
                drop(st);
                self.fail(format!(
                    "group {}: gs.barrier() reached by only some of the threads (a thread of the \
                     group is elsewhere in the kernel) — every thread of a group must go through the \
                     same barriers",
                    *self.index.lock().unwrap_or_else(|e| e.into_inner())
                ));
                return Err(());
            }
            _ => {}
        }
        st.arrived += 1;
        if st.arrived == self.size {
            st.arrived = 0;
            st.site = None;
            st.generation += 1;
            last(self);
            self.cv.notify_all();
            return Ok(());
        }
        let generation = st.generation;
        while st.generation == generation && !st.stopped {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.stopped { Err(()) } else { Ok(()) }
    }

    /// Read (or write if `value`) of `local[idx]` by `lane`, detecting the phase's concurrent
    /// accesses.
    fn access(
        &self,
        k: &Kernel,
        local: usize,
        idx: i64,
        lane: usize,
        value: Option<Const>,
    ) -> Result<Const, String> {
        let mut m = self.mem.lock().unwrap_or_else(|e| e.into_inner());
        let len = m.arrays[local].len();
        let name = &k.locals[local].name;
        if idx < 0 || idx as usize >= len {
            return Err(format!(
                "index {idx} out of bounds for the shared array '{name}' ({len} elements) — thread {lane} of the group"
            ));
        }
        let i = idx as usize;
        let cell = m.log.entry((local, i)).or_default();
        let conflict = |writer: usize, other: usize, both_write: bool| {
            if both_write {
                format!(
                    "concurrent access to {name}[{i}]: threads {} and {} of the group both write it during the \
                     same phase (unpredictable result on a GPU)",
                    writer.min(other),
                    writer.max(other)
                )
            } else {
                format!(
                    "concurrent access to {name}[{i}]: thread {writer} of the group writes it and thread {other} \
                     reads it during the same phase — separate the write and the read with gs.barrier()"
                )
            }
        };
        match value {
            Some(v) => {
                if let Some(w) = cell.writer.filter(|w| *w != lane) {
                    return Err(conflict(lane, w, true));
                }
                if let Some(r) = cell.readers.iter().flatten().find(|r| **r != lane) {
                    return Err(conflict(lane, *r, false));
                }
                cell.writer = Some(lane);
                let ty = k.locals[local].ty;
                m.arrays[local][i] = convert(v, ty);
                Ok(v)
            }
            None => {
                if let Some(w) = cell.writer.filter(|w| *w != lane) {
                    return Err(conflict(w, lane, false));
                }
                match cell.readers {
                    [None, _] => cell.readers[0] = Some(lane),
                    [Some(r), None] if r != lane => cell.readers[1] = Some(lane),
                    _ => {}
                }
                Ok(m.arrays[local][i])
            }
        }
    }
}

/// Pointers shared between the interpreter's threads (each thread writes only its own cells).
struct Shared<T>(T);
unsafe impl<T> Sync for Shared<T> {}
unsafe impl<T> Send for Shared<T> {}

/// Kernel with `group=`: one system thread per position in the group; groups run one
/// after the other, their threads together (real barriers, common shared memory).
#[allow(clippy::too_many_arguments)]
fn run_groups(
    kernel: &Kernel,
    n: usize,
    args: &[Arg],
    outs: &mut [&mut [u8]],
    g: usize,
    axes: &[usize],
    row0: usize,
    obase: usize,
) -> Result<(), String> {
    let c = kernel.cells.max(1) as usize;
    if g == 0 || !n.is_multiple_of(g * c) {
        return Err(format!(
            "{n} cells: not a multiple of a group's tile ({g} threads × {c} cells)"
        ));
    }
    let n = n / c; // threads
    let shared_arrays = |k: &Kernel| -> Vec<Vec<Const>> {
        k.locals
            .iter()
            .map(|l| {
                vec![
                    zero(l.ty);
                    if l.shared {
                        l.len.unwrap_or(0) as usize
                    } else {
                        0
                    }
                ]
            })
            .collect()
    };
    let group = Group {
        size: g,
        index: Mutex::new(0),
        mem: Mutex::new(GroupMem {
            arrays: shared_arrays(kernel),
            log: HashMap::new(),
        }),
        state: Mutex::new(BarrierState::default()),
        cv: Condvar::new(),
        error: Mutex::new(None),
    };
    let out_ptrs: Vec<(usize, usize)> = outs
        .iter_mut()
        .map(|o| (o.as_mut_ptr() as usize, o.len()))
        .collect();
    let shared_args = Shared(args);
    let next_group = |grp: &Group| {
        let mut m = grp.mem.lock().unwrap_or_else(|e| e.into_inner());
        m.arrays = shared_arrays(kernel);
        m.log.clear();
        *grp.index.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    };
    std::thread::scope(|scope| {
        for lane in 0..g {
            let (group, out_ptrs, sa) = (&group, &out_ptrs, &shared_args);
            let next_group = &next_group;
            scope.spawn(move || {
                let args: &[Arg] = sa.0;
                let mut locals: Vec<Const> = kernel.locals.iter().map(|l| zero(l.ty)).collect();
                let mut arrays = private_arrays(kernel);
                for gi in 0..n / g {
                    // First cell of the thread (cells=: tile of g·c cells per group).
                    let i = gi * g * c + lane;
                    for (a, l) in arrays.iter_mut().zip(&kernel.locals) {
                        a.fill(zero(l.ty));
                    }
                    let mut st = State {
                        kernel,
                        args,
                        i,
                        coords: coords_of(i, axes, row0),
                        locals: &mut locals,
                        arrays: &mut arrays,
                        lane,
                        group: Some(group),
                        cell_out: (c > 1).then(|| CellOut {
                            ptr: out_ptrs[0].0,
                            len: out_ptrs[0].1,
                            first: i + obase,
                            stride: g,
                            cells: c,
                        }),
                    };
                    let values = match st.block(&kernel.body) {
                        Ok(Flow::Return(v)) => v,
                        Ok(_) if kernel.outputs.is_empty() || c > 1 => vec![],
                        Ok(_) => {
                            group.fail(format!("kernel '{}' ended without a return", kernel.name));
                            return;
                        }
                        Err(e) => {
                            if !e.is_empty() {
                                group.fail(e);
                            }
                            return;
                        }
                    };
                    for ((v, (p, len)), t) in values.into_iter().zip(out_ptrs).zip(&kernel.outputs)
                    {
                        let j = (i + obase) * t.size();
                        if j + t.size() <= *len {
                            // Distinct cells for each thread.
                            let o = unsafe {
                                std::slice::from_raw_parts_mut((*p as *mut u8).add(j), t.size())
                            };
                            store_as(*t, v, o);
                        }
                    }
                    if group.wait(0, next_group).is_err() {
                        return;
                    }
                }
            });
        }
    });
    match group.error.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn index_of(c: Const) -> i64 {
    match c {
        Const::I32(v) => v as i64,
        Const::U32(v) => v as i64,
        Const::I64(v) => v,
        Const::U64(v) => v.min(i64::MAX as u64) as i64,
        _ => -1,
    }
}

/// Exact value of an integer (or a boolean), for conversions between integers.
fn int_value(c: Const) -> Option<i128> {
    Some(match c {
        Const::Bool(b) => b as i128,
        Const::I32(v) => v as i128,
        Const::U32(v) => v as i128,
        Const::I64(v) => v as i128,
        Const::U64(v) => v as i128,
        _ => return None,
    })
}

impl State<'_, '_> {
    fn block(&mut self, block: &Block) -> Result<Flow, String> {
        for s in block {
            match self.stmt(s)? {
                Flow::Normal => {}
                other => return Ok(other),
            }
        }
        Ok(Flow::Normal)
    }

    fn stmt(&mut self, s: &Stmt) -> Result<Flow, String> {
        match s {
            Stmt::Assign { local, value } => {
                self.locals[*local] = self.eval(value)?;
                Ok(Flow::Normal)
            }
            Stmt::If {
                cond,
                then,
                otherwise,
            } => {
                if as_bool(self.eval(cond)?) {
                    self.block(then)
                } else {
                    self.block(otherwise)
                }
            }
            Stmt::For {
                var,
                start,
                stop,
                step,
                body,
            } => {
                // As in Python: a hidden counter drives the loop; the variable gets its value
                // on each iteration (changing it in the body does not change the iteration) and keeps the
                // last one after the loop (unchanged if there was no iteration).
                let (start, stop, step) = (self.eval(start)?, self.eval(stop)?, self.eval(step)?);
                let mut it = start;
                loop {
                    let go = (gt(step, zero(step.ty())) && lt(it, stop))
                        || (lt(step, zero(step.ty())) && gt(it, stop));
                    if !go {
                        break;
                    }
                    self.locals[*var] = it;
                    match self.block(body)? {
                        Flow::Break => break,
                        Flow::Return(r) => return Ok(Flow::Return(r)),
                        Flow::Normal | Flow::Continue => {}
                    }
                    it = arith(BinOp::Add, it, step);
                }
                Ok(Flow::Normal)
            }
            Stmt::While { cond, body } => {
                while as_bool(self.eval(cond)?) {
                    match self.block(body)? {
                        Flow::Break => break,
                        Flow::Return(r) => return Ok(Flow::Return(r)),
                        Flow::Normal | Flow::Continue => {}
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::Barrier => {
                let Some(g) = self.group else {
                    return Err("gs.barrier() outside a kernel with group=".into());
                };
                let site = s as *const Stmt as usize;
                g.wait(site, |g| {
                    g.mem.lock().unwrap_or_else(|e| e.into_inner()).log.clear()
                })
                .map_err(|_| String::new())?; // interrupted: the error is already recorded
                Ok(Flow::Normal)
            }
            Stmt::MatMul { c, a, b, m, n, k } => {
                let Some(g) = self.group else {
                    return Err("gs.matmul_u8 outside a kernel with group=".into());
                };
                let site = s as *const Stmt as usize;
                let (c, a, b) = (*c, *a, *b);
                let (m, n, k) = (*m as usize, *n as usize, *k as usize);
                // Collective: the last thread to arrive computes the whole product, then all resume.
                g.wait(site, |g| {
                    let mut mem = g.mem.lock().unwrap_or_else(|e| e.into_inner());
                    let word = |v: Const| match v {
                        Const::U32(x) => x,
                        Const::I32(x) => x as u32,
                        _ => 0,
                    };
                    let kw = k / 4;
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = word(mem.arrays[c][i * n + j]);
                            for t in 0..kw {
                                let (x, y) = (
                                    word(mem.arrays[a][i * kw + t]),
                                    word(mem.arrays[b][j * kw + t]),
                                );
                                for byte in 0..4 {
                                    let (p, q) = ((x >> (8 * byte)) & 255, (y >> (8 * byte)) & 255);
                                    acc = acc.wrapping_add(p * q);
                                }
                            }
                            mem.arrays[c][i * n + j] = Const::U32(acc);
                        }
                    }
                    mem.log.clear();
                })
                .map_err(|_| String::new())?;
                Ok(Flow::Normal)
            }
            Stmt::Store { k, value } => {
                let Some(co) = self.cell_out else {
                    return Err("gs.store outside a kernel with cells=".into());
                };
                let kk = index_of(self.eval(k)?);
                if kk < 0 || kk as usize >= co.cells {
                    return Err(format!(
                        "gs.store: cell {kk} outside 0…{} (cells={})",
                        co.cells - 1,
                        co.cells
                    ));
                }
                let t = self.kernel.outputs[0];
                let v = convert(self.eval(value)?, t);
                let j = (co.first + kk as usize * co.stride) * t.size();
                if j + t.size() <= co.len {
                    // Cells belonging to this thread.
                    let o = unsafe {
                        std::slice::from_raw_parts_mut((co.ptr as *mut u8).add(j), t.size())
                    };
                    store_as(t, v, o);
                }
                Ok(Flow::Normal)
            }
            Stmt::Break => Ok(Flow::Break),
            Stmt::Continue => Ok(Flow::Continue),
            Stmt::LocalStore {
                local,
                index,
                value,
            } => {
                let (idx, v) = (index_of(self.eval(index)?), self.eval(value)?);
                if self.kernel.locals[*local].shared {
                    let g = self.group.ok_or("gs.shared outside a kernel with group=")?;
                    g.access(self.kernel, *local, idx, self.lane, Some(v))?;
                    return Ok(Flow::Normal);
                }
                let len = self.arrays[*local].len();
                if idx < 0 || idx as usize >= len {
                    return Err(format!(
                        "index {idx} out of bounds for the local array '{}' ({len} elements)",
                        self.kernel.locals[*local].name
                    ));
                }
                self.arrays[*local][idx as usize] = convert(v, self.kernel.locals[*local].ty);
                Ok(Flow::Normal)
            }
            Stmt::Atomic {
                op,
                param,
                index,
                in_bounds,
                value,
                err,
                code,
                result,
            } => {
                let idx = self.eval_index(index)?;
                let ok = as_bool(self.eval(in_bounds)?);
                let ty = self.kernel.params[*param].ty;
                let v = convert(self.eval(value)?, ty);
                let cell = |a: &Arg, i: usize, size: usize| -> Result<*mut u8, String> {
                    match a {
                        Arg::Writable(p, bytes) if (i + 1) * size <= *bytes => {
                            Ok(unsafe { p.add(i * size) })
                        }
                        _ => Err("invalid gs.Out array".into()),
                    }
                };
                if ok && idx >= 0 {
                    let c = cell(&self.args[*param], idx as usize, ty.size())?;
                    let cur = load(ty, unsafe { std::slice::from_raw_parts(c, ty.size()) });
                    let new = match op {
                        AtomicOp::Add => arith(BinOp::Add, cur, v),
                        AtomicOp::Min => intrinsic(Intrinsic::Min, &[cur, v]),
                        AtomicOp::Max => intrinsic(Intrinsic::Max, &[cur, v]),
                        AtomicOp::Write => v,
                        AtomicOp::Or => arith(BinOp::BitOr, cur, v),
                        AtomicOp::And => arith(BinOp::BitAnd, cur, v),
                    };
                    store(new, unsafe { std::slice::from_raw_parts_mut(c, ty.size()) });
                    if let Some(l) = result {
                        self.locals[*l] = cur;
                    }
                } else {
                    if let Some(l) = result {
                        self.locals[*l] = convert(Const::I32(0), ty);
                    }
                    // Nothing is written; the rejected write is reported (as on a GPU).
                    let e0 = cell(&self.args[*err], 0, 4)?;
                    let e1 = cell(&self.args[*err], 1, 4)?;
                    unsafe {
                        let prev = u32::from_ne_bytes(*(e0 as *const [u8; 4]));
                        if *code > prev {
                            *(e0 as *mut [u8; 4]) = code.to_ne_bytes();
                        }
                        *(e1 as *mut [u8; 4]) = (idx as u32).to_ne_bytes();
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::Return(es) => {
                let mut vals = Vec::with_capacity(es.len());
                for (e, t) in es.iter().zip(&self.kernel.outputs) {
                    vals.push(convert(self.eval(e)?, *t));
                }
                Ok(Flow::Return(vals))
            }
        }
    }

    /// Flattened index of an array, computed in 64 bits (sums and products of indices and
    /// dimensions): never overflows, even beyond 2³¹ elements.
    fn eval_index(&mut self, e: &Expr) -> Result<i64, String> {
        Ok(match &e.kind {
            ExprKind::Binary(op @ (BinOp::Add | BinOp::Sub | BinOp::Mul), a, b) => {
                let (x, y) = (self.eval_index(a)?, self.eval_index(b)?);
                match op {
                    BinOp::Add => x.wrapping_add(y),
                    BinOp::Sub => x.wrapping_sub(y),
                    _ => x.wrapping_mul(y),
                }
            }
            _ => index_of(self.eval(e)?),
        })
    }

    fn eval(&mut self, e: &Expr) -> Result<Const, String> {
        Ok(match &e.kind {
            ExprKind::GridIndex(a) => Const::I32(self.coords[*a] as i32),
            ExprKind::Load(p, index) => {
                let idx = self.eval_index(index)?;
                let Arg::Array(bytes) = &self.args[*p] else {
                    return Err("indexed read of a scalar".into());
                };
                let ty = self.kernel.params[*p].ty;
                let len = bytes.len() / ty.size();
                if idx < 0 || idx as usize >= len {
                    return Err(format!(
                        "index {idx} out of bounds for '{}' ({len} elements) — thread {}",
                        self.kernel.params[*p].name, self.i
                    ));
                }
                let o = idx as usize * ty.size();
                load(ty, &bytes[o..o + ty.size()])
            }
            ExprKind::LocalLoad(l, index) if self.kernel.locals[*l].shared => {
                let idx = index_of(self.eval(index)?);
                let g = self.group.ok_or("gs.shared outside a kernel with group=")?;
                g.access(self.kernel, *l, idx, self.lane, None)?
            }
            ExprKind::Lane => Const::I32(self.lane as i32),
            ExprKind::LocalLoad(l, index) => {
                let idx = index_of(self.eval(index)?);
                let len = self.arrays[*l].len();
                if idx < 0 || idx as usize >= len {
                    return Err(format!(
                        "index {idx} out of bounds for the local array '{}' ({len} elements)",
                        self.kernel.locals[*l].name
                    ));
                }
                self.arrays[*l][idx as usize]
            }
            ExprKind::Const(c) => *c,
            ExprKind::Local(l) => self.locals[*l],
            ExprKind::Param(p) => match &self.args[*p] {
                Arg::Scalar(c) => convert(*c, self.kernel.params[*p].ty),
                Arg::Array(bytes) => {
                    let ty = self.kernel.params[*p].ty;
                    load(ty, &bytes[self.i * ty.size()..(self.i + 1) * ty.size()])
                }
                Arg::Writable(..) => return Err("read of a gs.Out array".into()),
            },
            ExprKind::Unary(op, a) => {
                let a = self.eval(a)?;
                match (op, a) {
                    (UnOp::Not, c) => Const::Bool(!as_bool(c)),
                    (UnOp::Neg, Const::I32(v)) => Const::I32(v.wrapping_neg()),
                    (UnOp::Neg, Const::U32(v)) => Const::U32(v.wrapping_neg()),
                    (UnOp::Neg, Const::F32(v)) => Const::F32(-v),
                    (UnOp::Neg, Const::F64(v)) => Const::F64(-v),
                    (UnOp::Neg, Const::I64(v)) => Const::I64(v.wrapping_neg()),
                    (UnOp::Neg, Const::U64(v)) => Const::U64(v.wrapping_neg()),
                    (UnOp::Neg, Const::Bool(_)) => return Err("negation of a boolean".into()),
                    (UnOp::BitNot, Const::I32(v)) => Const::I32(!v),
                    (UnOp::BitNot, Const::U32(v)) => Const::U32(!v),
                    (UnOp::BitNot, Const::I64(v)) => Const::I64(!v),
                    (UnOp::BitNot, Const::U64(v)) => Const::U64(!v),
                    (UnOp::BitNot, _) => return Err("~ on a non-integer value".into()),
                }
            }
            ExprKind::Binary(op, a, b) => {
                let (a, b) = (self.eval(a)?, self.eval(b)?);
                match op {
                    BinOp::And => Const::Bool(as_bool(a) && as_bool(b)),
                    BinOp::Or => Const::Bool(as_bool(a) || as_bool(b)),
                    _ => arith(*op, a, b),
                }
            }
            ExprKind::Compare(op, a, b) => {
                let (a, b) = (self.eval(a)?, self.eval(b)?);
                Const::Bool(match op {
                    CmpOp::Eq => eq(a, b),
                    CmpOp::Ne => !eq(a, b),
                    CmpOp::Lt => lt(a, b),
                    CmpOp::Le => lt(a, b) || eq(a, b),
                    CmpOp::Gt => gt(a, b),
                    CmpOp::Ge => gt(a, b) || eq(a, b),
                })
            }
            ExprKind::Select(c, a, b) => {
                let (c, a, b) = (self.eval(c)?, self.eval(a)?, self.eval(b)?);
                if as_bool(c) { a } else { b }
            }
            ExprKind::Call(f, args) => {
                let vals = args
                    .iter()
                    .map(|a| self.eval(a))
                    .collect::<Result<Vec<_>, _>>()?;
                intrinsic(*f, &vals)
            }
            ExprKind::Cast(a) => convert(self.eval(a)?, e.ty),
            ExprKind::Bitcast(a) => {
                let v = self.eval(a)?;
                let mut b = [0u8; 8];
                let n = e.ty.size();
                store(v, &mut b[..n]);
                load(e.ty, &b[..n])
            }
        })
    }
}

pub fn zero(ty: Scalar) -> Const {
    match ty.compute() {
        Scalar::Bool => Const::Bool(false),
        Scalar::I32 => Const::I32(0),
        Scalar::U32 => Const::U32(0),
        Scalar::F32 => Const::F32(0.0),
        Scalar::F64 => Const::F64(0.0),
        Scalar::I64 => Const::I64(0),
        Scalar::U64 => Const::U64(0),
        Scalar::F16 | Scalar::BF16 => unreachable!(),
    }
}

fn as_bool(c: Const) -> bool {
    match c {
        Const::Bool(b) => b,
        Const::I32(v) => v != 0,
        Const::U32(v) => v != 0,
        Const::F32(v) => v != 0.0,
        Const::F64(v) => v != 0.0,
        Const::I64(v) => v != 0,
        Const::U64(v) => v != 0,
    }
}

/// Type conversion, as in C: integer → integer by bit truncation (exact, also in 64 bits);
/// float → integer: truncation toward 0, saturated.
pub fn convert(c: Const, to: Scalar) -> Const {
    // 16-bit storage types: values are f32 (rounded only when stored, see `store_as`).
    let to = to.compute();
    if c.ty() == to {
        return c;
    }
    if to == Scalar::Bool {
        return Const::Bool(as_bool(c));
    }
    if let Some(v) = int_value(c) {
        return match to {
            Scalar::I32 => Const::I32(v as i32),
            Scalar::U32 => Const::U32(v as u32),
            Scalar::I64 => Const::I64(v as i64),
            Scalar::U64 => Const::U64(v as u64),
            Scalar::F32 => Const::F32(v as f32),
            Scalar::F64 => Const::F64(v as f64),
            Scalar::Bool | Scalar::F16 | Scalar::BF16 => unreachable!(),
        };
    }
    let f = match c {
        Const::F32(v) => v as f64,
        Const::F64(v) => v,
        _ => 0.0,
    };
    match to {
        Scalar::I32 => Const::I32(f as i32),
        Scalar::U32 => Const::U32(f as u32),
        Scalar::I64 => Const::I64(f as i64),
        Scalar::U64 => Const::U64(f as u64),
        Scalar::F32 => Const::F32(f as f32),
        Scalar::F64 => Const::F64(f),
        Scalar::Bool | Scalar::F16 | Scalar::BF16 => unreachable!(),
    }
}

fn eq(a: Const, b: Const) -> bool {
    match (a, b) {
        (Const::Bool(x), Const::Bool(y)) => x == y,
        (Const::I32(x), Const::I32(y)) => x == y,
        (Const::U32(x), Const::U32(y)) => x == y,
        (Const::F32(x), Const::F32(y)) => x == y,
        (Const::F64(x), Const::F64(y)) => x == y,
        (Const::I64(x), Const::I64(y)) => x == y,
        (Const::U64(x), Const::U64(y)) => x == y,
        _ => false,
    }
}

fn lt(a: Const, b: Const) -> bool {
    match (a, b) {
        (Const::I32(x), Const::I32(y)) => x < y,
        (Const::U32(x), Const::U32(y)) => x < y,
        (Const::F32(x), Const::F32(y)) => x < y,
        (Const::F64(x), Const::F64(y)) => x < y,
        (Const::I64(x), Const::I64(y)) => x < y,
        (Const::U64(x), Const::U64(y)) => x < y,
        (Const::Bool(x), Const::Bool(y)) => !x & y,
        _ => false,
    }
}

fn gt(a: Const, b: Const) -> bool {
    lt(b, a)
}

fn arith(op: BinOp, a: Const, b: Const) -> Const {
    match (a, b) {
        (Const::I32(x), Const::I32(y)) => Const::I32(match op {
            BinOp::FloorDiv | BinOp::Div => floordiv_i32(x, y),
            BinOp::Mod => mod_i32(x, y),
            BinOp::Shr => shr_signed(x as i64, y as u32 as u64, 32) as i32,
            _ => int_op(op, x as u32 as u64, y as u32 as u64, 32) as u32 as i32,
        }),
        (Const::U32(x), Const::U32(y)) => Const::U32(match op {
            BinOp::FloorDiv | BinOp::Div => x.checked_div(y).unwrap_or(0),
            BinOp::Mod => x.checked_rem(y).unwrap_or(0),
            _ => int_op(op, x as u64, y as u64, 32) as u32,
        }),
        (Const::I64(x), Const::I64(y)) => Const::I64(match op {
            BinOp::FloorDiv | BinOp::Div => floordiv_i64(x, y),
            BinOp::Mod => mod_i64(x, y),
            BinOp::Shr => shr_signed(x, y as u64, 64),
            _ => int_op(op, x as u64, y as u64, 64) as i64,
        }),
        (Const::U64(x), Const::U64(y)) => Const::U64(match op {
            BinOp::FloorDiv | BinOp::Div => x.checked_div(y).unwrap_or(0),
            BinOp::Mod => x.checked_rem(y).unwrap_or(0),
            _ => int_op(op, x, y, 64),
        }),
        (Const::F32(x), Const::F32(y)) => Const::F32(match op {
            BinOp::Add => x + y,
            BinOp::Sub => x - y,
            BinOp::Mul => x * y,
            BinOp::Div => x / y,
            BinOp::FloorDiv => (x / y).floor(),
            BinOp::Mod => mod_f32(x, y),
            BinOp::Pow => x.powf(y),
            _ => 0.0,
        }),
        (Const::F64(x), Const::F64(y)) => Const::F64(match op {
            BinOp::Add => x + y,
            BinOp::Sub => x - y,
            BinOp::Mul => x * y,
            BinOp::Div => x / y,
            BinOp::FloorDiv => (x / y).floor(),
            BinOp::Mod => mod_f64(x, y),
            BinOp::Pow => x.powf(y),
            _ => 0.0,
        }),
        _ => a, // inconsistent types: rejected by the frontend
    }
}

/// Integer operations shared by signed and unsigned types, on the bits (width `w`), the
/// result being truncated by the caller: +, −, ×, &, |, ^, << (and logical >>).
fn int_op(op: BinOp, x: u64, y: u64, w: u32) -> u64 {
    match op {
        BinOp::Add => x.wrapping_add(y),
        BinOp::Sub => x.wrapping_sub(y),
        BinOp::Mul => x.wrapping_mul(y),
        BinOp::BitAnd => x & y,
        BinOp::BitOr => x | y,
        BinOp::BitXor => x ^ y,
        BinOp::Shl if y < w as u64 => x << y,
        BinOp::Shr if y < w as u64 => (x & mask(w)) >> y,
        _ => 0,
    }
}

fn mask(w: u32) -> u64 {
    if w == 64 { u64::MAX } else { (1u64 << w) - 1 }
}

/// Arithmetic `>>`: beyond the width, 0 or −1 depending on the sign (as in Python).
fn shr_signed(x: i64, y: u64, w: u32) -> i64 {
    if y < w as u64 {
        x >> y
    } else if x < 0 {
        -1
    } else {
        0
    }
}

/// High half of the full product (`gs.mulhi`).
fn mulhi(a: Const, b: Const) -> Const {
    match (a, b) {
        (Const::I32(x), Const::I32(y)) => Const::I32(((x as i64 * y as i64) >> 32) as i32),
        (Const::U32(x), Const::U32(y)) => Const::U32(((x as u64 * y as u64) >> 32) as u32),
        (Const::I64(x), Const::I64(y)) => Const::I64(((x as i128 * y as i128) >> 64) as i64),
        (Const::U64(x), Const::U64(y)) => Const::U64(((x as u128 * y as u128) >> 64) as u64),
        _ => a,
    }
}

fn intrinsic(f: Intrinsic, v: &[Const]) -> Const {
    use Intrinsic::*;
    if matches!(f, RandU32 | Rand | RandN) {
        let w: Vec<u32> = v
            .iter()
            .map(|c| match convert(*c, Scalar::U32) {
                Const::U32(x) => x,
                _ => 0,
            })
            .collect();
        let r = crate::philox4x32([w[0], w[1]], [w[2], w[3], w[4], w[5]]);
        return match f {
            RandU32 => Const::U32(r[0]),
            Rand => Const::F32(crate::uniform_f32(r[0])),
            _ => Const::F32(crate::normal_f32(r[0], r[1])),
        };
    }
    match (f, v) {
        (MulHi, [a, b]) => mulhi(*a, *b),
        (PopCount, [Const::I32(x)]) => Const::I32(x.count_ones() as i32),
        (PopCount, [Const::U32(x)]) => Const::U32(x.count_ones()),
        (PopCount, [Const::I64(x)]) => Const::I64(x.count_ones() as i64),
        (PopCount, [Const::U64(x)]) => Const::U64(x.count_ones() as u64),
        (Clz, [Const::I32(x)]) => Const::I32(x.leading_zeros() as i32),
        (Clz, [Const::U32(x)]) => Const::U32(x.leading_zeros()),
        (Clz, [Const::I64(x)]) => Const::I64(x.leading_zeros() as i64),
        (Clz, [Const::U64(x)]) => Const::U64(x.leading_zeros() as u64),
        (Ctz, [Const::I32(x)]) => Const::I32(x.trailing_zeros() as i32),
        (Ctz, [Const::U32(x)]) => Const::U32(x.trailing_zeros()),
        (Ctz, [Const::I64(x)]) => Const::I64(x.trailing_zeros() as i64),
        (Ctz, [Const::U64(x)]) => Const::U64(x.trailing_zeros() as u64),
        (Abs, [Const::I32(x)]) => Const::I32(x.wrapping_abs()),
        (Abs, [Const::U32(x)]) => Const::U32(*x),
        (Min, [Const::I32(x), Const::I32(y)]) => Const::I32(*x.min(y)),
        (Max, [Const::I32(x), Const::I32(y)]) => Const::I32(*x.max(y)),
        (Min, [Const::U32(x), Const::U32(y)]) => Const::U32(*x.min(y)),
        (Max, [Const::U32(x), Const::U32(y)]) => Const::U32(*x.max(y)),
        (Abs, [Const::I64(x)]) => Const::I64(x.wrapping_abs()),
        (Abs, [Const::U64(x)]) => Const::U64(*x),
        (Min, [Const::I64(x), Const::I64(y)]) => Const::I64(*x.min(y)),
        (Max, [Const::I64(x), Const::I64(y)]) => Const::I64(*x.max(y)),
        (Min, [Const::U64(x), Const::U64(y)]) => Const::U64(*x.min(y)),
        (Max, [Const::U64(x), Const::U64(y)]) => Const::U64(*x.max(y)),
        (_, [Const::F32(x)]) => Const::F32(f32_1(f, *x)),
        (_, [Const::F64(x)]) => Const::F64(f64_1(f, *x)),
        (_, [Const::F32(x), Const::F32(y)]) => Const::F32(match f {
            Min => x.min(*y),
            Max => x.max(*y),
            Pow => x.powf(*y),
            _ => x.atan2(*y),
        }),
        (_, [Const::F64(x), Const::F64(y)]) => Const::F64(match f {
            Min => x.min(*y),
            Max => x.max(*y),
            Pow => x.powf(*y),
            _ => x.atan2(*y),
        }),
        _ => v.first().copied().unwrap_or(Const::F32(0.0)),
    }
}

macro_rules! unary_float {
    ($name:ident, $t:ty, $erf:path) => {
        fn $name(f: Intrinsic, x: $t) -> $t {
            use Intrinsic::*;
            match f {
                Erf => $erf(x),
                Log1p => x.ln_1p(),
                Expm1 => x.exp_m1(),
                Rsqrt => 1.0 / x.sqrt(),
                Sqrt => x.sqrt(),
                Exp => x.exp(),
                Exp2 => x.exp2(),
                Log => x.ln(),
                Log2 => x.log2(),
                Sin => x.sin(),
                Cos => x.cos(),
                Tan => x.tan(),
                Tanh => x.tanh(),
                Floor => x.floor(),
                Ceil => x.ceil(),
                Abs => x.abs(),
                _ => x,
            }
        }
    };
}
unary_float!(f32_1, f32, libm::erff);
unary_float!(f64_1, f64, libm::erf);

pub fn load(ty: Scalar, b: &[u8]) -> Const {
    match ty {
        Scalar::Bool => Const::Bool(b[0] != 0),
        Scalar::I32 => Const::I32(i32::from_ne_bytes(b[..4].try_into().unwrap())),
        Scalar::U32 => Const::U32(u32::from_ne_bytes(b[..4].try_into().unwrap())),
        Scalar::F32 => Const::F32(f32::from_ne_bytes(b[..4].try_into().unwrap())),
        Scalar::F64 => Const::F64(f64::from_ne_bytes(b[..8].try_into().unwrap())),
        Scalar::I64 => Const::I64(i64::from_ne_bytes(b[..8].try_into().unwrap())),
        Scalar::U64 => Const::U64(u64::from_ne_bytes(b[..8].try_into().unwrap())),
        Scalar::F16 => Const::F32(crate::f16_to_f32(u16::from_ne_bytes(
            b[..2].try_into().unwrap(),
        ))),
        Scalar::BF16 => Const::F32(crate::bf16_to_f32(u16::from_ne_bytes(
            b[..2].try_into().unwrap(),
        ))),
    }
}

/// Stores `c` as an element of an array of type `ty` (f16 / bf16: f32 value rounded to nearest even).
pub fn store_as(ty: Scalar, c: Const, out: &mut [u8]) {
    let bits = match (ty, convert(c, ty)) {
        (Scalar::F16, Const::F32(v)) => crate::f32_to_f16(v),
        (Scalar::BF16, Const::F32(v)) => crate::f32_to_bf16(v),
        (_, c) => return store(c, out),
    };
    out[..2].copy_from_slice(&bits.to_ne_bytes());
}

pub fn store(c: Const, out: &mut [u8]) {
    match c {
        Const::Bool(v) => out[0] = v as u8,
        Const::I32(v) => out.copy_from_slice(&v.to_ne_bytes()),
        Const::U32(v) => out.copy_from_slice(&v.to_ne_bytes()),
        Const::F32(v) => out.copy_from_slice(&v.to_ne_bytes()),
        Const::F64(v) => out.copy_from_slice(&v.to_ne_bytes()),
        Const::I64(v) => out.copy_from_slice(&v.to_ne_bytes()),
        Const::U64(v) => out.copy_from_slice(&v.to_ne_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn ret(e: Expr) -> Stmt {
        Stmt::Return(vec![e])
    }

    fn e(ty: Scalar, kind: ExprKind) -> Expr {
        Expr { ty, kind }
    }

    /// `def k(x: f32[:], s: f32) -> f32[:]: acc = 0.0; for i in range(3): acc += x * s; return acc if x > 0 else -1.0`
    fn sample() -> Kernel {
        let x = || Box::new(e(Scalar::F32, ExprKind::Param(0)));
        let acc = || Box::new(e(Scalar::F32, ExprKind::Local(0)));
        Kernel {
            name: "k".into(),
            params: vec![
                Param {
                    name: "x".into(),
                    kind: ParamKind::Array,
                    ty: Scalar::F32,
                    dims: vec![],
                    hidden: false,
                },
                Param {
                    name: "s".into(),
                    kind: ParamKind::Scalar,
                    ty: Scalar::F32,
                    dims: vec![],
                    hidden: false,
                },
            ],
            outputs: vec![Scalar::F32],
            grid: Grid::Elementwise,
            group: None,
            cells: 1,
            native_wgsl: None,
            native_msl: None,
            native_writes: Vec::new(),
            locals: vec![
                Local {
                    name: "acc".into(),
                    ty: Scalar::F32,
                    len: None,
                    shared: false,
                },
                Local {
                    name: "i".into(),
                    ty: Scalar::I32,
                    len: None,
                    shared: false,
                },
            ],
            body: vec![
                Stmt::Assign {
                    local: 0,
                    value: e(Scalar::F32, ExprKind::Const(Const::F32(0.0))),
                },
                Stmt::For {
                    var: 1,
                    start: e(Scalar::I32, ExprKind::Const(Const::I32(0))),
                    stop: e(Scalar::I32, ExprKind::Const(Const::I32(3))),
                    step: e(Scalar::I32, ExprKind::Const(Const::I32(1))),
                    body: vec![Stmt::Assign {
                        local: 0,
                        value: e(
                            Scalar::F32,
                            ExprKind::Binary(
                                BinOp::Add,
                                acc(),
                                Box::new(e(
                                    Scalar::F32,
                                    ExprKind::Binary(
                                        BinOp::Mul,
                                        x(),
                                        Box::new(e(Scalar::F32, ExprKind::Param(1))),
                                    ),
                                )),
                            ),
                        ),
                    }],
                },
                ret(e(
                    Scalar::F32,
                    ExprKind::Select(
                        Box::new(e(
                            Scalar::Bool,
                            ExprKind::Compare(
                                CmpOp::Gt,
                                x(),
                                Box::new(e(Scalar::F32, ExprKind::Const(Const::F32(0.0)))),
                            ),
                        )),
                        acc(),
                        Box::new(e(Scalar::F32, ExprKind::Const(Const::F32(-1.0)))),
                    ),
                )),
            ],
        }
    }

    #[test]
    fn runs_loop_and_ternary() {
        let k = sample();
        let xs: Vec<u8> = [1.0f32, -2.0, 0.5]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let mut out = [0u8; 12];
        run(
            &k,
            3,
            &[Arg::Array(&xs), Arg::Scalar(Const::F32(2.0))],
            &mut [&mut out[..]],
        )
        .unwrap();
        let got: Vec<f32> = out
            .chunks(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, vec![6.0, -1.0, 3.0]);
        assert!(!k.requirements().f64);
    }

    #[test]
    fn range_like_python() {
        // range(5, 0, -2) → 5, 3, 1; zero step → no iteration (instead of an infinite loop).
        for (start, stop, step, expected) in
            [(5, 0, -2, 3), (0, 5, 1, 5), (0, 5, 0, 0), (3, 3, 1, 0)]
        {
            let c = |v| e(Scalar::I32, ExprKind::Const(Const::I32(v)));
            let k = Kernel {
                name: "r".into(),
                params: vec![],
                outputs: vec![Scalar::I32],
                grid: Grid::Elementwise,
                group: None,
                cells: 1,
                native_wgsl: None,
                native_msl: None,
                native_writes: Vec::new(),
                locals: vec![
                    Local {
                        name: "n".into(),
                        ty: Scalar::I32,
                        len: None,
                        shared: false,
                    },
                    Local {
                        name: "i".into(),
                        ty: Scalar::I32,
                        len: None,
                        shared: false,
                    },
                ],
                body: vec![
                    Stmt::Assign {
                        local: 0,
                        value: c(0),
                    },
                    Stmt::For {
                        var: 1,
                        start: c(start),
                        stop: c(stop),
                        step: c(step),
                        body: vec![Stmt::Assign {
                            local: 0,
                            value: e(
                                Scalar::I32,
                                ExprKind::Binary(
                                    BinOp::Add,
                                    Box::new(e(Scalar::I32, ExprKind::Local(0))),
                                    Box::new(c(1)),
                                ),
                            ),
                        }],
                    },
                    ret(e(Scalar::I32, ExprKind::Local(0))),
                ],
            };
            let mut out = [0u8; 4];
            run(&k, 1, &[], &mut [&mut out[..]]).unwrap();
            assert_eq!(
                i32::from_ne_bytes(out),
                expected,
                "range({start}, {stop}, {step})"
            );
        }
    }
}
