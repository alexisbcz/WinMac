//! Between two group syncs, readers of one shared array can overlap writers
//! of another. Both outer syncs remain, including on loop backedges.
use super::{Module, Op, V};

#[derive(Clone, Copy, PartialEq)]
enum Access {
    None,
    Read(u32),
    Write(u32),
    Unknown,
}

impl Module {
    pub(crate) fn merge_exchange_barriers(&mut self) {
        let Some(&barrier) = self.func_ids.get("dx.op.barrier") else {
            return;
        };
        for b in 0..self.blocks.len() {
            let mut last = None;
            let mut before = Access::Unknown;
            let mut since = Access::Unknown;
            let mut remove = Vec::new();
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                let op = &self.insts[id as usize].op;
                if let Op::Call(f, args) = op {
                    if *f == barrier && args.get(1).and_then(|&v| self.int_value(v)) == Some(9) {
                        if let (Some(mid), Access::Read(a), Access::Write(b)) =
                            (last, before, since)
                        {
                            if a != b {
                                remove.push(mid);
                            }
                        }
                        last = Some(pos);
                        before = since;
                        since = Access::None;
                        continue;
                    }
                }
                if since == Access::Unknown {
                    continue;
                }
                let access = match op {
                    Op::Bin(..)
                    | Op::Cast(..)
                    | Op::Cmp(..)
                    | Op::Select(..)
                    | Op::Extract(..)
                    | Op::Gep(..) => continue,
                    Op::Call(f, _)
                        if matches!(
                            self.funcs[*f as usize].name.as_str(),
                            "dx.op.waveActiveBallot"
                                | "dx.op.unaryBits.i32"
                                | "dx.op.binary.f32"
                                | "dx.op.waveActiveOp.f32"
                        ) =>
                    {
                        continue;
                    }
                    Op::Load(V::Inst(p)) | Op::Store(V::Inst(p), _) => {
                        match self.insts[*p as usize].op {
                            Op::Gep(_, V::Global(g), _) if self.globals[g as usize].space == 3 => {
                                if matches!(op, Op::Load(_)) {
                                    Access::Read(g)
                                } else {
                                    Access::Write(g)
                                }
                            }
                            _ => Access::Unknown,
                        }
                    }
                    _ => Access::Unknown,
                };
                since = if since == Access::None || since == access {
                    access
                } else {
                    Access::Unknown
                };
            }
            if !remove.is_empty() {
                let mut positions = remove.into_iter().peekable();
                let mut pos = 0;
                self.blocks[b].body.retain(|_| {
                    let drop = positions.next_if_eq(&pos).is_some();
                    pos += 1;
                    !drop
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;

    #[test]
    fn exchange_barriers_require_disjoint_arrays_and_matching_fences() {
        for (aliases, middle_mode, remaining) in [(false, 9, 2), (true, 9, 3), (false, 11, 3)] {
            let mut m = Module::default();
            let b = m.new_block();
            let i = m.int(32);
            let void = m.void();
            let ty = m.func_ty(void, vec![i, i]);
            let f = m.function("dx.op.barrier", ty, Some(Attr::NoDuplicate), false);
            let (opcode, mode, mid) = (m.i32(80), m.i32(9), m.i32(middle_mode));
            let arr = m.array(2, i);
            let a = m.global("a", arr, 3);
            let dest = if aliases { a } else { m.global("b", arr, 3) };
            let zero = m.i32(0);
            let p = m.element(b, a, zero);
            let q = m.element(b, dest, zero);
            m.call(b, f, vec![opcode, mode]);
            let x = m.load(b, p);
            m.call(b, f, vec![opcode, mid]);
            m.store(b, q, x);
            m.call(b, f, vec![opcode, mode]);
            m.merge_exchange_barriers();
            let calls = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(..)))
                .count();
            assert_eq!(calls, remaining);
        }
    }
}
