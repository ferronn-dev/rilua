//! Criterion benchmarks comparing the stack-style native API (`RustFn`)
//! with the scoped handle API (`rilua::scope`).
//!
//! Run with: `cargo bench --bench scope`
//!
//! Each `native_call/*` benchmark runs a preloaded Lua loop of 10,000
//! calls into a native function, so results are per 10k calls.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use rilua::scope::{Function as SFunction, Global, LuaStr, Table as STable};
use rilua::vm::state::LuaState;
use rilua::vm::value::Val;
use rilua::{Function, Lua, LuaApiMut, LuaResult, StdLib};

const CALLS: usize = 10_000;

/// Registers a set of benchmark natives in a state.
type Register = fn(&mut Lua);

/// Compiles `body` (which may use `N`) into a function kept alive as a
/// global, so each iteration only pays for running it.
fn prepare(lua: &mut Lua, body: &str) -> Function {
    let src = format!("local N = {CALLS}\n{body}");
    let f = lua.load(&src).expect("compile");
    lua.set_global_val("__bench_fn", Val::Function(f.gc_ref()))
        .expect("anchor");
    f
}

fn run(lua: &mut Lua, f: Function) {
    black_box(lua.call_function(&f, &[]).expect("run"));
}

// ---------------------------------------------------------------------------
// Stack-style natives (the existing RustFn convention)
// ---------------------------------------------------------------------------

fn stack_add(state: &mut LuaState) -> LuaResult<u32> {
    let a = state.check_number(1)?;
    let b = state.check_number(2)?;
    state.push_number(a + b);
    Ok(1)
}

fn stack_tlen(state: &mut LuaState) -> LuaResult<u32> {
    let Val::Table(t) = state.stack_get(state.base) else {
        return Err(state.type_error(1, "table"));
    };
    let n = state
        .gc
        .tables
        .get(t)
        .map_or(0, |t| t.len(&state.gc.string_arena));
    state.push_number(n as f64);
    Ok(1)
}

fn stack_slen(state: &mut LuaState) -> LuaResult<u32> {
    let s = state.check_string(1)?;
    state.push_number(s.len() as f64);
    Ok(1)
}

fn stack_newt(state: &mut LuaState) -> LuaResult<u32> {
    let x = state.check_number(1)?;
    let t = state
        .gc
        .alloc_table(rilua::vm::table::Table::with_sizes(1, 0));
    let tbl = rilua::Table::from_gc_ref(t);
    tbl.raw_set(state, Val::Num(1.0), Val::Num(x))?;
    state.push(Val::Table(t));
    Ok(1)
}

fn stack_apply(state: &mut LuaState) -> LuaResult<u32> {
    let f = state.stack_get(state.base);
    let x = state.check_number(2)?;
    let call_base = state.top;
    state.ensure_stack(call_base + 3);
    state.stack_set(call_base, f);
    state.stack_set(call_base + 1, Val::Num(x));
    state.top = call_base + 2;
    state.call_function(call_base, 1)?;
    let r = state.stack_get(call_base);
    state.top = call_base;
    let Val::Num(r) = r else {
        return Err(rilua::runtime_error("number expected"));
    };
    state.push_number(r + 1.0);
    Ok(1)
}

fn register_stack(lua: &mut Lua) {
    lua.register_function("add", stack_add).unwrap();
    lua.register_function("tlen", stack_tlen).unwrap();
    lua.register_function("slen", stack_slen).unwrap();
    lua.register_function("newt", stack_newt).unwrap();
    lua.register_function("apply", stack_apply).unwrap();
}

fn static_add<'s>(cx: &mut rilua::scope::Scope<'s>) -> LuaResult<rilua::scope::Rets<'s>> {
    let (a, b): (f64, f64) = cx.args()?;
    Ok(cx.ret(a + b))
}

fn static_tlen<'s>(cx: &mut rilua::scope::Scope<'s>) -> LuaResult<rilua::scope::Rets<'s>> {
    let t: STable<'_> = cx.arg(1)?;
    let n = t.len(cx)?;
    Ok(cx.ret(n))
}

fn static_slen<'s>(cx: &mut rilua::scope::Scope<'s>) -> LuaResult<rilua::scope::Rets<'s>> {
    let s: LuaStr<'_> = cx.arg(1)?;
    let n = s.as_bytes(cx).len();
    Ok(cx.ret(n))
}

fn static_newt<'s>(cx: &mut rilua::scope::Scope<'s>) -> LuaResult<rilua::scope::Rets<'s>> {
    let x: f64 = cx.arg(1)?;
    let t = cx.create_table_with(1, 0);
    t.raw_set(cx, 1, x)?;
    Ok(cx.ret(t))
}

fn static_apply<'s>(cx: &mut rilua::scope::Scope<'s>) -> LuaResult<rilua::scope::Rets<'s>> {
    let (f, x): (SFunction<'_>, f64) = cx.args()?;
    let r: f64 = f.call(cx, x)?;
    Ok(cx.ret(r + 1.0))
}

fn register_static(lua: &mut Lua) {
    lua.scope(|cx| {
        let g = cx.globals();
        let fs = [
            ("add", rilua::native!(static_add)),
            ("tlen", rilua::native!(static_tlen)),
            ("slen", rilua::native!(static_slen)),
            ("newt", rilua::native!(static_newt)),
            ("apply", rilua::native!(static_apply)),
        ];
        for (name, f) in fs {
            let f = cx.create_static(f);
            g.set(cx, name, f)?;
        }
        Ok(())
    })
    .unwrap();
}

fn register_scoped(lua: &mut Lua) {
    lua.scope(|cx| {
        let g = cx.globals();
        let add = cx.create_function(|cx| {
            let (a, b): (f64, f64) = cx.args()?;
            Ok(cx.ret(a + b))
        });
        g.set(cx, "add", add)?;
        let tlen = cx.create_function(|cx| {
            let t: STable<'_> = cx.arg(1)?;
            let n = t.len(cx)?;
            Ok(cx.ret(n))
        });
        g.set(cx, "tlen", tlen)?;
        let slen = cx.create_function(|cx| {
            let s: LuaStr<'_> = cx.arg(1)?;
            let n = s.as_bytes(cx).len();
            Ok(cx.ret(n))
        });
        g.set(cx, "slen", slen)?;
        let newt = cx.create_function(|cx| {
            let x: f64 = cx.arg(1)?;
            let t = cx.create_table_with(1, 0);
            t.raw_set(cx, 1, x)?;
            Ok(cx.ret(t))
        });
        g.set(cx, "newt", newt)?;
        let apply = cx.create_function(|cx| {
            let (f, x): (SFunction<'_>, f64) = cx.args()?;
            let r: f64 = f.call(cx, x)?;
            Ok(cx.ret(r + 1.0))
        });
        g.set(cx, "apply", apply)?;
        Ok(())
    })
    .unwrap();
}

const LOOPS: &[(&str, &str)] = &[
    (
        "add",
        "local add = add local s = 0 for i = 1, N do s = add(s, i) end return s",
    ),
    (
        "table_arg",
        "local tlen, t = tlen, {1, 2, 3} local s = 0 for i = 1, N do s = s + tlen(t) end return s",
    ),
    (
        "string_arg",
        "local slen, x = slen, string.rep('x', 64) local s = 0 for i = 1, N do s = s + slen(x) end return s",
    ),
    (
        "new_table",
        "local newt = newt local t for i = 1, N do t = newt(i) end return t[1]",
    ),
    (
        "callback",
        "local apply, f = apply, function(v) return v end local s = 0 for i = 1, N do s = s + apply(f, i) end return s",
    ),
];

fn bench_native_call(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_call");
    for (name, body) in LOOPS {
        let styles: [(&str, Register); 3] = [
            ("stack", register_stack),
            ("scoped", register_scoped),
            ("static", register_static),
        ];
        for (style, register) in styles {
            let mut lua = Lua::new_with(StdLib::BASE | StdLib::STRING).unwrap();
            register(&mut lua);
            let f = prepare(&mut lua, body);
            group.bench_function(BenchmarkId::new(*name, style), |b| {
                b.iter(|| run(&mut lua, f));
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Host-side table access
// ---------------------------------------------------------------------------

const HOST_OPS: usize = 1000;

fn bench_host_api(c: &mut Criterion) {
    let mut group = c.benchmark_group("host_api");

    group.bench_function("handles_raw_set_get_1k", |b| {
        let mut lua = Lua::new_with(StdLib::BASE).unwrap();
        let t = lua.create_table();
        lua.set_global_val("__t", Val::Table(t.gc_ref())).unwrap();
        b.iter(|| {
            let st = lua.state_mut();
            let mut s = 0.0;
            for i in 0..HOST_OPS {
                let k = Val::Num(i as f64);
                t.raw_set(st, k, Val::Num(i as f64)).unwrap();
                if let Val::Num(n) = t.raw_get(st, k).unwrap() {
                    s += n;
                }
            }
            black_box(s)
        });
    });

    group.bench_function("scoped_raw_set_get_1k", |b| {
        let mut lua = Lua::new_with(StdLib::BASE).unwrap();
        let g: Global<STable<'static>> = lua
            .scope(|cx| {
                let t = cx.create_table();
                Ok(Global::new(cx, t))
            })
            .unwrap();
        b.iter(|| {
            lua.scope(|cx| {
                let t = g.get(cx);
                let mut s = 0.0;
                for i in 0..HOST_OPS {
                    t.raw_set(cx, i, i as f64)?;
                    s += t.raw_get::<_, f64>(cx, i)?;
                }
                Ok(black_box(s))
            })
            .unwrap()
        });
    });

    group.bench_function("scoped_set_get_1k", |b| {
        let mut lua = Lua::new_with(StdLib::BASE).unwrap();
        let g: Global<STable<'static>> = lua
            .scope(|cx| {
                let t = cx.create_table();
                Ok(Global::new(cx, t))
            })
            .unwrap();
        b.iter(|| {
            lua.scope(|cx| {
                let t = g.get(cx);
                let mut s = 0.0;
                for i in 0..HOST_OPS {
                    t.set(cx, i, i as f64)?;
                    s += t.get::<_, f64>(cx, i)?;
                }
                Ok(black_box(s))
            })
            .unwrap()
        });
    });

    group.bench_function("scoped_string_keys_1k", |b| {
        let mut lua = Lua::new_with(StdLib::BASE).unwrap();
        let keys: Vec<String> = (0..HOST_OPS).map(|i| format!("key{i}")).collect();
        b.iter(|| {
            lua.scope(|cx| {
                let t = cx.create_table();
                for k in &keys {
                    t.raw_set(cx, k.as_str(), 1.0)?;
                }
                Ok(black_box(t.len(cx)?))
            })
            .unwrap()
        });
    });

    group.finish();
}

// ---------------------------------------------------------------------------
// Root management and GC cost
// ---------------------------------------------------------------------------

fn bench_roots(c: &mut Criterion) {
    let mut group = c.benchmark_group("roots");

    group.bench_function("create_1k_tables_one_scope", |b| {
        let mut lua = Lua::new_with(StdLib::BASE).unwrap();
        b.iter(|| {
            lua.scope(|cx| {
                for _ in 0..1000 {
                    black_box(cx.create_table());
                }
                Ok(())
            })
            .unwrap();
        });
    });

    group.bench_function("create_1k_tables_nested_scopes", |b| {
        let mut lua = Lua::new_with(StdLib::BASE).unwrap();
        b.iter(|| {
            lua.scope(|cx| {
                for _ in 0..1000 {
                    cx.scope(|inner| {
                        black_box(inner.create_table());
                    });
                }
                Ok(())
            })
            .unwrap();
        });
    });

    for n in [0usize, 1_000, 10_000] {
        group.bench_function(BenchmarkId::new("full_gc_with_globals", n), |b| {
            let mut lua = Lua::new_with(StdLib::BASE).unwrap();
            let globals: Vec<Global<STable<'static>>> = lua
                .scope(|cx| {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        let t = cx.create_table();
                        v.push(Global::new(cx, t));
                    }
                    Ok(v)
                })
                .unwrap();
            b.iter(|| lua.gc_collect().unwrap());
            drop(globals);
        });
    }

    for n in [0usize, 10_000] {
        group.bench_function(BenchmarkId::new("full_gc_with_lua_held_tables", n), |b| {
            // Same objects, held by a Lua table instead of Globals.
            let mut lua = Lua::new_with(StdLib::BASE).unwrap();
            lua.exec(&format!(
                "__held = {{}} for i = 1, {n} do __held[i] = {{}} end"
            ))
            .unwrap();
            b.iter(|| lua.gc_collect().unwrap());
        });
    }

    group.finish();
}

criterion_group!(benches, bench_native_call, bench_host_api, bench_roots);
criterion_main!(benches);
