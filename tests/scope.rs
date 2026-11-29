//! Tests for the scoped handle API (`rilua::scope`).
//!
//! Covers rooting across full and incremental collections, `Global`
//! lifetimes, native functions (arguments, results, errors, captures,
//! re-entry), write barriers, and argument-error parity with PUC-Rio.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use rilua::scope::{Function, Global, LuaStr, Table, Userdata, Value, Variadic};
use rilua::vm::gc::collector::GcPhase;
use rilua::{Lua, LuaError, runtime_error};

fn live_tables(lua: &mut Lua) -> u32 {
    lua.scope(|cx| Ok(cx.state().gc.tables.len())).unwrap()
}

fn err_msg(e: &LuaError) -> String {
    e.to_string()
}

// ---------------------------------------------------------------------------
// Rooting
// ---------------------------------------------------------------------------

#[test]
fn host_handle_survives_full_gc() {
    let mut lua = Lua::new().unwrap();
    let v: f64 = lua
        .scope(|cx| {
            let t = cx.create_table();
            t.set(cx, 1, 42.0)?;
            cx.state().full_gc()?;
            cx.state().full_gc()?;
            t.get(cx, 1)
        })
        .unwrap();
    assert_eq!(v, 42.0);
}

#[test]
fn handles_release_when_scope_ends() {
    let mut lua = Lua::new().unwrap();
    lua.gc_collect().unwrap();
    let before = live_tables(&mut lua);
    lua.scope(|cx| {
        for _ in 0..100 {
            cx.create_table();
        }
        cx.state().full_gc()?;
        Ok(())
    })
    .unwrap();
    assert_eq!(
        live_tables(&mut lua),
        before + 100,
        "rooted inside the scope"
    );
    lua.gc_collect().unwrap();
    assert_eq!(live_tables(&mut lua), before, "released after the scope");
}

#[test]
fn nested_scope_bounds_root_growth() {
    let mut lua = Lua::new().unwrap();
    lua.scope(|cx| {
        let outer = cx.create_table();
        for i in 0..1000 {
            cx.scope(|inner| {
                let t = inner.create_table();
                outer.raw_set(inner, i, t)
            })?;
        }
        assert_eq!(cx.rooted_count(), 1);
        assert_eq!(outer.len(cx)?, 999);
        Ok(())
    })
    .unwrap();
}

#[test]
fn values_read_from_tables_are_rooted() {
    let mut lua = Lua::new().unwrap();
    lua.scope(|cx| {
        let t = cx.create_table();
        let inner = cx.create_table();
        inner.set(cx, "x", 7)?;
        t.set(cx, "inner", inner)?;
        let read: Table<'_> = t.get(cx, "inner")?;
        // Drop every other reference, then collect.
        t.set(cx, "inner", Option::<Table<'_>>::None)?;
        cx.state().full_gc()?;
        assert_eq!(read.get::<_, f64>(cx, "x")?, 7.0);
        Ok(())
    })
    .unwrap();
}

#[test]
fn handle_created_during_incremental_mark_survives() {
    let mut lua = Lua::new().unwrap();
    lua.scope(|cx| {
        // Start a cycle and advance it into the propagate phase.
        let st = cx.state();
        st.full_gc()?;
        while st.gc.gc_state.phase != GcPhase::Propagate {
            st.gc_singlestep()?;
        }
        st.gc_singlestep()?;
        // Created white, referenced only by the scope.
        let t = cx.create_table();
        t.set(cx, 1, "alive")?;
        // Finish the cycle (atomic must re-mark the API roots).
        let st = cx.state();
        while st.gc.gc_state.phase != GcPhase::Pause {
            st.gc_singlestep()?;
        }
        assert_eq!(t.get::<_, String>(cx, 1)?, "alive");
        Ok(())
    })
    .unwrap();
}

#[test]
fn global_outlives_scope_and_releases_on_drop() {
    let mut lua = Lua::new().unwrap();
    lua.gc_collect().unwrap();
    let before = live_tables(&mut lua);
    let g: Global<Table<'static>> = lua
        .scope(|cx| {
            let t = cx.create_table();
            t.set(cx, "k", "v")?;
            Ok(Global::new(cx, t))
        })
        .unwrap();
    lua.gc_collect().unwrap();
    assert_eq!(live_tables(&mut lua), before + 1);
    let v: String = lua
        .scope(|cx| {
            let t = g.get(cx);
            t.get(cx, "k")
        })
        .unwrap();
    assert_eq!(v, "v");
    let g2 = g.clone();
    drop(g);
    lua.gc_collect().unwrap();
    assert_eq!(live_tables(&mut lua), before + 1, "clone keeps it rooted");
    drop(g2);
    lua.gc_collect().unwrap();
    assert_eq!(live_tables(&mut lua), before);
}

#[test]
fn for_each_visits_all_pairs_without_accumulating_roots() {
    let mut lua = Lua::new().unwrap();
    lua.scope(|cx| {
        let t = cx.create_table();
        for i in 1..=50 {
            t.set(cx, i, format!("v{i}"))?;
        }
        t.set(cx, "name", "x")?;
        let base = cx.rooted_count();
        let mut seen = 0;
        t.for_each(cx, |cx, _k, v| {
            assert_eq!(v.type_name(), "string");
            seen += 1;
            cx.state().full_gc()
        })?;
        assert_eq!(seen, 51);
        assert_eq!(cx.rooted_count(), base);
        Ok(())
    })
    .unwrap();
}

// ---------------------------------------------------------------------------
// Native functions
// ---------------------------------------------------------------------------

#[test]
fn native_function_with_captured_state() {
    let mut lua = Lua::new().unwrap();
    let out: f64 = lua
        .scope(|cx| {
            let scale = 3.0;
            let f = cx.create_function(move |cx| {
                let (a, b): (f64, Option<f64>) = cx.args()?;
                Ok(cx.ret(a.mul_add(scale, b.unwrap_or(0.0))))
            });
            cx.globals().set(cx, "f", f)?;
            let chunk = cx.load("return f(2) + f(1, 10)", "=t")?;
            chunk.call(cx, ())
        })
        .unwrap();
    assert_eq!(out, 6.0 + 13.0);
}

#[test]
fn native_function_returns_multiple_and_new_objects() {
    let mut lua = Lua::new().unwrap();
    let (n, s): (f64, String) = lua
        .scope(|cx| {
            let f = cx.create_function(|cx| {
                let t = cx.create_table();
                t.set(cx, 1, "a")?;
                t.set(cx, 2, "b")?;
                Ok(cx.ret((t, "tag", Option::<f64>::None, true)))
            });
            cx.globals().set(cx, "mk", f)?;
            let chunk = cx.load(
                "local t, tag, nothing, yes = mk()\n\
                 assert(nothing == nil and yes == true)\n\
                 return #t, tag .. t[2]",
                "=t",
            )?;
            chunk.call(cx, ())
        })
        .unwrap();
    assert_eq!(n, 2.0);
    assert_eq!(s, "tagb");
}

#[test]
fn native_function_calls_back_into_lua_with_gc() {
    let mut lua = Lua::new().unwrap();
    let out: f64 = lua
        .scope(|cx| {
            let apply = cx.create_function(|cx| {
                let (f, x): (Function<'_>, f64) = cx.args()?;
                let keep = cx.create_table();
                keep.set(cx, "x", x)?;
                // The callee runs a full collection; `keep` must survive.
                let r: f64 = f.call(cx, x)?;
                let x2: f64 = keep.get(cx, "x")?;
                Ok(cx.ret(r + x2))
            });
            cx.globals().set(cx, "apply", apply)?;
            let chunk = cx.load(
                "return apply(function(v) collectgarbage() return v * 10 end, 4)",
                "=t",
            )?;
            chunk.call(cx, ())
        })
        .unwrap();
    assert_eq!(out, 44.0);
}

#[test]
fn variadic_arguments_and_results() {
    let mut lua = Lua::new().unwrap();
    let s: String = lua
        .scope(|cx| {
            let rev = cx.create_function(|cx| {
                let Variadic(mut all): Variadic<'_> = cx.args()?;
                all.reverse();
                Ok(cx.ret(Variadic(all)))
            });
            cx.globals().set(cx, "rev", rev)?;
            let chunk = cx.load(
                "return table.concat({rev(1, 2, 3)}, ',') .. ':' .. select('#', rev(nil, nil))",
                "=t",
            )?;
            chunk.call(cx, ())
        })
        .unwrap();
    assert_eq!(s, "3,2,1:2");
}

#[test]
fn native_errors_get_position_prefix_and_are_catchable() {
    let mut lua = Lua::new().unwrap();
    let msg: String = lua
        .scope(|cx| {
            let boom = cx.create_function(|_cx| Err(runtime_error("boom")));
            cx.globals().set(cx, "boom", boom)?;
            let chunk = cx.load(
                "local ok, m = pcall(function()\n  boom()\nend)\nreturn m",
                "@errs.lua",
            )?;
            chunk.call(cx, ())
        })
        .unwrap();
    assert_eq!(msg, "errs.lua:2: boom");
}

#[test]
fn errors_from_nested_lua_keep_frames_for_xpcall() {
    let mut lua = Lua::new().unwrap();
    let tb: String = lua
        .scope(|cx| {
            let call = cx.create_function(|cx| {
                let f: Function<'_> = cx.arg(1)?;
                f.call::<_, ()>(cx, ())?;
                Ok(cx.ret(()))
            });
            cx.globals().set(cx, "call", call)?;
            let chunk = cx.load(
                "local function inner() error('deep') end\n\
                 local ok, tb = xpcall(function() call(inner) end, debug.traceback)\n\
                 return tb",
                "@tb.lua",
            )?;
            chunk.call(cx, ())
        })
        .unwrap();
    assert!(tb.starts_with("tb.lua:1: deep"), "{tb}");
    // The native frame and the frames below it are still on the stack
    // when the handler runs.
    assert!(tb.contains("tb.lua:1: in function <tb.lua:1>"), "{tb}");
    assert!(tb.contains("[C]: in function 'call'"), "{tb}");
    assert!(tb.contains("[C]: in function 'xpcall'"), "{tb}");
}

#[test]
fn host_scope_recovers_from_call_errors() {
    let mut lua = Lua::new().unwrap();
    lua.scope(|cx| {
        let bad = cx.load("error('x')", "=bad")?;
        let good = cx.load("return 1 + 1", "=good")?;
        for _ in 0..3 {
            assert!(bad.call::<_, ()>(cx, ()).is_err());
            assert_eq!(good.call::<_, f64>(cx, ())?, 2.0);
        }
        Ok(())
    })
    .unwrap();
    lua.exec("assert(1 + 1 == 2)").unwrap();
}

#[test]
fn yield_across_native_function_matches_reference() {
    let mut lua = Lua::new().unwrap();
    let msg: String = lua
        .scope(|cx| {
            let call = cx.create_function(|cx| {
                let f: Function<'_> = cx.arg(1)?;
                f.call::<_, ()>(cx, ())?;
                Ok(cx.ret(()))
            });
            cx.globals().set(cx, "call", call)?;
            let chunk = cx.load(
                "local co = coroutine.create(function() call(coroutine.yield) end)\n\
                 local ok, m = coroutine.resume(co)\n\
                 return tostring(ok) .. ' ' .. m",
                "=co",
            )?;
            chunk.call(cx, ())
        })
        .unwrap();
    // Same message PUC-Rio 5.1.1 gives for yielding through a C call.
    assert_eq!(
        msg,
        "false attempt to yield across metamethod/C-call boundary"
    );
}

#[test]
fn native_function_resumes_coroutines() {
    let mut lua = Lua::new().unwrap();
    let s: String = lua
        .scope(|cx| {
            let drive = cx.create_function(|cx| {
                let co: rilua::scope::Thread<'_> = cx.arg(1)?;
                let resume: Function<'_> =
                    cx.load("return coroutine.resume", "=r")?.call(cx, ())?;
                let mut acc = String::new();
                loop {
                    let (ok, v): (bool, Option<String>) = resume.call(cx, co)?;
                    match v {
                        Some(v) if ok => acc.push_str(&v),
                        _ => break,
                    }
                }
                Ok(cx.ret(acc))
            });
            cx.globals().set(cx, "drive", drive)?;
            let chunk = cx.load(
                "return drive(coroutine.create(function()\n\
                   for i = 1, 3 do collectgarbage() coroutine.yield('x' .. i) end\n\
                 end))",
                "=co",
            )?;
            chunk.call(cx, ())
        })
        .unwrap();
    assert_eq!(s, "x1x2x3");
}

// ---------------------------------------------------------------------------
// Argument conversion parity with PUC-Rio 5.1.1
// ---------------------------------------------------------------------------

/// Replaces some builtins with scoped equivalents and runs probes whose
/// expected messages were produced by PUC-Rio 5.1.1 (`lua errs.lua`).
#[test]
fn argument_errors_match_puc_rio() {
    let mut lua = Lua::new().unwrap();
    let out: String = lua
        .scope(|cx| {
            let floor = cx.create_function(|cx| {
                let x: f64 = cx.arg(1)?;
                Ok(cx.ret(x.floor()))
            });
            let rep = cx.create_function(|cx| {
                let (s, n): (Vec<u8>, i64) = cx.args()?;
                Ok(cx.ret(s.repeat(usize::try_from(n).unwrap_or(0))))
            });
            let tostring = cx.create_function(|cx| {
                let v: Value<'_> = cx.arg(1)?;
                Ok(cx.ret(v.type_name()))
            });
            let setmt = cx.create_function(|cx| {
                let (t, mt): (Table<'_>, Option<Table<'_>>) = cx.args()?;
                t.set_metatable(cx, mt)?;
                Ok(cx.ret(t))
            });
            let g = cx.globals();
            let math: Table<'_> = g.get(cx, "math")?;
            math.set(cx, "floor", floor)?;
            let string: Table<'_> = g.get(cx, "string")?;
            string.set(cx, "rep", rep)?;
            g.set(cx, "tostring", tostring)?;
            g.set(cx, "setmetatable", setmt)?;
            let probes = cx.load(
                r#"local out = {}
local function e(f) local ok, m = pcall(f) out[#out + 1] = tostring(m) == "string" and m or m end
e(function() return math.floor({}) end)
e(function() return math.floor() end)
e(function() return ("x"):rep({}) end)
e(function() return tostring() end)
e(function() return string.rep(nil, 1) end)
e(function() return setmetatable(1, {}) end)
e(function() local s = {m = string.rep}; return s:m(1) end)
e(function() return math.floor("10.5") end)
local ok, m = pcall(math.floor, {})
out[#out + 1] = m
return table.concat(out, "\n")"#,
                "@errs.lua",
            )?;
            probes.call(cx, ())
        })
        .unwrap();
    let expected = "\
errs.lua:3: bad argument #1 to 'floor' (number expected, got table)
errs.lua:4: bad argument #1 to 'floor' (number expected, got no value)
errs.lua:5: bad argument #1 to 'rep' (number expected, got table)
errs.lua:6: bad argument #1 to 'tostring' (value expected)
errs.lua:7: bad argument #1 to 'rep' (string expected, got nil)
errs.lua:8: bad argument #1 to 'setmetatable' (table expected, got number)
errs.lua:9: calling 'm' on bad self (string expected, got table)
10
bad argument #1 to '?' (number expected, got table)";
    assert_eq!(out, expected);
}

#[test]
fn string_argument_from_number_converts_in_place() {
    let mut lua = Lua::new().unwrap();
    let out: String = lua
        .scope(|cx| {
            let f = cx.create_function(|cx| {
                let s: LuaStr<'_> = cx.arg(1)?;
                let again: Value<'_> = cx.arg(1)?;
                let text = s.to_str_lossy(cx).into_owned();
                Ok(cx.ret(format!("{text}:{}", again.type_name())))
            });
            cx.globals().set(cx, "f", f)?;
            cx.load("return f(1.5)", "=t")?.call(cx, ())
        })
        .unwrap();
    // lua_tolstring replaces the slot, so the argument now reads as a string.
    assert_eq!(out, "1.5:string");
}

#[test]
fn boolean_and_integer_coercions() {
    let mut lua = Lua::new().unwrap();
    let out: String = lua
        .scope(|cx| {
            let f = cx.create_function(|cx| {
                let (b, i, missing): (bool, i64, bool) = cx.args()?;
                Ok(cx.ret(format!("{b} {i} {missing}")))
            });
            cx.globals().set(cx, "f", f)?;
            cx.load("return f(0, '-7.9')", "=t")?.call(cx, ())
        })
        .unwrap();
    assert_eq!(out, "true -7 false");
}

// ---------------------------------------------------------------------------
// Barriers and objects
// ---------------------------------------------------------------------------

#[test]
fn set_env_during_incremental_cycle_keeps_env() {
    let mut lua = Lua::new().unwrap();
    lua.scope(|cx| {
        for warm in 1..40 {
            let f = cx.load("return x", "=f")?;
            cx.globals().set(cx, "F", f)?;
            let st = cx.state();
            st.full_gc()?;
            while st.gc.gc_state.phase != GcPhase::Propagate {
                st.gc_singlestep()?;
            }
            for _ in 0..warm {
                if st.gc.gc_state.phase != GcPhase::Propagate {
                    break;
                }
                st.gc_singlestep()?;
            }
            cx.scope(|inner| {
                let env = inner.create_table();
                env.set(inner, "x", 42)?;
                f.set_env(inner, env)
            })?;
            let st = cx.state();
            while st.gc.gc_state.phase != GcPhase::Pause {
                st.gc_singlestep()?;
            }
            assert_eq!(f.call::<_, f64>(cx, ())?, 42.0, "warm={warm}");
        }
        Ok(())
    })
    .unwrap();
}

#[derive(Debug, PartialEq)]
struct Counter {
    n: u32,
}

#[test]
fn userdata_borrow_and_metatable() {
    let mut lua = Lua::new().unwrap();
    let n: f64 = lua
        .scope(|cx| {
            let ud = cx.create_userdata(Counter { n: 0 });
            let mt = cx.create_table();
            let inc = cx.create_function(|cx| {
                let ud: Userdata<'_> = cx.arg(1)?;
                let c = ud
                    .borrow_mut::<Counter>(cx)
                    .ok_or_else(|| runtime_error("not a counter"))?;
                c.n += 1;
                let n = c.n;
                Ok(cx.ret(n))
            });
            let methods = cx.create_table();
            methods.set(cx, "inc", inc)?;
            mt.set(cx, "__index", methods)?;
            ud.set_metatable(cx, Some(mt))?;
            assert!(ud.metatable(cx)?.is_some());
            cx.globals().set(cx, "c", ud)?;
            cx.load("c:inc() c:inc() return c:inc()", "=t")?
                .call(cx, ())
        })
        .unwrap();
    assert_eq!(n, 3.0);
}

#[test]
fn table_get_set_follow_metamethods_raw_does_not() {
    let mut lua = Lua::new().unwrap();
    lua.scope(|cx| {
        let t: Table<'_> = cx
            .load(
                "local log = {}\n\
                 return setmetatable({}, {\n\
                   __index = function(_, k) return 'idx:' .. k end,\n\
                   __newindex = function(t, k, v) rawset(t, k, v .. '!') end})",
                "=t",
            )?
            .call(cx, ())?;
        assert_eq!(t.get::<_, String>(cx, "a")?, "idx:a");
        assert!(t.raw_get::<_, Value<'_>>(cx, "a")?.is_nil());
        t.set(cx, "b", "v")?;
        assert_eq!(t.raw_get::<_, String>(cx, "b")?, "v!");
        t.raw_set(cx, "c", "w")?;
        assert_eq!(t.get::<_, String>(cx, "c")?, "w");
        Ok(())
    })
    .unwrap();
}

#[test]
fn conversion_errors_are_descriptive() {
    let mut lua = Lua::new().unwrap();
    let e = lua
        .scope(|cx| {
            let t = cx.create_table();
            t.set(cx, "x", "hello")?;
            t.get::<_, f64>(cx, "x")
        })
        .unwrap_err();
    assert_eq!(err_msg(&e), "number expected, got string");
}
