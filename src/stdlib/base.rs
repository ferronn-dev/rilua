//! Base library: print, assert, type, tostring, tonumber, etc.
//!
//! Reference: `lbaselib.c` in PUC-Rio Lua 5.1.1.
//!
//! Library functions are scoped native functions (`fn(&mut Scope) ->
//! LuaResult<Rets>`). The VM primitives (`pcall`, `xpcall`, `select`, the
//! `load` family) and the functions whose state lives in C-closure
//! upvalues (`pairs`, `ipairs`, `newproxy`) stay stack-style. All of them
//! check arguments as `lbaselib.c` does, in the same order, with
//! `luaL_check*` messages and the caller-derived function name.

// Native functions share one signature, fallible or not; variable names
// follow `lbaselib.c`.
#![allow(clippy::unnecessary_wraps, clippy::many_single_char_names)]

use std::io::Write;

use crate::error::{LuaError, LuaResult, RuntimeError};
use crate::scope::{Function, LuaStr, Rets, Scope, Table as STable, Value, lua_integer};
use crate::vm::callinfo::LUA_MULTRET;
use crate::vm::execute;
use crate::vm::metatable;
use crate::vm::state::LuaState;
use crate::vm::table::Table;
use crate::vm::value::{Userdata, Val};

type Ret<'s> = LuaResult<Rets<'s>>;

/// `LUAI_MAXCSTACK` in 5.1.1: the most stack slots a C function may use.
const LUAI_MAXCSTACK: usize = 2048;

fn simple_error(msg: impl Into<String>) -> LuaError {
    LuaError::Runtime(RuntimeError {
        message: msg.into(),
        level: 0,
        traceback: vec![],
    })
}

// ----- Stack-style argument checks (`luaL_check*`) --------------------------

#[inline]
fn nargs(state: &LuaState) -> usize {
    state.top.saturating_sub(state.base)
}

/// Argument `n` (1-based), or `None` if absent.
#[inline]
fn arg_opt(state: &LuaState, n: usize) -> Option<Val> {
    (n >= 1 && n <= nargs(state)).then(|| state.stack_get(state.base + n - 1))
}

#[inline]
fn arg(state: &LuaState, n: usize) -> Val {
    arg_opt(state, n).unwrap_or(Val::Nil)
}

/// `luaL_checkany`.
fn check_any(state: &LuaState, n: usize) -> LuaResult<Val> {
    arg_opt(state, n).ok_or_else(|| state.arg_error(n, "value expected"))
}

/// `luaL_checktype(L, n, LUA_TTABLE)`.
fn check_table(state: &LuaState, n: usize) -> LuaResult<crate::vm::gc::arena::GcRef<Table>> {
    match arg_opt(state, n) {
        Some(Val::Table(r)) => Ok(r),
        _ => Err(state.type_error(n, "table")),
    }
}

/// `luaL_checkint`: a number (or numeric string) as a C `int`.
fn check_int(state: &LuaState, n: usize) -> LuaResult<i32> {
    match arg_opt(state, n) {
        Some(Val::Num(x)) => Ok(lua_integer(x) as i32),
        Some(v @ Val::Str(_)) => execute::coerce_to_number(v, &state.gc)
            .map(|x| lua_integer(x) as i32)
            .ok_or_else(|| state.type_error(n, "number")),
        _ => Err(state.type_error(n, "number")),
    }
}

/// `luaL_optint`.
fn opt_int(state: &LuaState, n: usize, default: i32) -> LuaResult<i32> {
    match arg_opt(state, n) {
        None | Some(Val::Nil) => Ok(default),
        Some(_) => check_int(state, n),
    }
}

/// `luaL_optstring`: the argument's bytes (numbers convert), or `None`.
fn opt_string(state: &LuaState, n: usize) -> LuaResult<Option<Vec<u8>>> {
    match arg_opt(state, n) {
        None | Some(Val::Nil) => Ok(None),
        Some(Val::Str(r)) => Ok(Some(
            state
                .gc
                .string_arena
                .get(r)
                .map(|s| s.data().to_vec())
                .unwrap_or_default(),
        )),
        Some(v @ Val::Num(_)) => Ok(Some(format!("{v}").into_bytes())),
        Some(_) => Err(state.type_error(n, "string")),
    }
}

/// `luaL_checkstack(L, n, msg)` for a function with `nargs` arguments.
fn check_stack(nargs: usize, n: usize, msg: &str) -> LuaResult<()> {
    // `lua_checkstack`: `(L->top - L->base + size) > LUAI_MAXCSTACK`.
    if nargs.saturating_add(n) > LUAI_MAXCSTACK {
        Err(simple_error(format!("stack overflow ({msg})")))
    } else {
        Ok(())
    }
}

/// `luaL_getmetafield` (raw lookup in the metatable).
fn get_metafield(gc: &mut crate::vm::state::Gc, val: Val, name: &[u8]) -> Option<Val> {
    let mt = match val {
        Val::Table(r) => gc.tables.get(r).and_then(Table::metatable)?,
        Val::Userdata(r) => gc.userdata.get(r).and_then(Userdata::metatable)?,
        _ => gc.type_metatables[metatable::type_tag(val)]?,
    };
    let key_ref = gc.intern_string(name);
    let table = gc.tables.get(mt)?;
    let result = table.get_str(key_ref, &gc.string_arena);
    if result.is_nil() { None } else { Some(result) }
}

/// The text `strerror` gives for an I/O error (no " (os error N)").
fn strerror(err: &std::io::Error) -> String {
    super::os::strerror(err)
}

// ---------------------------------------------------------------------------
// print, type, tostring, tonumber
// ---------------------------------------------------------------------------

/// `print(...)`: each argument goes through the global `tostring`.
pub(crate) fn lua_print<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let tostring: Value<'_> = cx.globals().get(cx, "tostring")?;
    let mut out = Vec::new();
    for i in 1..=cx.nargs() {
        let v: Value<'_> = cx.arg(i)?;
        let s = cx.scope(|cx| -> LuaResult<Vec<u8>> {
            // `lua_call` on whatever `tostring` is.
            let f = tostring.to::<Function<'_>>(cx).map_err(|_| {
                simple_error(format!("attempt to call a {} value", tostring.type_name()))
            })?;
            let r: Value<'_> = f.call(cx, v)?;
            match r.type_name() {
                "string" | "number" => r.to::<Vec<u8>>(cx),
                _ => Err(simple_error("'tostring' must return a string to 'print'")),
            }
        })?;
        if i > 1 {
            out.push(b'\t');
        }
        out.extend_from_slice(&s);
    }
    out.push(b'\n');
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    let _ = lock.write_all(&out);
    let _ = lock.flush();
    Ok(Rets::none())
}

/// `type(v)`
pub(crate) fn lua_type<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let v: Value<'_> = cx.arg(1)?;
    Ok(cx.ret(v.type_name()))
}

/// `tostring(v)`: `__tostring` (any result), else the primitive form.
pub(crate) fn lua_tostring<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let v: Value<'_> = cx.arg(1)?;
    if let Some(tm) = get_metafield(&mut cx.state().gc, v.to_val(), b"__tostring") {
        let tm = cx.adopt(tm);
        let f = tm
            .to::<Function<'_>>(cx)
            .map_err(|_| simple_error(format!("attempt to call a {} value", tm.type_name())))?;
        let r: Value<'_> = f.call(cx, v)?;
        return Ok(cx.ret(r));
    }
    let raw = v.to_val();
    Ok(match raw {
        Val::Str(_) => cx.ret(v),
        Val::Nil => cx.ret("nil"),
        Val::Bool(b) => cx.ret(if b { "true" } else { "false" }),
        // Numbers use "%.14g"; other values "type: 0xADDR".
        _ => cx.ret(format!("{raw}")),
    })
}

/// C `strtoul(s, &end, base)` over a C string: returns the value and
/// whether any digit was read (`s1 != s2`) with nothing but spaces after.
fn strtoul_full(s: &[u8], base: u32) -> Option<u64> {
    let s = s.iter().position(|&b| b == 0).map_or(s, |end| &s[..end]);
    let is_space = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
    let mut i = 0;
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    if base == 16
        && i + 2 < s.len() + 1
        && s.get(i) == Some(&b'0')
        && matches!(s.get(i + 1), Some(b'x' | b'X'))
        && s.get(i + 2).is_some_and(u8::is_ascii_hexdigit)
    {
        i += 2;
    }
    let start = i;
    let mut n: u64 = 0;
    let mut overflow = false;
    while i < s.len() {
        let Some(d) = (s[i] as char).to_digit(base) else {
            break;
        };
        match n
            .checked_mul(u64::from(base))
            .and_then(|m| m.checked_add(u64::from(d)))
        {
            Some(m) => n = m,
            None => overflow = true,
        }
        i += 1;
    }
    if i == start {
        return None; // no digits: endptr = s1
    }
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    if i != s.len() {
        return None; // invalid trailing characters
    }
    Some(if overflow {
        u64::MAX
    } else if neg {
        n.wrapping_neg()
    } else {
        n
    })
}

/// `tonumber(e [, base])`
#[allow(clippy::cast_precision_loss)]
pub(crate) fn lua_tonumber<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let base = cx.arg::<Option<i32>>(2)?.unwrap_or(10);
    if base == 10 {
        let v: Value<'_> = cx.arg(1)?;
        let n = v.to::<f64>(cx).ok();
        return Ok(cx.ret(n));
    }
    let s = cx.arg::<LuaStr<'_>>(1)?.as_bytes(cx).to_vec();
    if !(2..=36).contains(&base) {
        return Err(cx.state().arg_error(2, "base out of range"));
    }
    let n = strtoul_full(&s, base as u32).map(|n| n as f64);
    Ok(cx.ret(n))
}

// ---------------------------------------------------------------------------
// assert, error
// ---------------------------------------------------------------------------

/// `assert(v [, message])`: returns all arguments when `v` is true.
pub(crate) fn lua_assert<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let v: Value<'_> = cx.arg(1)?;
    if !v.is_truthy() {
        let msg: Option<String> = cx.arg(2)?;
        return Err(simple_error(
            msg.unwrap_or_else(|| "assertion failed!".to_string()),
        ));
    }
    let n = cx.nargs();
    for i in 1..=n {
        let a: Value<'_> = cx.arg(i)?;
        cx.push_raw(a.to_val());
    }
    Ok(Rets::pushed(n as u32))
}

/// `error(message [, level])`
pub(crate) fn lua_error<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let level = cx.arg::<Option<i32>>(2)?.unwrap_or(1);
    let msg = cx
        .arg::<Option<Value<'_>>>(1)?
        .map_or(Val::Nil, Value::to_val);
    let state = cx.state();
    // `lua_isstring`: strings and numbers get the position prefix.
    let error_val = if matches!(msg, Val::Str(_) | Val::Num(_)) && level > 0 {
        let mut full = execute::get_where(state, level.unsigned_abs()).into_bytes();
        match msg {
            Val::Str(r) => {
                if let Some(s) = state.gc.string_arena.get(r) {
                    full.extend_from_slice(s.data());
                }
            }
            _ => full.extend_from_slice(format!("{msg}").as_bytes()),
        }
        Val::Str(state.gc.intern_string(&full))
    } else {
        msg
    };
    state.error_object = Some(error_val);
    let display_msg = match error_val {
        Val::Str(r) => state
            .gc
            .string_arena
            .get(r)
            .map(|s| String::from_utf8_lossy(s.data()).to_string())
            .unwrap_or_default(),
        Val::Nil => "nil".to_string(),
        _ => format!("{error_val}"),
    };
    Err(LuaError::Runtime(RuntimeError {
        message: display_msg,
        level: level.unsigned_abs(),
        traceback: vec![],
    }))
}

// ---------------------------------------------------------------------------
// pcall, xpcall (VM primitives)
// ---------------------------------------------------------------------------

/// Implements Lua's `pcall(f, ...)`.
///
/// Reference: `luaB_pcall` in `lbaselib.c`.
pub(crate) fn lua_pcall(state: &mut LuaState) -> LuaResult<u32> {
    check_any(state, 1)?;
    let func_pos = state.base;
    let n_call_args = nargs(state) - 1;
    let saved_ci = state.ci;
    let saved_n_ccalls = state.n_ccalls;
    let saved_call_depth = state.call_depth;
    state.error_object = None;
    state.top = func_pos + 1 + n_call_args;
    match state.call_function(func_pos, LUA_MULTRET) {
        Ok(()) => {
            let n_inner = state.top - func_pos;
            state.ensure_stack(state.top + 1);
            for i in (func_pos..state.top).rev() {
                let v = state.stack_get(i);
                state.stack_set(i + 1, v);
            }
            state.stack_set(func_pos, Val::Bool(true));
            state.top = func_pos + 1 + n_inner;
            Ok((1 + n_inner) as u32)
        }
        Err(err) => {
            state.ci = saved_ci;
            state.base = state.call_stack[state.ci].base;
            state.n_ccalls = saved_n_ccalls;
            state.call_depth = saved_call_depth;
            if state.ci < crate::vm::state::MAXCALLS {
                state.ci_overflow = false;
            }
            state.close_upvalues(func_pos);
            let error_val = state.error_object.take().unwrap_or_else(|| {
                let r = state.gc.intern_string(err.to_string().as_bytes());
                Val::Str(r)
            });
            state.stack_set(func_pos, Val::Bool(false));
            state.stack_set(func_pos + 1, error_val);
            state.top = func_pos + 2;
            Ok(2)
        }
    }
}

/// Implements Lua's `xpcall(f, err)`: `f` is called with no arguments.
///
/// Reference: `luaB_xpcall` in `lbaselib.c`.
pub(crate) fn lua_xpcall(state: &mut LuaState) -> LuaResult<u32> {
    let handler_val = check_any(state, 2)?;
    let func_val = arg(state, 1);
    let func_pos = state.base;
    let handler_slot = func_pos;
    let call_pos = func_pos + 1;
    let saved_ci = state.ci;
    let saved_n_ccalls = state.n_ccalls;
    let saved_call_depth = state.call_depth;
    state.error_object = None;
    // Handler at func_pos (GC anchor), function at func_pos+1.
    state.ensure_stack(call_pos + 1);
    state.stack_set(handler_slot, handler_val);
    state.stack_set(call_pos, func_val);
    state.top = call_pos + 1;
    match state.call_function(call_pos, LUA_MULTRET) {
        Ok(()) => {
            let n_results = state.top - call_pos;
            state.stack_set(func_pos, Val::Bool(true));
            state.top = func_pos + 1 + n_results;
            Ok((1 + n_results) as u32)
        }
        Err(err) => {
            let error_val = state.error_object.take().unwrap_or_else(|| {
                let r = state.gc.intern_string(err.to_string().as_bytes());
                Val::Str(r)
            });
            state.close_upvalues(func_pos);
            let handler_from_stack = state.stack_get(handler_slot);
            // Call the handler before restoring ci, so it sees the full
            // call stack (as `luaG_errormsg` does before the longjmp).
            let handler_pos = state.top;
            state.ensure_stack(handler_pos + 2);
            state.stack_set(handler_pos, handler_from_stack);
            state.stack_set(handler_pos + 1, error_val);
            state.top = handler_pos + 2;
            let handler_ret = if state.call_function(handler_pos, 1).is_ok() {
                state.stack_get(handler_pos)
            } else {
                Val::Str(state.gc.intern_string(b"error in error handling"))
            };
            state.ci = saved_ci;
            state.base = state.call_stack[state.ci].base;
            state.n_ccalls = saved_n_ccalls;
            state.call_depth = saved_call_depth;
            if state.ci < crate::vm::state::MAXCALLS {
                state.ci_overflow = false;
            }
            state.stack_set(func_pos, Val::Bool(false));
            state.stack_set(func_pos + 1, handler_ret);
            state.top = func_pos + 2;
            Ok(2)
        }
    }
}

// ---------------------------------------------------------------------------
// Metatables and raw access
// ---------------------------------------------------------------------------

/// `getmetatable(obj)`: `__metatable` if present, else the metatable.
pub(crate) fn lua_getmetatable<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let v: Value<'_> = cx.arg(1)?;
    let raw = v.to_val();
    let gc = &mut cx.state().gc;
    let mt = match raw {
        Val::Table(r) => gc.tables.get(r).and_then(Table::metatable),
        Val::Userdata(r) => gc.userdata.get(r).and_then(Userdata::metatable),
        _ => gc.type_metatables[metatable::type_tag(raw)],
    };
    let Some(mt) = mt else {
        return Ok(cx.ret(Option::<f64>::None));
    };
    let result = get_metafield(gc, raw, b"__metatable").unwrap_or(Val::Table(mt));
    Ok(cx.ret(result))
}

/// `setmetatable(table, metatable)`
pub(crate) fn lua_setmetatable<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    // `lua_type(L, 2)`: an explicit nil is allowed, a missing argument
    // (LUA_TNONE) is not.
    let mt_arg = cx.arg_raw(2);
    let t: STable<'_> = cx.arg(1)?;
    let mt = match mt_arg {
        Some(Val::Nil) => None,
        Some(Val::Table(_)) => Some(cx.arg::<STable<'_>>(2)?),
        _ => return Err(cx.state().arg_error(2, "nil or table expected")),
    };
    if get_metafield(&mut cx.state().gc, t.to_val(), b"__metatable").is_some() {
        return Err(simple_error("cannot change a protected metatable"));
    }
    t.set_metatable(cx, mt)?;
    Ok(cx.ret(t))
}

/// `rawequal(v1, v2)`
pub(crate) fn lua_rawequal<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let a: Value<'_> = cx.arg(1)?;
    let b: Value<'_> = cx.arg(2)?;
    let gc = &cx.state().gc;
    let eq = metatable::val_raw_equal(a.to_val(), b.to_val(), &gc.tables, &gc.string_arena);
    Ok(cx.ret(eq))
}

/// `rawget(table, index)`
pub(crate) fn lua_rawget<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let t: STable<'_> = cx.arg(1)?;
    let k: Value<'_> = cx.arg(2)?;
    let v: Val = t.raw_get(cx, k)?;
    Ok(cx.ret(v))
}

/// `rawset(table, index, value)`
pub(crate) fn lua_rawset<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let t: STable<'_> = cx.arg(1)?;
    let k: Value<'_> = cx.arg(2)?;
    let v: Value<'_> = cx.arg(3)?;
    t.raw_set(cx, k, v)?;
    Ok(cx.ret(t))
}

// ---------------------------------------------------------------------------
// gcinfo, collectgarbage
// ---------------------------------------------------------------------------

/// `gcinfo()`: `lua_getgccount`, memory in use in Kbytes.
pub(crate) fn lua_gcinfo<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let kb = cx.state().gc.gc_state.total_bytes >> 10;
    Ok(cx.ret(kb))
}

/// `collectgarbage([opt [, arg]])`
#[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
pub(crate) fn lua_collectgarbage<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    use crate::vm::gc::collector::{GCSTEPSIZE, GcPhase};
    let opt: Option<Vec<u8>> = cx.arg(1)?;
    let opt = opt.unwrap_or_else(|| b"collect".to_vec());
    let ex = cx.arg::<Option<i32>>(2)?.unwrap_or(0);
    let state = cx.state();
    match opt
        .iter()
        .position(|&b| b == 0)
        .map_or(&opt[..], |e| &opt[..e])
    {
        b"stop" => {
            state.gc.gc_state.gc_threshold = usize::MAX;
            Ok(cx.ret(0))
        }
        b"restart" => {
            state.gc.gc_state.gc_threshold = state.gc.gc_state.total_bytes;
            Ok(cx.ret(0))
        }
        b"collect" => {
            state.full_gc()?;
            Ok(cx.ret(0))
        }
        b"count" => {
            // `res + (lua_Number)b/1024`: Kbytes with the remainder.
            let bytes = state.gc.gc_state.total_bytes;
            Ok(cx.ret((bytes >> 10) as f64 + (bytes & 0x3ff) as f64 / 1024.0))
        }
        b"step" => {
            // `lua_gc(LUA_GCSTEP)`: pretend `ex` Kbytes were allocated.
            let a = (i64::from(ex) as u64) << 10;
            let total = state.gc.gc_state.total_bytes as u64;
            state.gc.gc_state.gc_threshold = if a <= total { (total - a) as usize } else { 0 };
            while state.gc.gc_state.gc_threshold <= state.gc.gc_state.total_bytes {
                let stepmul = i64::from(state.gc.gc_state.gc_stepmul);
                let budget = if stepmul == 0 {
                    i64::MAX / 2
                } else {
                    (GCSTEPSIZE as i64 / 100) * stepmul
                };
                state.gc.gc_state.gc_debt +=
                    state.gc.gc_state.total_bytes as i64 - state.gc.gc_state.gc_threshold as i64;
                if state.gc_step(budget)? {
                    break;
                }
            }
            let done = state.gc.gc_state.phase == GcPhase::Pause;
            Ok(cx.ret(done))
        }
        b"setpause" => {
            let old = std::mem::replace(&mut state.gc.gc_state.gc_pause, ex as u32);
            Ok(cx.ret(old))
        }
        b"setstepmul" => {
            let old = std::mem::replace(&mut state.gc.gc_state.gc_stepmul, ex as u32);
            Ok(cx.ret(old))
        }
        other => {
            let msg = format!("invalid option '{}'", String::from_utf8_lossy(other));
            Err(cx.state().arg_error(1, &msg))
        }
    }
}

// ---------------------------------------------------------------------------
// select, unpack, next, pairs, ipairs
// ---------------------------------------------------------------------------

/// Implements Lua's `select(index, ...)`. Stays stack-style: it returns
/// its own arguments in place.
///
/// Reference: `luaB_select` in `lbaselib.c`.
pub(crate) fn lua_select(state: &mut LuaState) -> LuaResult<u32> {
    let n = nargs(state) as i64;
    if let Some(Val::Str(r)) = arg_opt(state, 1)
        && state
            .gc
            .string_arena
            .get(r)
            .is_some_and(|s| s.data().first() == Some(&b'#'))
    {
        #[allow(clippy::cast_precision_loss)]
        state.push(Val::Num((n - 1) as f64));
        return Ok(1);
    }
    let mut i = i64::from(check_int(state, 1)?);
    if i < 0 {
        i += n;
    } else if i > n {
        i = n;
    }
    if i < 1 {
        return Err(state.arg_error(1, "index out of range"));
    }
    Ok((n - i) as u32)
}

/// `unpack(list [, i [, j]])`
pub(crate) fn lua_unpack<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let t: STable<'_> = cx.arg(1)?;
    let i = i64::from(cx.arg::<Option<i32>>(2)?.unwrap_or(1));
    let e = match cx.arg::<Option<Value<'_>>>(3)? {
        Some(_) => i64::from(cx.arg::<i32>(3)?),
        None => i64::from(t.len(cx)? as i32),
    };
    let n = e - i + 1;
    if n <= 0 {
        return Ok(Rets::none()); // empty range
    }
    check_stack(cx.nargs(), n as usize, "table too big to unpack")?;
    for k in i..=e {
        let v = t.raw_geti(cx, k);
        cx.push_raw(v);
    }
    Ok(Rets::pushed(n as u32))
}

/// `next(table [, index])`
pub(crate) fn lua_next<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let t: STable<'_> = cx.arg(1)?;
    let key = cx
        .arg::<Option<Value<'_>>>(2)?
        .map_or(Val::Nil, Value::to_val);
    match t.next_raw(cx, key)? {
        Some((k, v)) => Ok(cx.ret((k, v))),
        None => Ok(cx.ret(Option::<f64>::None)),
    }
}

/// The function in upvalue 1 of the running C closure (`lua_upvalueindex(1)`).
fn upvalue1(state: &LuaState) -> Val {
    let func = state.stack_get(state.call_stack[state.ci].func);
    match func {
        Val::Function(r) => match state.gc.closures.get(r) {
            Some(crate::vm::closure::Closure::Rust(rc)) => {
                rc.upvalues.first().copied().unwrap_or(Val::Nil)
            }
            _ => Val::Nil,
        },
        _ => Val::Nil,
    }
}

/// Implements Lua's `pairs(t)`: returns its upvalue (a `next` closure
/// created with it), `t`, and nil.
///
/// Reference: `luaB_pairs` in `lbaselib.c`.
pub(crate) fn lua_pairs(state: &mut LuaState) -> LuaResult<u32> {
    let t = check_table(state, 1)?;
    let next = upvalue1(state);
    state.push(next);
    state.push(Val::Table(t));
    state.push(Val::Nil);
    Ok(3)
}

/// `ipairsaux(t, i)`: `i + 1, t[i + 1]`, or nothing at the first nil.
pub(crate) fn ipairs_aux<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    // `luaL_checkint(L, 2)` comes before `luaL_checktype(L, 1, ...)`.
    let i = i64::from(cx.arg::<i32>(2)?) + 1;
    let t: STable<'_> = cx.arg(1)?;
    let v = t.raw_geti(cx, i);
    if v.is_nil() {
        return Ok(Rets::none());
    }
    Ok(cx.ret((i, v)))
}

/// Implements Lua's `ipairs(t)`: returns its upvalue (`ipairsaux`), `t`,
/// and 0.
///
/// Reference: `luaB_ipairs` in `lbaselib.c`.
pub(crate) fn lua_ipairs(state: &mut LuaState) -> LuaResult<u32> {
    let t = check_table(state, 1)?;
    let aux = upvalue1(state);
    state.push(aux);
    state.push(Val::Table(t));
    state.push(Val::Num(0.0));
    Ok(3)
}

// ---------------------------------------------------------------------------
// getfenv / setfenv
// ---------------------------------------------------------------------------

/// `getfunc`: the function argument 1 names, or the function at the stack
/// level it names (default 1). `Ok(None)` means level 0 (this C function).
fn getfunc(state: &LuaState) -> LuaResult<Val> {
    use crate::stdlib::debug::{StackLevel, resolve_stack_level};
    if let Some(f @ Val::Function(_)) = arg_opt(state, 1) {
        return Ok(f);
    }
    let level = opt_int(state, 1, 1)?;
    if level < 0 {
        return Err(state.arg_error(1, "level must be non-negative"));
    }
    match resolve_stack_level(state, level as usize) {
        Some(StackLevel::Real(ci_idx)) => Ok(state.stack_get(state.call_stack[ci_idx].func)),
        Some(StackLevel::TailCall) => Err(simple_error(format!(
            "no function environment for tail call at level {level}"
        ))),
        None => Err(state.arg_error(1, "invalid level")),
    }
}

/// The environment of `f`, or the thread's globals for C functions.
fn func_env(state: &LuaState, f: Val) -> Val {
    let env = match f {
        Val::Function(r) => match state.gc.closures.get(r) {
            Some(crate::vm::closure::Closure::Lua(lc)) => Some(lc.env),
            _ => None,
        },
        _ => None,
    };
    Val::Table(env.unwrap_or(state.global))
}

/// Implements Lua's `getfenv([f])`.
///
/// Reference: `luaB_getfenv` in `lbaselib.c`.
pub(crate) fn lua_getfenv(state: &mut LuaState) -> LuaResult<u32> {
    let f = getfunc(state)?;
    let env = func_env(state, f);
    state.push(env);
    Ok(1)
}

/// Implements Lua's `setfenv(f, table)`.
///
/// Reference: `luaB_setfenv` in `lbaselib.c`.
pub(crate) fn lua_setfenv(state: &mut LuaState) -> LuaResult<u32> {
    let new_env = check_table(state, 2)?;
    let f = getfunc(state)?;
    // `lua_isnumber(L, 1) && lua_tonumber(L, 1) == 0`: the current thread.
    let is_zero = match arg_opt(state, 1) {
        Some(v @ (Val::Num(_) | Val::Str(_))) => {
            execute::coerce_to_number(v, &state.gc) == Some(0.0)
        }
        _ => false,
    };
    if is_zero {
        state.global = new_env;
        return Ok(0);
    }
    let is_lua = match f {
        Val::Function(r) => state
            .gc
            .closures
            .get(r)
            .is_some_and(crate::vm::closure::Closure::is_lua),
        _ => false,
    };
    let Val::Function(r) = f else {
        return Err(simple_error(
            "'setfenv' cannot change environment of given object",
        ));
    };
    if !is_lua {
        return Err(simple_error(
            "'setfenv' cannot change environment of given object",
        ));
    }
    state.gc.set_closure_env(r, new_env);
    state.push(f);
    Ok(1)
}

// ---------------------------------------------------------------------------
// newproxy
// ---------------------------------------------------------------------------

/// Implements Lua's `newproxy([boolean or proxy])`. Upvalue 1 is a weak
/// table of the metatables `newproxy` created, as in `luaopen_base`.
///
/// Reference: `luaB_newproxy` in `lbaselib.c`.
pub(crate) fn lua_newproxy(state: &mut LuaState) -> LuaResult<u32> {
    let a = arg(state, 1);
    let weak = match upvalue1(state) {
        Val::Table(t) => Some(t),
        _ => None,
    };
    let ud_ref = state.gc.alloc_userdata(Userdata::new(Box::new(())));
    // Anchor the proxy on the stack before allocating anything else.
    state.push(Val::Userdata(ud_ref));
    let mt = if !a.is_truthy() {
        None
    } else if matches!(a, Val::Bool(_)) {
        let mt = state.gc.alloc_table(Table::new());
        if let Some(w) = weak {
            let strings = &state.gc.string_arena;
            if let Some(t) = state.gc.tables.get_mut(w) {
                t.raw_set(Val::Table(mt), Val::Bool(true), strings)?;
            }
            state.gc.barrier_back(w);
        }
        Some(mt)
    } else {
        // A proxy made by newproxy: share its metatable.
        let other_mt = match a {
            Val::Userdata(r) => state.gc.userdata.get(r).and_then(Userdata::metatable),
            _ => None,
        };
        let valid = match (other_mt, weak) {
            (Some(m), Some(w)) => state
                .gc
                .tables
                .get(w)
                .is_some_and(|t| t.get(Val::Table(m), &state.gc.string_arena).is_truthy()),
            _ => false,
        };
        if !valid {
            return Err(state.arg_error(1, "boolean or proxy expected"));
        }
        other_mt
    };
    state.gc.set_userdata_metatable(ud_ref, mt);
    Ok(1)
}

// ---------------------------------------------------------------------------
// loadstring / loadfile / dofile / load
// ---------------------------------------------------------------------------

/// Implements Lua's `loadstring(string [, chunkname])`.
///
/// Reference: `luaB_loadstring` in `lbaselib.c`.
pub(crate) fn lua_loadstring(state: &mut LuaState) -> LuaResult<u32> {
    let source = match arg_opt(state, 1) {
        Some(Val::Str(r)) => state
            .gc
            .string_arena
            .get(r)
            .map(|s| s.data().to_vec())
            .unwrap_or_default(),
        Some(v @ Val::Num(_)) => format!("{v}").into_bytes(),
        _ => return Err(state.type_error(1, "string")),
    };
    // The chunk name defaults to the source itself.
    let name = opt_string(state, 2)?.unwrap_or_else(|| source.clone());
    let name = String::from_utf8_lossy(&name).into_owned();
    load_string_impl(state, &source, &name)
}

/// Reads a file for `luaL_loadfile`: the contents and chunk name, or the
/// `"cannot open <name>"` message.
fn read_chunk_file(fname: Option<&[u8]>) -> Result<(Vec<u8>, String), String> {
    match fname {
        None => {
            use std::io::Read;
            let mut buf = Vec::new();
            std::io::stdin()
                .read_to_end(&mut buf)
                .map_err(|e| format!("cannot read stdin: {}", strerror(&e)))?;
            Ok((buf, "=stdin".to_string()))
        }
        Some(f) => {
            let f = f.iter().position(|&b| b == 0).map_or(f, |end| &f[..end]);
            let name = String::from_utf8_lossy(f).into_owned();
            let contents = std::fs::read(&name)
                .map_err(|e| format!("cannot open {name}: {}", strerror(&e)))?;
            Ok((contents, format!("@{name}")))
        }
    }
}

/// Implements Lua's `loadfile([filename])`.
///
/// Reference: `luaB_loadfile` in `lbaselib.c`.
pub(crate) fn lua_loadfile(state: &mut LuaState) -> LuaResult<u32> {
    let fname = opt_string(state, 1)?;
    match read_chunk_file(fname.as_deref()) {
        Ok((source, name)) => load_string_impl(state, &source, &name),
        Err(msg) => {
            state.push(Val::Nil);
            let m = state.gc.intern_string(msg.as_bytes());
            state.push(Val::Str(m));
            Ok(2)
        }
    }
}

/// Implements Lua's `dofile([filename])`: errors propagate.
///
/// Reference: `luaB_dofile` in `lbaselib.c`.
pub(crate) fn lua_dofile(state: &mut LuaState) -> LuaResult<u32> {
    let fname = opt_string(state, 1)?;
    let (source, chunk_name) = read_chunk_file(fname.as_deref()).map_err(simple_error)?;
    let call_base = state.top;
    if load_string_impl(state, &source, &chunk_name)? != 1 {
        // nil + message: raise the message (`lua_error`).
        let msg = state.stack_get(state.top - 1);
        state.top = call_base;
        state.error_object = Some(msg);
        let text = match msg {
            Val::Str(r) => state
                .gc
                .string_arena
                .get(r)
                .map(|s| String::from_utf8_lossy(s.data()).into_owned())
                .unwrap_or_default(),
            _ => format!("{msg}"),
        };
        return Err(simple_error(text));
    }
    state.call_function(call_base, LUA_MULTRET)?;
    Ok((state.top - call_base) as u32)
}

/// Calls the Lua reader function once and returns its result as bytes.
///
/// Returns `Ok(Some(bytes))` for data, `Ok(None)` for end-of-input (nil
/// or empty string), or `Err` for reader errors.
fn call_load_reader(state: &mut LuaState, func_val: Val) -> Result<Option<Vec<u8>>, LuaError> {
    let call_base = state.top;
    state.ensure_stack(call_base + 2);
    state.stack_set(call_base, func_val);
    state.top = call_base + 1;

    state.call_function(call_base, 1)?;

    let result = state.stack_get(call_base);
    state.top = call_base;

    match result {
        Val::Nil => Ok(None),
        Val::Str(r) => {
            let chunk = state
                .gc
                .string_arena
                .get(r)
                .map(|s| s.data().to_vec())
                .unwrap_or_default();
            if chunk.is_empty() {
                Ok(None)
            } else {
                Ok(Some(chunk))
            }
        }
        _ => Err(simple_error(
            "reader function must return a string".to_string(),
        )),
    }
}

/// Implements Lua's `load(func [, chunkname])`.
///
/// Loads a chunk by streaming data from a reader function. The reader is
/// called on demand as the lexer needs more input, matching PUC-Rio's ZIO
/// model where `luaZ_fill` calls the reader when the buffer is exhausted.
///
/// Binary chunks (starting with `\x1bLua`) are collected eagerly since the
/// undump module requires contiguous data. Text source is streamed through
/// the lexer -> parser -> codegen pipeline.
///
/// Reference: `luaB_load` in `lbaselib.c`.
pub(crate) fn lua_load(state: &mut LuaState) -> LuaResult<u32> {
    // `luaL_optstring(L, 2, "=(load)")` comes before the type check.
    let chunk_name = opt_string(state, 2)?.map_or_else(
        || "=(load)".to_string(),
        |s| String::from_utf8_lossy(&s).into_owned(),
    );
    let Some(func_val @ Val::Function(_)) = arg_opt(state, 1) else {
        return Err(state.type_error(1, "function"));
    };

    // Save state for error recovery (reader calls may modify the call stack).
    let saved_top = state.top;
    let saved_ci = state.ci;
    let saved_n_ccalls = state.n_ccalls;
    let saved_call_depth = state.call_depth;

    // Call the reader once to get the first chunk. This determines whether
    // we have binary data (needs eager collection) or text (can stream).
    let first_chunk = match call_load_reader(state, func_val) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => {
            // Empty input: compile empty source.
            return load_string_impl(state, b"", &chunk_name);
        }
        Err(e) => {
            // Reader error on first call. Restore state and return nil + msg.
            restore_state(state, saved_ci, saved_n_ccalls, saved_call_depth);
            state.top = saved_top;
            state.push(Val::Nil);
            let msg = state.gc.intern_string(e.to_string().as_bytes());
            state.push(Val::Str(msg));
            return Ok(2);
        }
    };

    // Binary chunk detection: first byte is \x1b (LUA_SIGNATURE prefix).
    // The undump module requires the complete binary data upfront.
    if first_chunk.first() == Some(&0x1b) {
        return load_binary_from_reader(
            state,
            func_val,
            first_chunk,
            &chunk_name,
            saved_top,
            saved_ci,
            saved_n_ccalls,
            saved_call_depth,
        );
    }

    // Text source: stream through the lexer on demand.
    //
    // The reader closure reborrows `state` for its entire lifetime. Once
    // compilation finishes (or fails), the Lexer and closure are dropped,
    // releasing the borrow so `state` can be used again.
    let compile_result = {
        let state_ref: &mut LuaState = state;
        let mut reader =
            move || -> Result<Option<Vec<u8>>, LuaError> { call_load_reader(state_ref, func_val) };
        let lexer =
            crate::compiler::lexer::Lexer::from_reader(first_chunk, &mut reader, &chunk_name);
        crate::compiler::compile_with_lexer(lexer, &chunk_name)
    };
    // Borrow of `state` released here; `state` is usable again.

    match compile_result {
        Ok(proto) => {
            let mut proto =
                crate::vm::proto::ProtoRef::try_unwrap(proto).unwrap_or_else(|rc| (*rc).clone());
            crate::patch_string_constants(&mut proto, &mut state.gc);
            let proto = crate::vm::proto::ProtoRef::new(proto);

            let num_upvalues = proto.num_upvalues as usize;
            let mut lua_cl = crate::vm::closure::LuaClosure::new(proto, state.global);
            for _ in 0..num_upvalues {
                let uv = crate::vm::closure::Upvalue::new_closed(Val::Nil);
                let uv_ref = state.gc.alloc_upvalue(uv);
                lua_cl.upvalues.push(uv_ref);
            }
            let closure_ref = state
                .gc
                .alloc_closure(crate::vm::closure::Closure::Lua(lua_cl));
            state.push(Val::Function(closure_ref));
            Ok(1)
        }
        Err(e) => {
            state.push(Val::Nil);
            let msg_bytes = match &e {
                crate::error::LuaError::Syntax(syn) => syn.to_lua_bytes(),
                _ => e.to_string().into_bytes(),
            };
            let msg = state.gc.intern_string(&msg_bytes);
            state.push(Val::Str(msg));
            Ok(2)
        }
    }
}

/// Eagerly collects remaining binary data from the reader and undumps it.
///
/// Binary chunks (precompiled bytecode from `string.dump`) cannot be streamed
/// because the undump module requires a contiguous byte slice.
#[allow(clippy::too_many_arguments)]
fn load_binary_from_reader(
    state: &mut LuaState,
    func_val: Val,
    first_chunk: Vec<u8>,
    chunk_name: &str,
    saved_top: usize,
    saved_ci: usize,
    saved_n_ccalls: u16,
    saved_call_depth: u16,
) -> LuaResult<u32> {
    const MAX_LOAD_SIZE: usize = 10 * 1024 * 1024;
    let mut collected = first_chunk;

    loop {
        match call_load_reader(state, func_val) {
            Ok(Some(bytes)) => {
                collected.extend_from_slice(&bytes);
                if collected.len() > MAX_LOAD_SIZE {
                    break;
                }
            }
            Ok(None) => break,
            Err(e) => {
                restore_state(state, saved_ci, saved_n_ccalls, saved_call_depth);
                state.top = saved_top;
                state.push(Val::Nil);
                let msg = state.gc.intern_string(e.to_string().as_bytes());
                state.push(Val::Str(msg));
                return Ok(2);
            }
        }
    }

    load_string_impl(state, &collected, chunk_name)
}

/// Restores call stack state after a failed reader call or compilation.
fn restore_state(
    state: &mut LuaState,
    saved_ci: usize,
    saved_n_ccalls: u16,
    saved_call_depth: u16,
) {
    state.ci = saved_ci;
    state.base = state.call_stack[state.ci].base;
    state.n_ccalls = saved_n_ccalls;
    state.call_depth = saved_call_depth;
    if state.ci < crate::vm::state::MAXCALLS {
        state.ci_overflow = false;
    }
}

/// Shared implementation for loadstring/loadfile/load: compiles source
/// and pushes either the function or nil+error.
#[allow(clippy::unnecessary_wraps)]
fn load_string_impl(state: &mut LuaState, source: &[u8], name: &str) -> LuaResult<u32> {
    match crate::compile_or_undump(source, name) {
        Ok(proto) => {
            let mut proto =
                crate::vm::proto::ProtoRef::try_unwrap(proto).unwrap_or_else(|rc| (*rc).clone());
            crate::patch_string_constants(&mut proto, &mut state.gc);
            let proto = crate::vm::proto::ProtoRef::new(proto);

            let num_upvalues = proto.num_upvalues as usize;
            let mut lua_cl = crate::vm::closure::LuaClosure::new(proto, state.global);
            // Binary-loaded functions (string.dump) may have upvalues that
            // need fresh nil-valued closed slots. Matches PUC-Rio's
            // luaU_undump which calls luaF_newupval for each nups.
            for _ in 0..num_upvalues {
                let uv = crate::vm::closure::Upvalue::new_closed(Val::Nil);
                let uv_ref = state.gc.alloc_upvalue(uv);
                lua_cl.upvalues.push(uv_ref);
            }
            let closure_ref = state
                .gc
                .alloc_closure(crate::vm::closure::Closure::Lua(lua_cl));
            state.push(Val::Function(closure_ref));
            Ok(1)
        }
        Err(e) => {
            state.push(Val::Nil);
            // Use raw bytes for syntax errors to preserve non-UTF-8 bytes
            // (e.g. \xFF in token names). Falls back to Display for others.
            let msg_bytes = match &e {
                crate::error::LuaError::Syntax(syn) => syn.to_lua_bytes(),
                _ => e.to_string().into_bytes(),
            };
            let msg = state.gc.intern_string(&msg_bytes);
            state.push(Val::Str(msg));
            Ok(2)
        }
    }
}
