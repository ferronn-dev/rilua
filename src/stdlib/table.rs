//! Table library: concat, insert, remove, sort, maxn, getn, setn, foreach, foreachi.
//!
//! Reference: `ltablib.c` in PUC-Rio Lua 5.1.1. Each function follows the
//! C code statement by statement, so argument checks happen in the same
//! order and integers go through C `int` (`luaL_checkint`).

// Native functions share one signature, fallible or not; variable names
// follow `ltablib.c` (t, n, l, u, i, j).
#![allow(clippy::unnecessary_wraps, clippy::many_single_char_names)]

use crate::error::{LuaError, LuaResult, RuntimeError};
use crate::scope::{Function, Rets, Scope, Table, Value};
use crate::vm::value::Val;

type Ret<'s> = LuaResult<Rets<'s>>;

fn simple_error(msg: &str) -> LuaError {
    LuaError::Runtime(RuntimeError {
        message: msg.to_string(),
        level: 0,
        traceback: vec![],
    })
}

/// `aux_getn`: checks that argument `n` is a table and returns it with
/// its length as a C `int`.
fn aux_getn<'s>(cx: &mut Scope<'s>, n: usize) -> LuaResult<(Table<'s>, i64)> {
    let t: Table<'s> = cx.arg(n)?;
    let len = t.len(cx)?;
    Ok((t, i64::from(len as i32)))
}

// ---------------------------------------------------------------------------
// foreach / foreachi (deprecated)
// ---------------------------------------------------------------------------

pub(crate) fn tab_foreachi<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (t, n) = aux_getn(cx, 1)?;
    let f: Function<'_> = cx.arg(2)?;
    for i in 1..=n {
        let v = t.raw_geti(cx, i);
        let r: Val = f.call(cx, (i, v))?;
        if !r.is_nil() {
            return Ok(cx.ret(r));
        }
    }
    Ok(Rets::none())
}

pub(crate) fn tab_foreach<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let t: Table<'_> = cx.arg(1)?;
    let f: Function<'_> = cx.arg(2)?;
    let mut key = Val::Nil;
    while let Some((k, v)) = t.next_raw(cx, key)? {
        // The key must survive the call even if the callback clears its
        // parameter, as it does on PUC-Rio's stack.
        let r = cx.scope(|inner| {
            inner.adopt(k);
            f.call::<_, Val>(inner, (k, v))
        })?;
        if !r.is_nil() {
            return Ok(cx.ret(r));
        }
        key = k;
    }
    Ok(Rets::none())
}

// ---------------------------------------------------------------------------
// maxn / getn / setn
// ---------------------------------------------------------------------------

pub(crate) fn tab_maxn<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let t: Table<'_> = cx.arg(1)?;
    let mut max = 0.0_f64;
    let mut key = Val::Nil;
    while let Some((k, _)) = t.next_raw(cx, key)? {
        if let Val::Num(v) = k
            && v > max
        {
            max = v;
        }
        key = k;
    }
    Ok(cx.ret(max))
}

pub(crate) fn tab_getn<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (_, n) = aux_getn(cx, 1)?;
    Ok(cx.ret(n))
}

pub(crate) fn tab_setn<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let _: Table<'_> = cx.arg(1)?;
    Err(simple_error("'setn' is obsolete"))
}

// ---------------------------------------------------------------------------
// insert / remove
// ---------------------------------------------------------------------------

pub(crate) fn tab_insert<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (t, len) = aux_getn(cx, 1)?;
    let mut e = len + 1; // first empty element
    let pos = match cx.nargs() {
        // Only the value: append.
        2 => e,
        3 => {
            let pos = i64::from(cx.arg::<i32>(2)?);
            if pos > e {
                e = pos; // `grow' the array
            }
            // Move up elements: t[i] = t[i-1].
            let mut i = e;
            while i > pos {
                let v = t.raw_geti(cx, i - 1);
                t.raw_seti(cx, i, v)?;
                i -= 1;
            }
            pos
        }
        _ => return Err(simple_error("wrong number of arguments to 'insert'")),
    };
    // t[pos] = v, the last argument.
    let v: Value<'_> = cx.arg(cx.nargs())?;
    t.raw_seti(cx, pos, v.to_val())?;
    Ok(Rets::none())
}

pub(crate) fn tab_remove<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (t, e) = aux_getn(cx, 1)?;
    let pos: Option<i32> = cx.arg(2)?;
    let mut pos = pos.map_or(e, i64::from);
    if e == 0 {
        return Ok(Rets::none()); // table is `empty'
    }
    let result = t.raw_geti(cx, pos);
    // Pushed now, so it stays rooted while the table changes.
    let rets = cx.ret(result);
    while pos < e {
        let v = t.raw_geti(cx, pos + 1);
        t.raw_seti(cx, pos, v)?;
        pos += 1;
    }
    t.raw_seti(cx, e, Val::Nil)?;
    Ok(rets)
}

// ---------------------------------------------------------------------------
// concat
// ---------------------------------------------------------------------------

pub(crate) fn tab_concat<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    // Argument order follows `tconcat`: sep, table, i, j.
    let sep: Option<Vec<u8>> = cx.arg(2)?;
    let sep = sep.unwrap_or_default();
    let t: Table<'_> = cx.arg(1)?;
    let first: Option<i32> = cx.arg(3)?;
    let first = first.map_or(1, i64::from);
    let last = match cx.arg::<Option<Value<'_>>>(4)? {
        Some(_) => i64::from(cx.arg::<i32>(4)?),
        None => i64::from(t.len(cx)? as i32),
    };

    let mut buf: Vec<u8> = Vec::new();
    let mut i = first;
    while i <= last {
        match t.raw_geti(cx, i) {
            Val::Str(r) => {
                if let Some(s) = cx.state().gc.string_arena.get(r) {
                    buf.extend_from_slice(s.data());
                }
            }
            v @ Val::Num(_) => buf.extend_from_slice(format!("{v}").as_bytes()),
            _ => {
                return Err(cx.state().arg_error(1, "table contains non-strings"));
            }
        }
        if i != last {
            buf.extend_from_slice(&sep);
        }
        i += 1;
    }
    Ok(cx.ret(buf))
}

// ---------------------------------------------------------------------------
// sort
// ---------------------------------------------------------------------------

pub(crate) fn tab_sort<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (t, n) = aux_getn(cx, 1)?;
    let comp = match cx.arg::<Option<Value<'_>>>(2)? {
        Some(_) => Some(cx.arg::<Function<'_>>(2)?),
        None => None,
    };
    auxsort(cx, t, 1, n, comp)?;
    Ok(Rets::none())
}

/// `sort_comp`: `comp(a, b)`, or `a < b` with `__lt` (`lua_lessthan`).
/// Both values are call arguments, so they stay rooted during the call.
fn sort_comp(cx: &mut Scope<'_>, comp: Option<Function<'_>>, a: Val, b: Val) -> LuaResult<bool> {
    match comp {
        Some(f) => f.call(cx, (a, b)),
        None => cx.state().api_lessthan(a, b),
    }
}

/// Quicksort from `ltablib.c` (Sedgewick), sorting `t[l..=u]`.
fn auxsort(
    cx: &mut Scope<'_>,
    t: Table<'_>,
    mut l: i64,
    mut u: i64,
    comp: Option<Function<'_>>,
) -> LuaResult<()> {
    while l < u {
        // Sort elements a[l], a[(l+u)/2] and a[u].
        let al = t.raw_geti(cx, l);
        let au = t.raw_geti(cx, u);
        if sort_comp(cx, comp, au, al)? {
            // a[u] < a[l]: swap.
            t.raw_seti(cx, l, au)?;
            t.raw_seti(cx, u, al)?;
        }
        if u - l == 1 {
            break; // only 2 elements
        }
        let mut i = i64::midpoint(l, u);
        let ai = t.raw_geti(cx, i);
        let al = t.raw_geti(cx, l);
        if sort_comp(cx, comp, ai, al)? {
            // a[i] < a[l]
            t.raw_seti(cx, i, al)?;
            t.raw_seti(cx, l, ai)?;
        } else {
            let au = t.raw_geti(cx, u);
            if sort_comp(cx, comp, au, ai)? {
                // a[u] < a[i]
                t.raw_seti(cx, i, au)?;
                t.raw_seti(cx, u, ai)?;
            }
        }
        if u - l == 2 {
            break; // only 3 elements
        }
        // The pivot P lives on PUC-Rio's stack for the whole partition;
        // root it in a nested scope for the same span.
        let ni = cx.scope(|cx| -> LuaResult<i64> {
            let pivot = t.raw_geti(cx, i);
            cx.adopt(pivot);
            let au1 = t.raw_geti(cx, u - 1);
            t.raw_seti(cx, i, au1)?;
            t.raw_seti(cx, u - 1, pivot)?;
            // a[l] <= P == a[u-1] <= a[u]; sort from l+1 to u-2.
            let mut i = l;
            let mut j = u - 1;
            loop {
                // Repeat ++i until a[i] >= P.
                loop {
                    i += 1;
                    let ai = t.raw_geti(cx, i);
                    if !sort_comp(cx, comp, ai, pivot)? {
                        break;
                    }
                    if i > u {
                        return Err(simple_error("invalid order function for sorting"));
                    }
                }
                // Repeat --j until a[j] <= P.
                loop {
                    j -= 1;
                    let aj = t.raw_geti(cx, j);
                    if !sort_comp(cx, comp, pivot, aj)? {
                        break;
                    }
                    if j < l {
                        return Err(simple_error("invalid order function for sorting"));
                    }
                }
                if j < i {
                    break;
                }
                let ai = t.raw_geti(cx, i);
                let aj = t.raw_geti(cx, j);
                t.raw_seti(cx, i, aj)?;
                t.raw_seti(cx, j, ai)?;
            }
            Ok(i)
        })?;
        i = ni;
        // Swap the pivot (a[u-1]) with a[i].
        let au1 = t.raw_geti(cx, u - 1);
        let ai = t.raw_geti(cx, i);
        t.raw_seti(cx, u - 1, ai)?;
        t.raw_seti(cx, i, au1)?;
        // a[l..i-1] <= a[i] == P <= a[i+1..u]. Recurse into the smaller
        // half and loop on the larger one.
        // (`ltablib.c`: `j=l; i=i-1; l=i+2;` or `j=i+1; i=u; u=j-2;`.)
        let (lo, hi) = if i - l < u - i {
            let range = (l, i - 1);
            l = i + 1;
            range
        } else {
            let range = (i + 1, u);
            u = i - 1;
            range
        };
        auxsort(cx, t, lo, hi, comp)?;
    }
    Ok(())
}
