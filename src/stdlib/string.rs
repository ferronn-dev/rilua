//! String library: pattern matching, formatting, string manipulation.
//!
//! Reference: `lstrlib.c` in PUC-Rio Lua 5.1.1. The entry points follow the
//! C code statement by statement: argument checks happen in the same
//! order, integers go through `luaL_checkint`/`luaL_checkinteger`, and
//! strings handed to C functions (patterns, formats) end at their first
//! NUL, as C sees them.

// Native functions share one signature, fallible or not.
#![allow(clippy::unnecessary_wraps)]

use crate::error::{LuaError, LuaResult, RuntimeError};
use crate::scope::{Function, LuaStr, Rets, Scope, Table, Value, Variadic};
use crate::vm::state::LuaState;
use crate::vm::value::Val;

type Ret<'s> = LuaResult<Rets<'s>>;

fn runtime_error(msg: impl Into<String>) -> LuaError {
    LuaError::Runtime(RuntimeError {
        message: msg.into(),
        level: 0,
        traceback: vec![],
    })
}

/// Relative string position: negative means back from end.
/// PUC-Rio's `posrelat`.
fn posrelat(pos: i64, len: usize) -> i64 {
    if pos >= 0 { pos } else { pos + len as i64 + 1 }
}

/// The C-string view of a Lua string: everything before the first NUL.
fn c_str(bytes: &[u8]) -> &[u8] {
    bytes
        .iter()
        .position(|&b| b == 0)
        .map_or(bytes, |end| &bytes[..end])
}

/// `luaL_checklstring`: the argument's bytes (numbers convert in place).
fn check_bytes(cx: &mut Scope<'_>, n: usize) -> LuaResult<Vec<u8>> {
    let s: LuaStr<'_> = cx.arg(n)?;
    Ok(s.as_bytes(cx).to_vec())
}

// ---------------------------------------------------------------------------
// len, sub, reverse, lower, upper, rep, byte, char
// ---------------------------------------------------------------------------

/// `string.len(s)`
pub(crate) fn str_len<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let s: LuaStr<'_> = cx.arg(1)?;
    let n = s.as_bytes(cx).len();
    Ok(cx.ret(n))
}

/// `string.sub(s, i [, j])`
pub(crate) fn str_sub<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let s: LuaStr<'_> = cx.arg(1)?;
    let l = s.as_bytes(cx).len();
    let start = posrelat(cx.arg::<i64>(2)?, l).max(1);
    let end = posrelat(cx.arg::<Option<i64>>(3)?.unwrap_or(-1), l).min(l as i64);
    let sub = if start <= end {
        s.as_bytes(cx)[(start - 1) as usize..end as usize].to_vec()
    } else {
        Vec::new()
    };
    Ok(cx.ret(sub))
}

/// `string.reverse(s)`
pub(crate) fn str_reverse<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let mut s = check_bytes(cx, 1)?;
    s.reverse();
    Ok(cx.ret(s))
}

/// `string.lower(s)` -- C `tolower` per byte (locale-aware).
#[allow(unsafe_code)]
pub(crate) fn str_lower<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let mut s = check_bytes(cx, 1)?;
    for c in &mut s {
        *c = unsafe { tolower(i32::from(*c)) as u8 };
    }
    Ok(cx.ret(s))
}

/// `string.upper(s)` -- C `toupper` per byte (locale-aware).
#[allow(unsafe_code)]
pub(crate) fn str_upper<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let mut s = check_bytes(cx, 1)?;
    for c in &mut s {
        *c = unsafe { toupper(i32::from(*c)) as u8 };
    }
    Ok(cx.ret(s))
}

/// PUC-Rio 32-bit limit: ~4GB. Use same limit for cross-platform consistency.
const MAX_STRING_SIZE: usize = (u32::MAX - 2) as usize;

/// `string.rep(s, n)`
pub(crate) fn str_rep<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let s = check_bytes(cx, 1)?;
    let n: i32 = cx.arg(2)?;
    if n <= 0 {
        return Ok(cx.ret(""));
    }
    let n = n as usize;
    let total = s.len().saturating_mul(n);
    if total > MAX_STRING_SIZE {
        return Err(runtime_error("string length overflow"));
    }
    Ok(cx.ret(s.repeat(n)))
}

/// `string.byte(s [, i [, j]])`
pub(crate) fn str_byte<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let s: LuaStr<'_> = cx.arg(1)?;
    let l = s.as_bytes(cx).len();
    let posi = posrelat(cx.arg::<Option<i64>>(2)?.unwrap_or(1), l);
    let pose = posrelat(cx.arg::<Option<i64>>(3)?.unwrap_or(posi), l);
    let posi = posi.max(1);
    // C compares `(size_t)pose > l`: a negative end counts as huge.
    let pose = if pose < 0 || pose as usize > l {
        l as i64
    } else {
        pose
    };
    if posi > pose {
        return Ok(Rets::none()); // empty interval
    }
    let bytes = s.as_bytes(cx)[(posi - 1) as usize..pose as usize].to_vec();
    for &b in &bytes {
        cx.push_raw(Val::Num(f64::from(b)));
    }
    Ok(Rets::pushed(bytes.len() as u32))
}

/// `string.char(...)`
pub(crate) fn str_char<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let mut buf = Vec::with_capacity(cx.nargs());
    for i in 1..=cx.nargs() {
        let c: i32 = cx.arg(i)?;
        // `luaL_argcheck(L, uchar(c) == c, i, "invalid value")`
        let Ok(byte) = u8::try_from(c) else {
            return Err(cx.state().arg_error(i, "invalid value"));
        };
        buf.push(byte);
    }
    Ok(cx.ret(buf))
}

/// `string.dump(function)`
pub(crate) fn str_dump<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let f: Function<'_> = cx.arg(1)?;
    let state = cx.state();
    let proto = match f.to_val() {
        Val::Function(r) => match state.gc.closures.get(r) {
            Some(crate::vm::closure::Closure::Lua(lc)) => {
                Some(crate::vm::proto::ProtoRef::clone(&lc.proto))
            }
            _ => None,
        },
        _ => None,
    };
    let Some(proto) = proto else {
        return Err(runtime_error("unable to dump given function"));
    };
    let bytes = crate::vm::dump::dump(&proto, Some(&state.gc.string_arena), false);
    Ok(cx.ret(bytes))
}

// ---------------------------------------------------------------------------
// string.format
// ---------------------------------------------------------------------------

/// Maximum number of captures for pattern matching.
const LUA_MAXCAPTURES: usize = 32;

/// Size of the buffer `str_format` gives `sprintf` for one item.
const MAX_ITEM: usize = 512;

/// Valid flags in a format specification. In C, `strchr(FLAGS, c)` also
/// finds the terminating NUL, so a NUL byte counts as a flag too.
const FLAGS: &[u8] = b"-+ #0";

/// One argument for a formatted item, typed as `str_format` casts it.
enum CArg<'a> {
    /// `(int)luaL_checknumber`, for `%c`.
    Char(i32),
    /// `(long)luaL_checknumber`, for `%d` / `%i`.
    Int(i64),
    /// `(unsigned long)luaL_checknumber`, for `%o` / `%u` / `%x` / `%X`.
    Uint(u64),
    /// `(double)luaL_checknumber`, for `%e` / `%E` / `%f` / `%g` / `%G`.
    Float(f64),
    /// A C string, for `%s`.
    Str(&'a [u8]),
}

/// `(int)d` as x86-64 converts it: out-of-range and NaN give `INT_MIN`.
fn c_double_to_int(d: f64) -> i32 {
    if (-2_147_483_648.0..2_147_483_648.0).contains(&d) {
        d as i32
    } else {
        i32::MIN
    }
}

/// `(unsigned long)d` as gcc compiles it on x86-64: values below 2^63 go
/// through a signed conversion (so negatives wrap), larger ones are offset
/// by 2^63 first.
fn c_double_to_ulong(d: f64) -> u64 {
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    if d < TWO_63 {
        crate::scope::lua_integer(d) as u64
    } else {
        (crate::scope::lua_integer(d - TWO_63) as u64) ^ (1 << 63)
    }
}

/// `sprintf(buff, form, arg)` followed by `strlen(buff)`, as `str_format`
/// adds each item. Appends to `out`.
#[cfg(not(target_arch = "wasm32"))]
#[allow(unsafe_code)]
fn c_sprintf(out: &mut Vec<u8>, form: &[u8], arg: &CArg<'_>) {
    use crate::platform::snprintf;
    // `MAX_FORMAT` in C is about 20 bytes; `scan_format` keeps forms short.
    let mut fmt = [0u8; 32];
    let flen = form.len().min(fmt.len() - 1);
    fmt[..flen].copy_from_slice(&form[..flen]);
    let mut buf = [0u8; MAX_ITEM];
    let (p, n, f) = (buf.as_mut_ptr(), buf.len(), fmt.as_ptr());
    // SAFETY: `fmt` is NUL-terminated and, by construction in
    // `scan_format`, holds only `%`, flags, digits, `.`, `l` and the
    // conversion letter that `arg` was typed for. snprintf never writes
    // past `n` bytes.
    unsafe {
        match arg {
            CArg::Char(c) => snprintf(p, n, f, *c),
            CArg::Int(v) => snprintf(p, n, f, *v),
            CArg::Uint(v) => snprintf(p, n, f, *v),
            CArg::Float(d) => snprintf(p, n, f, *d),
            CArg::Str(s) => {
                let mut cs = c_str(s).to_vec();
                cs.push(0);
                snprintf(p, n, f, cs.as_ptr())
            }
        };
    }
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    out.extend_from_slice(&buf[..len]);
}

/// Pure-Rust fallback where there is no C library.
#[cfg(target_arch = "wasm32")]
fn c_sprintf(out_buf: &mut Vec<u8>, form: &[u8], arg: &CArg<'_>) {
    use portable_format::{FormatArg, format_string_with_spec_bytes, format_with_spec};
    // Drop the `l` length modifier the Rust formatter does not expect.
    let spec: Vec<u8> = form.iter().copied().filter(|&b| b != b'l').collect();
    let out = match arg {
        CArg::Char(c) => vec![*c as u8],
        CArg::Int(v) => format_with_spec(&spec, &FormatArg::Int(*v)).into_bytes(),
        CArg::Uint(v) => {
            let fa = match spec.last() {
                Some(b'o') => FormatArg::Oct(*v),
                Some(b'x') => FormatArg::Hex(*v),
                Some(b'X') => FormatArg::HexUpper(*v),
                _ => FormatArg::Uint(*v),
            };
            format_with_spec(&spec, &fa).into_bytes()
        }
        CArg::Float(d) => format_with_spec(&spec, &FormatArg::Float(*d)).into_bytes(),
        CArg::Str(s) => format_string_with_spec_bytes(&spec, c_str(s)),
    };
    let len = out.iter().position(|&b| b == 0).unwrap_or(out.len());
    out_buf.extend_from_slice(&out[..len]);
}

/// `scanformat`: reads flags, width and precision starting at `start` and
/// returns (form, index of the conversion character). Bytes at and past
/// the end of the format read as NUL, Lua's string terminator.
fn scan_format(fmt: &[u8], start: usize) -> LuaResult<(Vec<u8>, usize)> {
    let at = |i: usize| fmt.get(i).copied().unwrap_or(0);
    let mut p = start;
    // `while (strchr(FLAGS, *p)) p++;`, stopping past the terminator
    // instead of reading beyond the string.
    while p <= fmt.len() && (at(p) == 0 || FLAGS.contains(&at(p))) {
        p += 1;
    }
    if p - start > FLAGS.len() {
        return Err(runtime_error("invalid format (repeated flags)"));
    }
    if at(p).is_ascii_digit() {
        p += 1; // width
    }
    if at(p).is_ascii_digit() {
        p += 1; // (2 digits at most)
    }
    if at(p) == b'.' {
        p += 1;
        if at(p).is_ascii_digit() {
            p += 1; // precision
        }
        if at(p).is_ascii_digit() {
            p += 1; // (2 digits at most)
        }
    }
    if at(p).is_ascii_digit() {
        return Err(runtime_error(
            "invalid format (width or precision too long)",
        ));
    }
    // `*form++ = '%'; strncpy(form, strfrmt, p - strfrmt + 1);`
    let mut form = vec![b'%'];
    for i in start..=p {
        let c = at(i);
        if c == 0 {
            break; // strncpy stops at NUL
        }
        form.push(c);
    }
    Ok((form, p))
}

/// The precision of a bare `%f` (6) or `%.Nf`, or `None` for any other
/// form.
fn fixed_precision(form: &[u8]) -> Option<usize> {
    match form {
        b"%f" => Some(6),
        [b'%', b'.', digits @ .., b'f'] if digits.len() <= 2 => {
            // `%.f` means precision 0, as in C.
            Some(
                digits
                    .iter()
                    .fold(0, |acc, d| acc * 10 + usize::from(d - b'0')),
            )
        }
        _ => None,
    }
}

/// Appends `v` in decimal, as `sprintf("%ld", v)` does.
fn push_decimal(out: &mut Vec<u8>, v: i64) {
    let mut digits = [0u8; 20];
    let mut n = v.unsigned_abs();
    let mut i = digits.len();
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if v < 0 {
        out.push(b'-');
    }
    out.extend_from_slice(&digits[i..]);
}

/// `addintlen`: inserts `LUA_INTFRMLEN` (`"l"`) before the conversion.
fn add_int_len(form: &mut Vec<u8>) {
    if let Some(spec) = form.pop() {
        form.push(b'l');
        form.push(spec);
    }
}

/// `addquoted`: `%q`.
fn add_quoted(buf: &mut Vec<u8>, s: &[u8]) {
    buf.push(b'"');
    for &c in s {
        match c {
            b'"' | b'\\' | b'\n' => {
                buf.push(b'\\');
                buf.push(c);
            }
            b'\r' => buf.extend_from_slice(b"\\r"),
            0 => buf.extend_from_slice(b"\\000"),
            _ => buf.push(c),
        }
    }
    buf.push(b'"');
}

/// `string.format(formatstring, ...)`
pub(crate) fn str_format<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let fmt = check_bytes(cx, 1)?;
    let mut arg = 1;
    let mut out = Vec::with_capacity(fmt.len());
    let mut i = 0;
    while i < fmt.len() {
        if fmt[i] != b'%' {
            out.push(fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        if fmt.get(i) == Some(&b'%') {
            out.push(b'%'); // %%
            i += 1;
            continue;
        }
        // Format item.
        arg += 1;
        let (mut form, p) = scan_format(&fmt, i)?;
        let conv = fmt.get(p).copied().unwrap_or(0);
        i = p + 1;
        // A bare `%d` / `%i` / `%s` (no flags, width or precision) is
        // formatted directly; the output is what `sprintf` would produce.
        let bare = form.len() == 2;
        match conv {
            b'c' => {
                let d: f64 = cx.arg(arg)?;
                c_sprintf(&mut out, &form, &CArg::Char(c_double_to_int(d)));
            }
            b'd' | b'i' => {
                let d: f64 = cx.arg(arg)?;
                let v = crate::scope::lua_integer(d);
                if bare {
                    push_decimal(&mut out, v);
                } else {
                    add_int_len(&mut form);
                    c_sprintf(&mut out, &form, &CArg::Int(v));
                }
            }
            b'o' | b'u' | b'x' | b'X' => {
                add_int_len(&mut form);
                let d: f64 = cx.arg(arg)?;
                c_sprintf(&mut out, &form, &CArg::Uint(c_double_to_ulong(d)));
            }
            b'e' | b'E' | b'f' | b'g' | b'G' => {
                let d: f64 = cx.arg(arg)?;
                match fixed_precision(&form) {
                    // `%f` / `%.Nf` of a finite number: Rust's fixed-point
                    // formatting rounds the exact binary value like glibc
                    // (checked against PUC-Rio on 32,192 values).
                    Some(prec) if d.is_finite() => {
                        use std::io::Write as _;
                        let _ = write!(out, "{d:.prec$}");
                    }
                    _ => c_sprintf(&mut out, &form, &CArg::Float(d)),
                }
            }
            b'q' => {
                let s: LuaStr<'_> = cx.arg(arg)?;
                add_quoted(&mut out, s.as_bytes(cx));
            }
            b's' => {
                let s: LuaStr<'_> = cx.arg(arg)?;
                let bytes = s.as_bytes(cx);
                if !form.contains(&b'.') && bytes.len() >= 100 {
                    // No precision and too long to format: keep it whole.
                    out.extend_from_slice(bytes);
                } else if bare {
                    // `sprintf("%s")` copies up to the first NUL.
                    out.extend_from_slice(c_str(bytes));
                } else {
                    c_sprintf(&mut out, &form, &CArg::Str(bytes));
                }
            }
            _ => {
                // `luaL_error(L, "invalid option '%%%c' to 'format'", ...)`;
                // `%c` of a NUL adds nothing.
                let mut msg = b"invalid option '%".to_vec();
                if conv != 0 {
                    msg.push(conv);
                }
                msg.extend_from_slice(b"' to 'format'");
                return Err(runtime_error(String::from_utf8_lossy(&msg).into_owned()));
            }
        }
    }
    Ok(cx.ret(out))
}

/// Pure-Rust printf emulation, used where there is no C library (WASM).
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod portable_format {
    /// Format argument types for the spec formatter.
    pub(super) enum FormatArg {
        Int(i64),
        Uint(u64),
        Oct(u64),
        Hex(u64),
        HexUpper(u64),
        Float(f64),
    }

    /// Formats a value using a C-style format specifier.
    ///
    /// We parse the spec manually to extract flags, width, precision, then
    /// use Rust's formatting to approximate C printf behavior.
    pub(super) fn format_with_spec(spec: &[u8], arg: &FormatArg) -> String {
        // Parse flags, width, precision from spec like "%-10.3f" using byte indices.
        let mut flags = Vec::new();
        let mut width: Option<usize> = None;
        let mut precision: Option<usize> = None;

        let mut idx = 1; // Skip '%'.

        // Parse flags.
        while idx < spec.len() && b"-+ #0".contains(&spec[idx]) {
            flags.push(spec[idx]);
            idx += 1;
        }

        // Parse width.
        let width_start = idx;
        while idx < spec.len() && spec[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx > width_start {
            width = std::str::from_utf8(&spec[width_start..idx])
                .ok()
                .and_then(|s| s.parse().ok());
        }

        // Parse precision.
        if idx < spec.len() && spec[idx] == b'.' {
            idx += 1;
            let prec_start = idx;
            while idx < spec.len() && spec[idx].is_ascii_digit() {
                idx += 1;
            }
            precision = if idx > prec_start {
                std::str::from_utf8(&spec[prec_start..idx])
                    .ok()
                    .and_then(|s| s.parse().ok())
            } else {
                Some(0)
            };
        }

        let left_align = flags.contains(&b'-');
        let pad_zero = flags.contains(&b'0') && !left_align;
        let plus_sign = flags.contains(&b'+');
        let space_sign = flags.contains(&b' ');
        // let _alt = flags.contains(&b'#'); // Not used in current formatting.
        let w = width.unwrap_or(0);

        match *arg {
            FormatArg::Int(n) => {
                let sign = if n < 0 {
                    "-"
                } else if plus_sign {
                    "+"
                } else if space_sign {
                    " "
                } else {
                    ""
                };
                let abs = n.unsigned_abs();
                let digits = format!("{abs}");
                pad_number(sign, &digits, w, left_align, pad_zero)
            }
            FormatArg::Uint(n) => {
                let digits = format!("{n}");
                pad_number("", &digits, w, left_align, pad_zero)
            }
            FormatArg::Oct(n) => {
                let digits = format!("{n:o}");
                let prefix = if spec[spec.len() - 1] == b'#' && n != 0 {
                    "0"
                } else {
                    ""
                };
                pad_number(prefix, &digits, w, left_align, pad_zero)
            }
            FormatArg::Hex(n) => {
                let digits = format!("{n:x}");
                let prefix = if spec[spec.len() - 1] == b'#' {
                    "0x"
                } else {
                    ""
                };
                pad_number(prefix, &digits, w, left_align, pad_zero)
            }
            FormatArg::HexUpper(n) => {
                let digits = format!("{n:X}");
                let prefix = if spec[spec.len() - 1] == b'#' {
                    "0X"
                } else {
                    ""
                };
                pad_number(prefix, &digits, w, left_align, pad_zero)
            }
            FormatArg::Float(n) => format_float(
                n, spec, w, precision, left_align, pad_zero, plus_sign, space_sign,
            ),
        }
    }

    /// Pads a number with sign/prefix, digits, and appropriate padding.
    fn pad_number(
        sign: &str,
        digits: &str,
        width: usize,
        left_align: bool,
        pad_zero: bool,
    ) -> String {
        let total = sign.len() + digits.len();
        if total >= width {
            return format!("{sign}{digits}");
        }
        let padding = width - total;
        if left_align {
            format!("{sign}{digits}{:padding$}", "")
        } else if pad_zero {
            format!("{sign}{:0>padding$}{digits}", "")
        } else {
            format!("{:>padding$}{sign}{digits}", "")
        }
    }

    /// Normalizes the exponent in scientific notation strings to match C printf:
    /// - Always includes a sign (`e+10` not `e10`)
    /// - Pads to at least 2 digits (`e+05` not `e+5`)
    fn normalize_exponent_sign(s: &str) -> String {
        if let Some(e_pos) = s.find(['e', 'E']) {
            let (before, exp_part) = s.split_at(e_pos);
            let e_char = &exp_part[..1];
            let exp_digits = &exp_part[1..];
            // Separate sign and digits.
            let (sign, digits) = if let Some(rest) = exp_digits.strip_prefix('-') {
                ("-", rest)
            } else if let Some(rest) = exp_digits.strip_prefix('+') {
                ("+", rest)
            } else {
                ("+", exp_digits)
            };
            // C printf pads exponent to at least 2 digits.
            if digits.len() < 2 {
                format!("{before}{e_char}{sign}0{digits}")
            } else {
                format!("{before}{e_char}{sign}{digits}")
            }
        } else {
            s.to_string()
        }
    }

    /// Formats a float value with the given spec.
    ///
    /// The parameter count mirrors PUC-Rio's format spec fields: value, spec chars,
    /// width, precision, and four boolean flags. Grouping into a struct would add
    /// indirection without reducing complexity since this is the only call site.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn format_float(
        n: f64,
        spec: &[u8],
        width: usize,
        precision: Option<usize>,
        left_align: bool,
        pad_zero: bool,
        plus_sign: bool,
        space_sign: bool,
    ) -> String {
        let spec_char = spec[spec.len() - 1] as char;
        let prec = precision.unwrap_or(6);

        // Handle NaN and infinity specially to match C printf behavior.
        if n.is_nan() || n.is_infinite() {
            let upper = matches!(spec_char, 'E' | 'G');
            let mut formatted = if n.is_nan() {
                if upper {
                    "nan".to_uppercase()
                } else {
                    "nan".to_string()
                }
            } else if upper {
                "inf".to_uppercase()
            } else {
                "inf".to_string()
            };
            // Sign handling.
            if n.is_sign_negative() {
                formatted.insert(0, '-');
            } else if plus_sign {
                formatted.insert(0, '+');
            } else if space_sign {
                formatted.insert(0, ' ');
            }
            // Pad to width.
            if formatted.len() >= width {
                return formatted;
            }
            let padding = width - formatted.len();
            return if left_align {
                format!("{formatted}{:padding$}", "")
            } else {
                format!("{:>padding$}{formatted}", "")
            };
        }

        let mut formatted = match spec_char {
            'f' => format!("{n:.prec$}"),
            'e' => normalize_exponent_sign(&format!("{n:.prec$e}")),
            'E' => normalize_exponent_sign(&format!("{n:.prec$E}")),
            'g' | 'G' => {
                // %g: use %e if exponent < -4 or >= precision, else %f.
                // Remove trailing zeros from fractional part.
                let effective_prec = if prec == 0 { 1 } else { prec };
                format_g(n, effective_prec, spec_char == 'G')
            }
            _ => format!("{n}"),
        };

        // Add sign if needed.
        if n >= 0.0 && !n.is_nan() {
            if plus_sign {
                formatted.insert(0, '+');
            } else if space_sign {
                formatted.insert(0, ' ');
            }
        }

        // Pad to width.
        if formatted.len() >= width {
            formatted
        } else {
            let padding = width - formatted.len();
            if left_align {
                format!("{formatted}{:padding$}", "")
            } else if pad_zero {
                // Insert zeros after sign.
                if formatted.starts_with('-')
                    || formatted.starts_with('+')
                    || formatted.starts_with(' ')
                {
                    let (sign, rest) = formatted.split_at(1);
                    format!("{sign}{:0>padding$}{rest}", "")
                } else {
                    format!("{:0>padding$}{formatted}", "")
                }
            } else {
                format!("{:>padding$}{formatted}", "")
            }
        }
    }

    /// Format a float using %g/%G rules.
    fn format_g(n: f64, prec: usize, upper: bool) -> String {
        // Special cases: NaN and infinity are handled by format_float's sign logic,
        // but we need to handle them here for standalone %g calls.
        if n.is_nan() {
            // Match C printf: lowercase, with sign.
            return if upper {
                if n.is_sign_negative() {
                    "-NAN".to_string()
                } else {
                    "NAN".to_string()
                }
            } else if n.is_sign_negative() {
                "-nan".to_string()
            } else {
                "nan".to_string()
            };
        }
        if n.is_infinite() {
            return if upper {
                if n < 0.0 {
                    "-INF".to_string()
                } else {
                    "INF".to_string()
                }
            } else if n < 0.0 {
                "-inf".to_string()
            } else {
                "inf".to_string()
            };
        }
        if n == 0.0 {
            // Preserve negative zero.
            return if n.is_sign_negative() {
                "-0".to_string()
            } else {
                "0".to_string()
            };
        }

        // Use scientific notation to determine which format to use.
        let exp = if n == 0.0 {
            0
        } else {
            n.abs().log10().floor() as i32
        };

        if exp < -4 || exp >= prec as i32 {
            // Use %e format, then strip trailing zeros.
            let e_prec = prec.saturating_sub(1);
            let formatted = if upper {
                format!("{n:.e_prec$E}")
            } else {
                format!("{n:.e_prec$e}")
            };
            strip_trailing_zeros_scientific(&formatted)
        } else {
            // Use %f format with adjusted precision, then strip trailing zeros.
            // prec = total significant digits, exp+1 = digits before decimal point.
            // When exp is negative, we need MORE fractional digits, not fewer.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let f_prec = (prec as i32 - (exp + 1)).max(0) as usize;
            let formatted = format!("{n:.f_prec$}");
            strip_trailing_zeros_fixed(&formatted)
        }
    }

    /// Strip trailing zeros from a fixed-point formatted number.
    fn strip_trailing_zeros_fixed(s: &str) -> String {
        if s.contains('.') {
            let trimmed = s.trim_end_matches('0');
            let trimmed = trimmed.trim_end_matches('.');
            trimmed.to_string()
        } else {
            s.to_string()
        }
    }

    /// Strip trailing zeros from a scientific notation number.
    /// Also normalizes the exponent to always include a sign (C printf compat).
    fn strip_trailing_zeros_scientific(s: &str) -> String {
        // Split at 'e' or 'E'.
        if let Some(e_pos) = s.find(['e', 'E']) {
            let (mantissa, exp_part) = s.split_at(e_pos);
            let trimmed = strip_trailing_zeros_fixed(mantissa);
            // Recombine with normalized exponent sign.
            normalize_exponent_sign(&format!("{trimmed}{exp_part}"))
        } else {
            s.to_string()
        }
    }

    /// Format a string with width/precision from a `%s` specifier.
    /// Lua strings are byte arrays; we must avoid any UTF-8 conversion so that
    /// raw bytes (like 0xed) pass through unchanged.
    pub(super) fn format_string_with_spec_bytes(spec: &[u8], s: &[u8]) -> Vec<u8> {
        let mut idx = 1; // Skip '%'.

        let mut left_align = false;
        while idx < spec.len() && b"-+ #0".contains(&spec[idx]) {
            if spec[idx] == b'-' {
                left_align = true;
            }
            idx += 1;
        }

        let mut width: Option<usize> = None;
        let width_start = idx;
        while idx < spec.len() && spec[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx > width_start {
            width = std::str::from_utf8(&spec[width_start..idx])
                .ok()
                .and_then(|s| s.parse().ok());
        }

        let precision = if idx < spec.len() && spec[idx] == b'.' {
            idx += 1;
            let prec_start = idx;
            while idx < spec.len() && spec[idx].is_ascii_digit() {
                idx += 1;
            }
            if idx > prec_start {
                std::str::from_utf8(&spec[prec_start..idx])
                    .ok()
                    .and_then(|s| s.parse().ok())
            } else {
                Some(0)
            }
        } else {
            None
        };

        // Apply precision (truncate string at byte level).
        let truncated = if let Some(prec) = precision {
            if prec < s.len() { &s[..prec] } else { s }
        } else {
            s
        };

        // Apply width.
        let w = width.unwrap_or(0);
        if truncated.len() >= w {
            truncated.to_vec()
        } else {
            let padding = w - truncated.len();
            let mut out = Vec::with_capacity(w);
            if left_align {
                out.extend_from_slice(truncated);
                out.resize(out.len() + padding, b' ');
            } else {
                out.resize(padding, b' ');
                out.extend_from_slice(truncated);
            }
            out
        }
    }
}

// ---------------------------------------------------------------------------
// Pattern matching engine
// ---------------------------------------------------------------------------

/// Match state for pattern matching operations.
struct MatchState<'a> {
    /// Source string being searched.
    src: &'a [u8],
    /// Pattern string.
    pat: &'a [u8],
    /// Captures.
    captures: Vec<Capture>,
    /// Number of open (incomplete) captures.
    level: usize,
    /// Recursion depth counter for match_ function.
    depth: u32,
}

/// A pattern capture result.
#[derive(Clone, Copy)]
struct Capture {
    /// Start position in source string.
    start: usize,
    /// Length of capture. `CAP_UNFINISHED` = not yet closed,
    /// `CAP_POSITION` = position capture.
    len: CaptureLen,
}

#[derive(Clone, Copy)]
enum CaptureLen {
    Finished(usize),
    Unfinished,
    Position,
}

fn malformed(msg: &str) -> LuaError {
    LuaError::Runtime(RuntimeError {
        message: msg.to_string(),
        level: 0,
        traceback: vec![],
    })
}

/// Maximum recursion depth for pattern matching.
const MAXCCALLS: u32 = 200;

enum Quantifier {
    Greedy,   // *
    Plus,     // +
    Lazy,     // -
    Optional, // ?
    None,
}

// Locale-aware character classification and case conversion.
// On native targets, these are libc functions that respect the current
// C locale (set via os.setlocale). On WASM, ASCII-only stubs are used.
// All declarations live in platform.rs.
use crate::platform::{
    isalnum, isalpha, iscntrl, isdigit, islower, ispunct, isspace, isupper, isxdigit, tolower,
    toupper,
};

/// Match a character against a character class letter.
/// Uses libc functions for locale-aware classification (matching PUC-Rio).
#[allow(unsafe_code)]
fn matchclass(ch: u8, class: u8) -> bool {
    // Fast path: ASCII-only classes use inline matching.
    if ch < 128 && class.is_ascii_lowercase() {
        return matchclass_ascii(ch, class);
    }
    let c = i32::from(ch);
    let lower_class = class.to_ascii_lowercase();
    // SAFETY: isalpha et al. are standard C functions that accept any int
    // value; unsigned char values (0-255) are always valid arguments.
    let result = match lower_class {
        b'a' => unsafe { isalpha(c) != 0 },
        b'c' => unsafe { iscntrl(c) != 0 },
        b'd' => unsafe { isdigit(c) != 0 },
        b'l' => unsafe { islower(c) != 0 },
        b'p' => unsafe { ispunct(c) != 0 },
        b's' => unsafe { isspace(c) != 0 },
        b'u' => unsafe { isupper(c) != 0 },
        b'w' => unsafe { isalnum(c) != 0 },
        b'x' => unsafe { isxdigit(c) != 0 },
        b'z' => ch == 0,         // PUC-Rio: case 'z': res = (c == 0)
        _ => return ch == class, // Literal match for non-class escapes.
    };
    // Uppercase class means complement.
    if class.is_ascii_uppercase() {
        !result
    } else {
        result
    }
}

/// ASCII-only fast path for common character classes.
#[inline]
#[allow(clippy::match_same_arms)]
fn matchclass_ascii(ch: u8, class: u8) -> bool {
    // Complement is encoded by an uppercase class letter; the class itself
    // is normalized to lowercase, but `ch` is matched verbatim so that the
    // case-sensitive classes (`%l`, `%u`) behave like C `islower`/`isupper`.
    let complement = class.is_ascii_uppercase();
    let class_lower = class.to_ascii_lowercase();
    let result = match (ch, class_lower) {
        (_, b'z') => ch == 0,
        (b'a'..=b'z', b'l') => true,
        (b'A'..=b'Z', b'u') => true,
        (b'a'..=b'z' | b'A'..=b'Z', b'a') => true,
        (b'0'..=b'9', b'd') => true,
        (b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9', b'w') => true,
        (b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F', b'x') => true,
        // Control characters: 0x00-0x1F and 0x7F (C `iscntrl`).
        (b'\x00'..=b'\x1f' | b'\x7f', b'c') => true,
        (b' ' | b'\t' | b'\n' | b'\r' | b'\x0b' | b'\x0c', b's') => true,
        // Punctuation: printable, not alnum, not space (C `ispunct`).
        (b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~', b'p') => true,
        (_, _) => false,
    };
    if complement { !result } else { result }
}

impl<'a> MatchState<'a> {
    fn new(src: &'a [u8], pat: &'a [u8]) -> Self {
        Self {
            src,
            pat,
            captures: Vec::new(),
            level: 0,
            depth: 0,
        }
    }

    /// Resets state for reuse (reuses captures buffer).
    #[inline]
    fn reset(&mut self) {
        self.captures.clear();
        self.level = 0;
        self.depth = 0;
    }

    /// Main pattern matching function. Tries to match pattern starting at
    /// `pat_pos` against source starting at `src_pos`.
    ///
    /// Returns `Some(end_pos)` where end_pos is the position past the match
    /// in the source, or `None` if no match.
    fn match_(&mut self, src_pos: usize, pat_pos: usize) -> LuaResult<Option<usize>> {
        self.depth += 1;
        if self.depth > MAXCCALLS {
            return Err(LuaError::Runtime(RuntimeError {
                message: "pattern too complex".into(),
                level: 0,
                traceback: vec![],
            }));
        }
        let result = self.match_inner(src_pos, pat_pos);
        self.depth -= 1;
        result
    }

    fn match_inner(&mut self, mut src_pos: usize, mut pat_pos: usize) -> LuaResult<Option<usize>> {
        loop {
            if pat_pos >= self.pat.len() {
                return Ok(Some(src_pos));
            }

            match self.pat[pat_pos] {
                b'(' => {
                    if pat_pos + 1 < self.pat.len() && self.pat[pat_pos + 1] == b')' {
                        // Position capture.
                        return self.match_position_capture(src_pos, pat_pos);
                    }
                    return self.match_open_capture(src_pos, pat_pos);
                }
                b')' => {
                    return self.match_close_capture(src_pos, pat_pos);
                }
                b'$' if pat_pos + 1 >= self.pat.len() => {
                    // End anchor.
                    return Ok(if src_pos == self.src.len() {
                        Some(src_pos)
                    } else {
                        None
                    });
                }
                _ => {}
            }

            // Check for class followed by quantifier.
            let (class_end, quantifier) = self.get_quantifier(pat_pos)?;

            match quantifier {
                Quantifier::Greedy => {
                    // '*' - match 0 or more, greedy.
                    return self.match_greedy(src_pos, pat_pos, class_end + 1);
                }
                Quantifier::Lazy => {
                    // '-' - match 0 or more, lazy.
                    return self.match_lazy(src_pos, pat_pos, class_end + 1);
                }
                Quantifier::Plus => {
                    // '+' - match 1 or more, greedy.
                    if src_pos < self.src.len() && self.singlematch(src_pos, pat_pos) {
                        return self.match_greedy(src_pos + 1, pat_pos, class_end + 1);
                    }
                    return Ok(None);
                }
                Quantifier::Optional => {
                    // '?' - match 0 or 1.
                    if src_pos < self.src.len()
                        && self.singlematch(src_pos, pat_pos)
                        && let Some(end) = self.match_(src_pos + 1, class_end + 1)?
                    {
                        return Ok(Some(end));
                    }
                    pat_pos = class_end + 1;
                }
                Quantifier::None => {
                    // No quantifier. Single match.
                    if pat_pos < self.pat.len()
                        && self.pat[pat_pos] == b'%'
                        && pat_pos + 1 < self.pat.len()
                    {
                        match self.pat[pat_pos + 1] {
                            b'b' => {
                                return self.match_balance(src_pos, pat_pos);
                            }
                            b'f' => {
                                return self.match_frontier(src_pos, pat_pos);
                            }
                            c if c.is_ascii_digit() => {
                                return self.match_backref(src_pos, pat_pos);
                            }
                            _ => {}
                        }
                    }

                    if src_pos < self.src.len() && self.singlematch(src_pos, pat_pos) {
                        src_pos += 1;
                        pat_pos = class_end;
                        continue;
                    }
                    return Ok(None);
                }
            }
        }
    }

    /// Greedy match: match as many as possible, then backtrack.
    fn match_greedy(
        &mut self,
        src_pos: usize,
        pat_class_start: usize,
        pat_rest: usize,
    ) -> LuaResult<Option<usize>> {
        let mut count = 0;
        while src_pos + count < self.src.len() && self.singlematch(src_pos + count, pat_class_start)
        {
            count += 1;
        }
        // Try from longest match down.
        while count >= 0_i64 as usize {
            if let Some(end) = self.match_(src_pos + count, pat_rest)? {
                return Ok(Some(end));
            }
            if count == 0 {
                break;
            }
            count -= 1;
        }
        Ok(None)
    }

    /// Lazy match: match as few as possible, grow.
    fn match_lazy(
        &mut self,
        src_pos: usize,
        pat_class_start: usize,
        pat_rest: usize,
    ) -> LuaResult<Option<usize>> {
        let mut count = 0;
        loop {
            if let Some(end) = self.match_(src_pos + count, pat_rest)? {
                return Ok(Some(end));
            }
            if src_pos + count < self.src.len()
                && self.singlematch(src_pos + count, pat_class_start)
            {
                count += 1;
            } else {
                return Ok(None);
            }
        }
    }

    /// Match a single character against the pattern class at `pat_pos`.
    fn singlematch(&self, src_pos: usize, pat_pos: usize) -> bool {
        if src_pos >= self.src.len() {
            return false;
        }
        let ch = self.src[src_pos];
        let p = self.pat[pat_pos];
        match p {
            b'.' => true, // Match any character.
            b'%' => {
                if pat_pos + 1 < self.pat.len() {
                    matchclass(ch, self.pat[pat_pos + 1])
                } else {
                    false
                }
            }
            b'[' => {
                // Bracket class.
                let (matches, _end) = self.matchbracketclass(ch, pat_pos);
                matches
            }
            _ => ch == p,
        }
    }

    /// Match a character against a bracket class `[set]`.
    /// PUC-Rio: `matchbracketclass(c, p, ec)` where p points to `[` and ec to `]`.
    fn matchbracketclass(&self, ch: u8, pat_pos: usize) -> (bool, usize) {
        // Find the closing ']' first (class_end handles ] after [^ correctly).
        let class_end_pos = self.class_end(pat_pos);
        // ec is the position of ']', class_end returns one past it.
        let ec = class_end_pos - 1;

        let mut pos = pat_pos + 1; // Skip '['.
        let complement = pos < ec && self.pat[pos] == b'^';
        if complement {
            pos += 1;
        }

        // PUC-Rio: while (++p < ec) — pre-increment processes chars between
        // (the opening `[`/`^`) and `ec` (the closing `]`).
        let mut matched = false;
        while pos < ec {
            if self.pat[pos] == b'%' && pos + 1 < ec {
                pos += 1;
                if matchclass(ch, self.pat[pos]) {
                    matched = true;
                }
                pos += 1;
            } else if pos + 2 < ec && self.pat[pos + 1] == b'-' {
                // Range a-z.
                if ch >= self.pat[pos] && ch <= self.pat[pos + 2] {
                    matched = true;
                }
                pos += 3;
            } else {
                if ch == self.pat[pos] {
                    matched = true;
                }
                pos += 1;
            }
        }

        (if complement { !matched } else { matched }, class_end_pos)
    }

    /// Returns the end position of the pattern class and what quantifier follows.
    #[inline]
    fn get_quantifier(&self, pat_pos: usize) -> LuaResult<(usize, Quantifier)> {
        // `classend`, raising its errors when (and only when) the matcher
        // reaches a malformed class, as C does.
        let class_end = match self.pat.get(pat_pos) {
            Some(b'%' | b'[') => self.class_end_checked(pat_pos)?,
            _ => pat_pos + 1,
        };
        if class_end < self.pat.len() {
            Ok(match self.pat[class_end] {
                b'*' => (class_end, Quantifier::Greedy),
                b'+' => (class_end, Quantifier::Plus),
                b'-' => (class_end, Quantifier::Lazy),
                b'?' => (class_end, Quantifier::Optional),
                _ => (class_end, Quantifier::None),
            })
        } else {
            Ok((class_end, Quantifier::None))
        }
    }

    /// Returns the position past the class pattern at `pat_pos`.
    /// `classend`: one past the class at `pat_pos`, with its errors for a
    /// pattern that ends inside a `%` escape or a `[` set.
    fn class_end_checked(&self, pat_pos: usize) -> LuaResult<usize> {
        let len = self.pat.len();
        let at = |i: usize| self.pat.get(i).copied().unwrap_or(0);
        let mut p = pat_pos + 1;
        match at(pat_pos) {
            b'%' => {
                if p >= len {
                    return Err(malformed("malformed pattern (ends with '%')"));
                }
                Ok(p + 1)
            }
            b'[' => {
                if at(p) == b'^' && p < len {
                    p += 1;
                }
                // do { ... } while (*p != ']'): at least one character.
                loop {
                    if p >= len {
                        return Err(malformed("malformed pattern (missing ']')"));
                    }
                    let c = at(p);
                    p += 1;
                    if c == b'%' && p < len {
                        p += 1; // skip escapes (e.g. `%]')
                    }
                    if p < len && at(p) == b']' {
                        return Ok(p + 1);
                    }
                }
            }
            _ => Ok(p),
        }
    }

    fn class_end(&self, pat_pos: usize) -> usize {
        if pat_pos >= self.pat.len() {
            return pat_pos;
        }
        match self.pat[pat_pos] {
            b'%' => {
                if pat_pos + 1 < self.pat.len() {
                    pat_pos + 2
                } else {
                    pat_pos + 1
                }
            }
            b'[' => {
                let mut pos = pat_pos + 1;
                // Handle ^.
                if pos < self.pat.len() && self.pat[pos] == b'^' {
                    pos += 1;
                }
                // PUC-Rio uses do { ... } while (*p != ']') which processes
                // at least one character before checking for ']'. This handles
                // `]` immediately after `[` or `[^` as a literal.
                loop {
                    if pos >= self.pat.len() {
                        return pos;
                    }
                    if self.pat[pos] == b'%' && pos + 1 < self.pat.len() {
                        pos += 1; // Skip escaped char in bracket.
                    }
                    pos += 1;
                    // Check for closing ']' AFTER processing the character.
                    if pos < self.pat.len() && self.pat[pos] == b']' {
                        return pos + 1;
                    }
                }
            }
            _ => pat_pos + 1,
        }
    }

    /// Opens a new capture group.
    fn match_open_capture(&mut self, src_pos: usize, pat_pos: usize) -> LuaResult<Option<usize>> {
        if self.captures.len() >= LUA_MAXCAPTURES {
            return Err(LuaError::Runtime(RuntimeError {
                message: "too many captures".into(),
                level: 0,
                traceback: vec![],
            }));
        }
        let cap_idx = self.captures.len();
        self.captures.push(Capture {
            start: src_pos,
            len: CaptureLen::Unfinished,
        });
        self.level += 1;

        let result = self.match_(src_pos, pat_pos + 1)?;
        if result.is_none() {
            // Backtrack: remove the capture.
            self.captures.truncate(cap_idx);
            self.level -= 1;
        }
        Ok(result)
    }

    /// Handles a position capture `()`.
    fn match_position_capture(
        &mut self,
        src_pos: usize,
        pat_pos: usize,
    ) -> LuaResult<Option<usize>> {
        if self.captures.len() >= LUA_MAXCAPTURES {
            return Err(LuaError::Runtime(RuntimeError {
                message: "too many captures".into(),
                level: 0,
                traceback: vec![],
            }));
        }
        let cap_idx = self.captures.len();
        self.captures.push(Capture {
            start: src_pos,
            len: CaptureLen::Position,
        });
        self.level += 1;

        let result = self.match_(src_pos, pat_pos + 2)?;
        if result.is_none() {
            self.captures.truncate(cap_idx);
            self.level -= 1;
        }
        Ok(result)
    }

    /// Closes the most recent open capture.
    fn match_close_capture(&mut self, src_pos: usize, pat_pos: usize) -> LuaResult<Option<usize>> {
        // Find the most recent unfinished capture.
        let cap_idx = self.find_open_capture()?;
        let start = self.captures[cap_idx].start;
        self.captures[cap_idx].len = CaptureLen::Finished(src_pos - start);
        self.level -= 1;

        let result = self.match_(src_pos, pat_pos + 1)?;
        if result.is_none() {
            // Backtrack: reopen.
            self.captures[cap_idx].len = CaptureLen::Unfinished;
            self.level += 1;
        }
        Ok(result)
    }

    /// Finds the most recent unfinished capture index.
    fn find_open_capture(&self) -> LuaResult<usize> {
        for i in (0..self.captures.len()).rev() {
            if matches!(self.captures[i].len, CaptureLen::Unfinished) {
                return Ok(i);
            }
        }
        Err(LuaError::Runtime(RuntimeError {
            message: "invalid pattern capture".into(),
            level: 0,
            traceback: vec![],
        }))
    }

    /// Match `%bxy`: balanced match for delimiters x and y.
    fn match_balance(&mut self, src_pos: usize, pat_pos: usize) -> LuaResult<Option<usize>> {
        if pat_pos + 3 >= self.pat.len() {
            return Err(LuaError::Runtime(RuntimeError {
                message: "unbalanced pattern".into(),
                level: 0,
                traceback: vec![],
            }));
        }
        let open = self.pat[pat_pos + 2];
        let close = self.pat[pat_pos + 3];

        if src_pos >= self.src.len() || self.src[src_pos] != open {
            return Ok(None);
        }

        let mut count = 1i32;
        let mut pos = src_pos + 1;
        while pos < self.src.len() {
            // PUC-Rio checks close first, so when open==close,
            // each occurrence decrements (matching nearest pair).
            if self.src[pos] == close {
                count -= 1;
                if count == 0 {
                    return self.match_(pos + 1, pat_pos + 4);
                }
            } else if self.src[pos] == open {
                count += 1;
            }
            pos += 1;
        }
        Ok(None)
    }

    /// Match `%f[set]`: frontier pattern.
    fn match_frontier(&mut self, src_pos: usize, pat_pos: usize) -> LuaResult<Option<usize>> {
        if pat_pos + 2 >= self.pat.len() || self.pat[pat_pos + 2] != b'[' {
            return Err(LuaError::Runtime(RuntimeError {
                message: "missing '[' after '%f' in pattern".into(),
                level: 0,
                traceback: vec![],
            }));
        }

        let prev = if src_pos > 0 {
            self.src[src_pos - 1]
        } else {
            b'\0'
        };
        let curr = if src_pos < self.src.len() {
            self.src[src_pos]
        } else {
            b'\0'
        };

        self.class_end_checked(pat_pos + 2)?;
        let (prev_matches, bracket_end) = self.matchbracketclass(prev, pat_pos + 2);
        let (curr_matches, _) = self.matchbracketclass(curr, pat_pos + 2);

        if !prev_matches && curr_matches {
            self.match_(src_pos, bracket_end)
        } else {
            Ok(None)
        }
    }

    /// Match `%N` back-reference (1-9).
    fn match_backref(&mut self, src_pos: usize, pat_pos: usize) -> LuaResult<Option<usize>> {
        // PUC-Rio's check_capture: l = digit - '1'; error if l < 0 || l >= level || unfinished
        let n = (self.pat[pat_pos + 1] - b'0') as usize;
        if n == 0 || n > self.captures.len() {
            return Err(LuaError::Runtime(RuntimeError {
                message: "invalid capture index".into(),
                level: 0,
                traceback: vec![],
            }));
        }
        let cap = self.captures[n - 1];
        let CaptureLen::Finished(len) = cap.len else {
            return Err(LuaError::Runtime(RuntimeError {
                message: "invalid capture index".into(),
                level: 0,
                traceback: vec![],
            }));
        };

        if src_pos + len > self.src.len() {
            return Ok(None);
        }
        if self.src[src_pos..src_pos + len] == self.src[cap.start..cap.start + len] {
            self.match_(src_pos + len, pat_pos + 2)
        } else {
            Ok(None)
        }
    }
}

// ---------------------------------------------------------------------------
// Pattern matching entry points: find, match, gmatch, gsub
// ---------------------------------------------------------------------------

/// Whether `c` makes a pattern non-plain (`SPECIALS` = `^$*+?.([%-`).
#[inline]
const fn is_special(c: u8) -> bool {
    matches!(
        c,
        b'^' | b'$' | b'*' | b'+' | b'?' | b'.' | b'(' | b'[' | b'%' | b'-'
    )
}

/// The value of capture `i` (`push_onecapture`): a string, a position, or
/// the whole match when the pattern has no captures.
fn capture_value<'s>(
    cx: &mut Scope<'s>,
    ms: &MatchState<'_>,
    i: usize,
    whole: (usize, usize),
) -> LuaResult<Value<'s>> {
    let src = ms.src;
    if i >= ms.captures.len() {
        if i == 0 {
            let s = cx.create_string(&src[whole.0..whole.1]);
            return Ok(s.to_value());
        }
        return Err(runtime_error("invalid capture index"));
    }
    let cap = ms.captures[i];
    match cap.len {
        CaptureLen::Unfinished => Err(runtime_error("unfinished capture")),
        CaptureLen::Position => {
            #[allow(clippy::cast_precision_loss)]
            let pos = (cap.start + 1) as f64;
            Ok(cx.adopt(Val::Num(pos)))
        }
        CaptureLen::Finished(len) => {
            let s = cx.create_string(&src[cap.start..cap.start + len]);
            Ok(s.to_value())
        }
    }
}

/// `push_captures`: all captures, or the whole match when there are none
/// and `whole` is given (`string.find` passes none).
fn captures<'s>(
    cx: &mut Scope<'s>,
    ms: &MatchState<'_>,
    whole: Option<(usize, usize)>,
) -> LuaResult<Variadic<'s>> {
    let n = if ms.captures.is_empty() && whole.is_some() {
        1
    } else {
        ms.captures.len()
    };
    let whole = whole.unwrap_or((0, 0));
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        vals.push(capture_value(cx, ms, i, whole)?);
    }
    Ok(Variadic(vals))
}

/// `push_captures` for results: pushes the captures (or the whole match)
/// straight onto the frame, where they are rooted, and returns how many.
fn push_captures(
    cx: &mut Scope<'_>,
    ms: &MatchState<'_>,
    whole: Option<(usize, usize)>,
) -> LuaResult<u32> {
    if ms.captures.is_empty() {
        if let Some((s, e)) = whole {
            let v = Val::Str(cx.state().gc.intern_string(&ms.src[s..e]));
            cx.push_raw(v);
            return Ok(1);
        }
        return Ok(0);
    }
    for cap in &ms.captures {
        let v = match cap.len {
            CaptureLen::Unfinished => return Err(runtime_error("unfinished capture")),
            #[allow(clippy::cast_precision_loss)]
            CaptureLen::Position => Val::Num((cap.start + 1) as f64),
            CaptureLen::Finished(len) => Val::Str(
                cx.state()
                    .gc
                    .intern_string(&ms.src[cap.start..cap.start + len]),
            ),
        };
        cx.push_raw(v);
    }
    Ok(ms.captures.len() as u32)
}

/// `str_find_aux`: shared by `string.find` and `string.match`.
fn find_aux<'s>(cx: &mut Scope<'s>, find: bool) -> Ret<'s> {
    let s = check_bytes(cx, 1)?;
    let p = check_bytes(cx, 2)?;
    let l1 = s.len();
    let init = posrelat(cx.arg::<Option<i64>>(3)?.unwrap_or(1), l1) - 1;
    let init = init.clamp(0, l1 as i64) as usize;
    let plain = find && cx.arg::<bool>(4)?;
    // `strpbrk(p, SPECIALS)` stops at the pattern's first NUL.
    let pat_c = c_str(&p);
    if find && (plain || !pat_c.iter().any(|&c| is_special(c))) {
        // Plain search over the whole pattern (`lmemfind` uses its length).
        if let Some(pos) = find_plain(&s[init..], &p) {
            let start = init + pos + 1;
            return Ok(cx.ret((start, start + p.len() - 1)));
        }
    } else {
        let (anchor, pat) = match pat_c.split_first() {
            Some((b'^', rest)) => (true, rest),
            _ => (false, pat_c),
        };
        let mut ms = MatchState::new(&s, pat);
        let mut s1 = init;
        loop {
            ms.reset();
            if let Some(e) = ms.match_(s1, 0)? {
                if find {
                    let n = cx.ret((s1 + 1, e)).len() as u32;
                    let caps = push_captures(cx, &ms, None)?;
                    return Ok(Rets::pushed(n + caps));
                }
                let caps = push_captures(cx, &ms, Some((s1, e)))?;
                return Ok(Rets::pushed(caps));
            }
            s1 += 1;
            if s1 > l1 || anchor {
                break;
            }
        }
    }
    Ok(cx.ret(Option::<f64>::None))
}

/// `string.find(s, pattern [, init [, plain]])`
pub(crate) fn str_find<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    find_aux(cx, true)
}

/// `string.match(s, pattern [, init])`
pub(crate) fn str_match<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    find_aux(cx, false)
}

/// Plain substring search (`lmemfind`).
fn find_plain(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// `string.gmatch(s, pattern)` -- returns the `gmatch_aux` iterator with
/// upvalues (s, pattern, position), as `lua_pushcclosure` does.
pub(crate) fn str_gmatch<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let s: LuaStr<'_> = cx.arg(1)?;
    let p: LuaStr<'_> = cx.arg(2)?;
    let state = cx.state();
    let closure = crate::vm::closure::Closure::Rust(crate::vm::closure::RustClosure {
        native: None,
        func: gmatch_aux,
        upvalues: vec![s.to_val(), p.to_val(), Val::Num(0.0)],
        name: "gmatch_aux".to_string(),
        env: None,
    });
    let r = state.gc.alloc_closure(closure);
    Ok(cx.ret(Val::Function(r)))
}

/// The `gmatch` iterator. Like `gmatch_aux` in 5.1.1 there is no `^`
/// anchor: a leading `^` is an ordinary character. It stays a stack-style
/// function because its state lives in C-closure upvalues, which
/// `debug.getupvalue` can see.
fn gmatch_aux(state: &mut LuaState) -> LuaResult<u32> {
    let func_val = state.stack_get(state.call_stack[state.ci].func);
    let Val::Function(closure_ref) = func_val else {
        return Ok(0);
    };
    let Some(crate::vm::closure::Closure::Rust(rc)) = state.gc.closures.get(closure_ref) else {
        return Ok(0);
    };
    let (Some(&Val::Str(sr)), Some(&Val::Str(pr)), Some(&Val::Num(pos))) =
        (rc.upvalues.first(), rc.upvalues.get(1), rc.upvalues.get(2))
    else {
        return Ok(0);
    };
    let arena = &state.gc.string_arena;
    let (Some(s), Some(p)) = (arena.get(sr), arena.get(pr)) else {
        return Ok(0);
    };
    let s = s.data().to_vec();
    let p = c_str(p.data()).to_vec();
    let mut ms = MatchState::new(&s, &p);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut src = pos as usize;
    while src <= s.len() {
        ms.reset();
        if let Some(e) = ms.match_(src, 0)? {
            // Empty match: advance at least one position.
            let new_start = if e == src { e + 1 } else { e };
            if let Some(crate::vm::closure::Closure::Rust(rc)) =
                state.gc.closures.get_mut(closure_ref)
            {
                #[allow(clippy::cast_precision_loss)]
                {
                    rc.upvalues[2] = Val::Num(new_start as f64);
                }
            }
            return push_captures_raw(state, &ms, src, e);
        }
        src += 1;
    }
    Ok(0)
}

/// `push_captures` for the stack-style iterator.
fn push_captures_raw(
    state: &mut LuaState,
    ms: &MatchState<'_>,
    s: usize,
    e: usize,
) -> LuaResult<u32> {
    let n = if ms.captures.is_empty() {
        1
    } else {
        ms.captures.len()
    };
    state.ensure_stack(n);
    for i in 0..n {
        let v = if ms.captures.is_empty() {
            Val::Str(state.gc.intern_string(&ms.src[s..e]))
        } else {
            let cap = ms.captures[i];
            match cap.len {
                CaptureLen::Unfinished => return Err(runtime_error("unfinished capture")),
                #[allow(clippy::cast_precision_loss)]
                CaptureLen::Position => Val::Num((cap.start + 1) as f64),
                CaptureLen::Finished(len) => {
                    Val::Str(state.gc.intern_string(&ms.src[cap.start..cap.start + len]))
                }
            }
        };
        state.push(v);
    }
    Ok(n as u32)
}

/// `add_s`: a string replacement with `%0`-`%9` references. `%x` for any
/// other `x` adds `x`; a trailing `%` adds the string's NUL terminator.
fn add_s(
    cx: &mut Scope<'_>,
    out: &mut Vec<u8>,
    ms: &MatchState<'_>,
    news: &[u8],
    whole: (usize, usize),
) -> LuaResult<()> {
    let mut i = 0;
    while i < news.len() {
        if news[i] == b'%' {
            i += 1;
            let c = news.get(i).copied().unwrap_or(0);
            if !c.is_ascii_digit() {
                out.push(c);
            } else if c == b'0' {
                out.extend_from_slice(&ms.src[whole.0..whole.1]);
            } else {
                cx.scope(|cx| {
                    let v = capture_value(cx, ms, usize::from(c - b'1'), whole)?;
                    let s: Vec<u8> = v.to(cx)?;
                    out.extend_from_slice(&s);
                    Ok::<(), LuaError>(())
                })?;
            }
        } else {
            out.push(news[i]);
        }
        i += 1;
    }
    Ok(())
}

/// `add_value`: appends the replacement for one match.
fn add_value(
    cx: &mut Scope<'_>,
    out: &mut Vec<u8>,
    ms: &MatchState<'_>,
    repl: Value<'_>,
    whole: (usize, usize),
) -> LuaResult<()> {
    let replacement = cx.scope(|cx| -> LuaResult<Option<Vec<u8>>> {
        let v: Value<'_> = match repl.type_name() {
            "number" | "string" => {
                let news: Vec<u8> = repl.to(cx)?;
                add_s(cx, out, ms, &news, whole)?;
                return Ok(None);
            }
            "function" => {
                let f: Function<'_> = repl.to(cx)?;
                let caps = captures(cx, ms, Some(whole))?;
                f.call(cx, caps)?
            }
            "table" => {
                let t: Table<'_> = repl.to(cx)?;
                let key = capture_value(cx, ms, 0, whole)?;
                t.get(cx, key)?
            }
            _ => {
                return Err(cx.state().arg_error(3, "string/function/table expected"));
            }
        };
        if !v.is_truthy() {
            // nil or false: keep the original text.
            return Ok(Some(ms.src[whole.0..whole.1].to_vec()));
        }
        match v.type_name() {
            "string" | "number" => Ok(Some(v.to::<Vec<u8>>(cx)?)),
            other => Err(runtime_error(format!(
                "invalid replacement value (a {other})"
            ))),
        }
    })?;
    if let Some(r) = replacement {
        out.extend_from_slice(&r);
    }
    Ok(())
}

/// `string.gsub(s, pattern, repl [, n])`
pub(crate) fn str_gsub<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let src = check_bytes(cx, 1)?;
    let p = check_bytes(cx, 2)?;
    let max_s = cx
        .arg::<Option<i32>>(4)?
        .map_or(src.len() as i64 + 1, i64::from);
    let pat = c_str(&p);
    let (anchor, pat) = match pat.split_first() {
        Some((b'^', rest)) => (true, rest),
        _ => (false, pat),
    };
    // The replacement's type is checked when it is first needed.
    let repl: Value<'_> = cx
        .arg::<Option<Value<'_>>>(3)?
        .unwrap_or_else(|| cx.adopt(Val::Nil));
    let mut ms = MatchState::new(&src, pat);
    let mut out = Vec::with_capacity(src.len());
    let mut s = 0;
    let mut n: i64 = 0;
    while n < max_s {
        ms.reset();
        let e = ms.match_(s, 0)?;
        if let Some(e) = e {
            n += 1;
            add_value(cx, &mut out, &ms, repl, (s, e))?;
        }
        match e {
            Some(e) if e > s => s = e, // non-empty match: skip it
            _ if s < src.len() => {
                out.push(src[s]);
                s += 1;
            }
            _ => break,
        }
        if anchor {
            break;
        }
    }
    out.extend_from_slice(&src[s..]);
    Ok(cx.ret((out, n)))
}
