//! OS library: clock, date, time, execute, environment access.
//!
//! Reference: `loslib.c` in PUC-Rio Lua 5.1.1.

// Native functions share one signature, fallible or not.
#![allow(clippy::unnecessary_wraps)]

use crate::error::{LuaError, LuaResult, RuntimeError};
use crate::scope::{Rets, Scope, Table, Value, lua_integer};

use crate::platform::{
    self, CLOCKS_PER_SEC, TimeT, Tm, c_gmtime, c_localtime, c_tmpname, clock, current_time, mktime,
    setlocale, strftime,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

type Ret<'s> = LuaResult<Rets<'s>>;

fn runtime_error(msg: String) -> LuaError {
    LuaError::Runtime(RuntimeError {
        message: msg,
        level: 0,
        traceback: vec![],
    })
}

/// The C-string view of a Lua string: everything before the first NUL.
/// `loslib.c` passes arguments to C functions that stop there.
pub(crate) fn c_str(bytes: &[u8]) -> &[u8] {
    bytes
        .iter()
        .position(|&b| b == 0)
        .map_or(bytes, |end| &bytes[..end])
}

/// The text `strerror` gives for an OS error. Rust's `Display` appends
/// `" (os error N)"`, which C does not.
pub(crate) fn strerror(err: &std::io::Error) -> String {
    let text = err.to_string();
    match err.raw_os_error() {
        Some(code) => text
            .strip_suffix(&format!(" (os error {code})"))
            .map_or_else(|| text.clone(), str::to_string),
        None => text,
    }
}

/// `os_pushresult`: `true`, or `nil, "<name>: <strerror>", errno`.
fn push_result<'s>(cx: &mut Scope<'s>, result: std::io::Result<()>, filename: &[u8]) -> Ret<'s> {
    match result {
        Ok(()) => Ok(cx.ret(true)),
        Err(e) => {
            let mut msg = filename.to_vec();
            msg.extend_from_slice(b": ");
            msg.extend_from_slice(strerror(&e).as_bytes());
            let code = e.raw_os_error().unwrap_or(0);
            Ok(cx.ret((Option::<f64>::None, msg, code)))
        }
    }
}

/// Converts Lua string bytes to a path, as the C library would see them.
#[cfg(unix)]
fn os_path(bytes: &[u8]) -> std::path::PathBuf {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::OsStr::from_bytes(bytes).into()
}

#[cfg(not(unix))]
fn os_path(bytes: &[u8]) -> std::path::PathBuf {
    String::from_utf8_lossy(bytes).into_owned().into()
}

// ---------------------------------------------------------------------------
// os.clock()
// ---------------------------------------------------------------------------

/// `os.clock()` -- CPU time used by the program in seconds:
/// `(lua_Number)clock() / CLOCKS_PER_SEC`.
#[allow(unsafe_code)]
pub(crate) fn os_clock<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let ticks = unsafe { clock() };
    #[allow(clippy::cast_precision_loss, clippy::cast_lossless)]
    let secs = ticks as f64 / CLOCKS_PER_SEC;
    Ok(cx.ret(secs))
}

// ---------------------------------------------------------------------------
// Date table fields (`getfield` / `getboolfield` in `loslib.c`)
// ---------------------------------------------------------------------------

/// Reads an integer field: numbers and numeric strings count
/// (`lua_isnumber`), converted as `(int)lua_tointeger`. Other values use
/// `default`, or are an error when there is none.
fn get_date_field(
    cx: &mut Scope<'_>,
    table: Table<'_>,
    key: &str,
    default: Option<i32>,
) -> LuaResult<i32> {
    let v: Value<'_> = table.get(cx, key)?;
    match v.to::<f64>(cx) {
        Ok(n) => Ok(lua_integer(n) as i32),
        Err(_) => {
            default.ok_or_else(|| runtime_error(format!("field '{key}' missing in date table")))
        }
    }
}

/// Reads `isdst`: -1 when nil (let `mktime` decide), else its truthiness.
fn get_date_bool_field(cx: &mut Scope<'_>, table: Table<'_>, key: &str) -> LuaResult<i32> {
    let v: Value<'_> = table.get(cx, key)?;
    Ok(if v.is_nil() {
        -1
    } else {
        i32::from(v.is_truthy())
    })
}

// ---------------------------------------------------------------------------
// os.time([table])
// ---------------------------------------------------------------------------

/// `os.time([table])` -- current time, or the time a date table denotes
/// (`nil` if `mktime` fails).
#[allow(unsafe_code, clippy::field_reassign_with_default)]
pub(crate) fn os_time<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let t = if cx.arg::<Option<Value<'_>>>(1)?.is_none() {
        current_time()
    } else {
        let table: Table<'_> = cx.arg(1)?;
        let mut tm = Tm::default();
        tm.tm_sec = get_date_field(cx, table, "sec", Some(0))?;
        tm.tm_min = get_date_field(cx, table, "min", Some(0))?;
        tm.tm_hour = get_date_field(cx, table, "hour", Some(12))?;
        tm.tm_mday = get_date_field(cx, table, "day", None)?;
        tm.tm_mon = get_date_field(cx, table, "month", None)? - 1;
        tm.tm_year = get_date_field(cx, table, "year", None)? - 1900;
        tm.tm_isdst = get_date_bool_field(cx, table, "isdst")?;
        unsafe { mktime(&raw mut tm) }
    };
    #[allow(clippy::cast_precision_loss)]
    let v = (t != -1).then_some(t as f64);
    Ok(cx.ret(v))
}

// ---------------------------------------------------------------------------
// os.date([format [, time]])
// ---------------------------------------------------------------------------

/// `os.date([format [, time]])` -- formats a time (default `"%c"`, now).
/// A leading `!` means UTC; `"*t"` returns a table; otherwise `strftime`
/// into a 256-byte buffer.
#[allow(unsafe_code, trivial_numeric_casts)]
pub(crate) fn os_date<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let format: Option<Vec<u8>> = cx.arg(1)?;
    let format = format.unwrap_or_else(|| b"%c".to_vec());
    #[allow(clippy::cast_possible_truncation)]
    let t: TimeT = match cx.arg::<Option<f64>>(2)? {
        Some(n) => lua_integer(n) as TimeT,
        None => current_time(),
    };

    let format = c_str(&format);
    let (use_utc, fmt) = match format.split_first() {
        Some((b'!', rest)) => (true, rest),
        _ => (false, format),
    };

    let mut tm = Tm::default();
    let ok = if use_utc {
        c_gmtime(&raw const t, &raw mut tm)
    } else {
        c_localtime(&raw const t, &raw mut tm)
    };
    if !ok {
        // Invalid date.
        return Ok(cx.ret(Option::<f64>::None));
    }

    if fmt == b"*t" {
        let table = cx.create_table_with(0, 9);
        for (key, value) in [
            ("sec", tm.tm_sec),
            ("min", tm.tm_min),
            ("hour", tm.tm_hour),
            ("day", tm.tm_mday),
            ("month", tm.tm_mon + 1),
            ("year", tm.tm_year + 1900),
            ("wday", tm.tm_wday + 1),
            ("yday", tm.tm_yday + 1),
        ] {
            table.raw_set(cx, key, value)?;
        }
        // `setboolfield`: an undefined (negative) isdst is left unset.
        if tm.tm_isdst >= 0 {
            table.raw_set(cx, "isdst", tm.tm_isdst != 0)?;
        }
        return Ok(cx.ret(table));
    }

    let mut buf = [0u8; 256];
    let mut fmt_c = Vec::with_capacity(fmt.len() + 1);
    fmt_c.extend_from_slice(fmt);
    fmt_c.push(0);
    let n = unsafe { strftime(buf.as_mut_ptr(), buf.len(), fmt_c.as_ptr(), &raw const tm) };
    if n == 0 {
        return Err(runtime_error("'date' format too long".into()));
    }
    Ok(cx.ret(&buf[..n]))
}

// ---------------------------------------------------------------------------
// os.difftime(t1 [, t2])
// ---------------------------------------------------------------------------

/// `os.difftime(t1 [, t2])` -- `t1 - t2` in seconds, through `time_t`.
///
/// Both checks are arguments of one C call, which gcc evaluates right to
/// left, so argument 2 is checked first.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    trivial_numeric_casts
)]
pub(crate) fn os_difftime<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let t2: Option<f64> = cx.arg(2)?;
    let t1: f64 = cx.arg(1)?;
    let t2 = t2.unwrap_or(0.0);
    Ok(cx.ret(lua_integer(t1) as TimeT as f64 - lua_integer(t2) as TimeT as f64))
}

// ---------------------------------------------------------------------------
// os.execute([command])
// ---------------------------------------------------------------------------

/// `os.execute([command])` -- the status `system()` returns: nonzero if
/// a shell exists when called without a command, else the raw wait status.
pub(crate) fn os_execute<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let Some(cmd) = cx.arg::<Option<Vec<u8>>>(1)? else {
        return Ok(cx.ret(1));
    };
    let cmd = String::from_utf8_lossy(c_str(&cmd)).into_owned();

    #[cfg(not(target_os = "windows"))]
    let status = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg(&cmd)
        .status();
    #[cfg(target_os = "windows")]
    let status = std::process::Command::new("cmd")
        .arg("/C")
        .arg(&cmd)
        .status();

    let code = match status {
        #[cfg(unix)]
        Ok(exit) => {
            use std::os::unix::process::ExitStatusExt;
            exit.into_raw()
        }
        #[cfg(not(unix))]
        Ok(exit) => exit.code().unwrap_or(-1),
        Err(_) => -1,
    };
    Ok(cx.ret(code))
}

// ---------------------------------------------------------------------------
// os.exit([code])
// ---------------------------------------------------------------------------

/// `os.exit([code])` -- terminates the program (default `EXIT_SUCCESS`).
pub(crate) fn os_exit<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let code: Option<i32> = cx.arg(1)?;
    std::process::exit(code.unwrap_or(0));
}

// ---------------------------------------------------------------------------
// os.getenv(varname)
// ---------------------------------------------------------------------------

/// `os.getenv(varname)` -- the variable's value, or nil if undefined.
pub(crate) fn os_getenv<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let name: Vec<u8> = cx.arg(1)?;
    let value = std::env::var_os(os_path(c_str(&name)));
    #[cfg(unix)]
    let value = value.map(|v| {
        use std::os::unix::ffi::OsStringExt;
        v.into_vec()
    });
    #[cfg(not(unix))]
    let value = value.map(|v| v.to_string_lossy().into_owned().into_bytes());
    Ok(cx.ret(value))
}

// ---------------------------------------------------------------------------
// os.remove(filename) / os.rename(oldname, newname)
// ---------------------------------------------------------------------------

/// `os.remove(filename)` -- C `remove`: deletes a file or an empty
/// directory.
pub(crate) fn os_remove<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let name: Vec<u8> = cx.arg(1)?;
    let name = c_str(&name);
    let path = os_path(name);
    let result = std::fs::remove_file(&path).or_else(|e| {
        if path.is_dir() {
            std::fs::remove_dir(&path)
        } else {
            Err(e)
        }
    });
    push_result(cx, result, name)
}

/// `os.rename(oldname, newname)` -- the error message names `oldname`.
pub(crate) fn os_rename<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (from, to): (Vec<u8>, Vec<u8>) = cx.args()?;
    let from = c_str(&from);
    let result = std::fs::rename(os_path(from), os_path(c_str(&to)));
    push_result(cx, result, from)
}

// ---------------------------------------------------------------------------
// os.tmpname()
// ---------------------------------------------------------------------------

/// `os.tmpname()` -- a unique temporary filename.
pub(crate) fn os_tmpname<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let name =
        c_tmpname().ok_or_else(|| runtime_error("unable to generate a unique filename".into()))?;
    Ok(cx.ret(name))
}

// ---------------------------------------------------------------------------
// os.setlocale([locale [, category]])
// ---------------------------------------------------------------------------

/// `os.setlocale([locale [, category]])` -- sets or queries the locale;
/// returns the locale name, or nil if the request fails.
#[allow(unsafe_code)]
pub(crate) fn os_setlocale<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let locale: Option<Vec<u8>> = cx.arg(1)?;
    let category: Option<Vec<u8>> = cx.arg(2)?;
    let category = category.unwrap_or_else(|| b"all".to_vec());
    let cat = match c_str(&category) {
        b"all" => platform::locale::LC_ALL,
        b"collate" => platform::locale::LC_COLLATE,
        b"ctype" => platform::locale::LC_CTYPE,
        b"monetary" => platform::locale::LC_MONETARY,
        b"numeric" => platform::locale::LC_NUMERIC,
        b"time" => platform::locale::LC_TIME,
        other => {
            // `luaL_checkoption`.
            let msg = format!("invalid option '{}'", String::from_utf8_lossy(other));
            return Err(cx.state().arg_error(2, &msg));
        }
    };

    // NUL-terminated locale, or a null pointer to query.
    let locale_buf: Option<Vec<u8>> = locale.map(|s| {
        let mut s = c_str(&s).to_vec();
        s.push(0);
        s
    });
    let locale_ptr = locale_buf.as_ref().map_or(std::ptr::null(), Vec::as_ptr);
    let result = unsafe { setlocale(cat, locale_ptr) };
    let name = (!result.is_null()).then(|| {
        let cstr = unsafe { std::ffi::CStr::from_ptr(result.cast()) };
        cstr.to_bytes().to_vec()
    });
    Ok(cx.ret(name))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn tm_default_zeroed() {
        let tm = Tm::default();
        assert_eq!(tm.tm_sec, 0);
        assert_eq!(tm.tm_min, 0);
        assert_eq!(tm.tm_hour, 0);
        assert_eq!(tm.tm_mday, 0);
        assert_eq!(tm.tm_mon, 0);
        assert_eq!(tm.tm_year, 0);
        assert_eq!(tm.tm_wday, 0);
        assert_eq!(tm.tm_yday, 0);
        assert_eq!(tm.tm_isdst, 0);
    }

    #[test]
    #[allow(unsafe_code)]
    fn libc_clock_returns_nonnegative() {
        let ticks = unsafe { clock() };
        assert!(ticks >= 0);
    }

    #[test]
    fn current_time_returns_reasonable_value() {
        let t = current_time();
        // Should be after 2024-01-01 (timestamp 1704067200).
        assert!(t > 1_704_067_200);
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_localtime_roundtrip() {
        let t: TimeT = 1_000_000_000; // 2001-09-09 01:46:40 UTC
        let mut tm = Tm::default();
        assert!(c_localtime(&raw const t, &raw mut tm));
        let t2 = unsafe { mktime(&raw mut tm) };
        assert_eq!(t, t2);
    }

    #[test]
    fn c_gmtime_epoch() {
        let t: TimeT = 0; // 1970-01-01 00:00:00 UTC
        let mut tm = Tm::default();
        assert!(c_gmtime(&raw const t, &raw mut tm));
        assert_eq!(tm.tm_year, 70); // 1970 - 1900
        assert_eq!(tm.tm_mon, 0); // January
        assert_eq!(tm.tm_mday, 1);
        assert_eq!(tm.tm_hour, 0);
        assert_eq!(tm.tm_min, 0);
        assert_eq!(tm.tm_sec, 0);
    }

    #[test]
    #[allow(unsafe_code)]
    fn libc_strftime_basic() {
        let t: TimeT = 0;
        let mut tm = Tm::default();
        c_gmtime(&raw const t, &raw mut tm);
        let mut buf = [0u8; 64];
        let fmt = b"%Y-%m-%d\0";
        let n = unsafe { strftime(buf.as_mut_ptr(), buf.len(), fmt.as_ptr(), &raw const tm) };
        assert!(n > 0);
        let result = std::str::from_utf8(&buf[..n]).expect("valid utf8");
        assert_eq!(result, "1970-01-01");
    }

    #[test]
    fn c_tmpname_creates_file() {
        let name = c_tmpname().expect("c_tmpname should succeed");
        assert!(!name.is_empty());
        let name_str = std::str::from_utf8(&name).expect("valid utf8");
        let _ = std::fs::remove_file(name_str);
    }
}
