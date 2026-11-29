//! I/O library: file operations with userdata file handles.
//!
//! Reference: `liolib.c` in PUC-Rio Lua 5.1.1.

// Native functions share one signature, fallible or not.
#![allow(clippy::unnecessary_wraps)]

use super::os::{c_str, strerror};
use crate::error::{LuaError, LuaResult, RuntimeError};
use crate::scope::{LuaStr, Rets, Scope, Table as TableRef, Userdata, Value, lua_integer};
use crate::vm::closure::Closure;
use crate::vm::gc::arena::GcRef;
use crate::vm::state::LuaState;
use crate::vm::table::Table;
use crate::vm::value::{Userdata as UserdataObj, Val};

use crate::platform::{
    self, LibcFile, c_fprintf_number, c_fscanf_number, c_pclose, c_popen, c_stderr, c_stdin,
    c_stdout, clearerr, fclose, ferror, fflush, fgets, fopen, fread, fseek, ftell, fwrite, getc,
    setvbuf, strlen, tmpfile, ungetc,
};

/// fseek whence constants (POSIX).
const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;
const SEEK_END: i32 = 2;

/// setvbuf mode constants.
const IONBF: i32 = platform::bufmode::IONBF;
const IOFBF: i32 = platform::bufmode::IOFBF;
const IOLBF: i32 = platform::bufmode::IOLBF;

/// Default buffer size for setvbuf (matches LUAL_BUFFERSIZE).
const LUAL_BUFFERSIZE: usize = 8192;

/// EOF sentinel.
const EOF: i32 = -1;

/// `LUA_FILEHANDLE` -- the registry key for the FILE* metatable.
const FILE_HANDLE: &str = "FILE*";

/// Registry keys for default input/output file handles.
const IO_INPUT_KEY: &str = "_IO_input";
const IO_OUTPUT_KEY: &str = "_IO_output";

// ---------------------------------------------------------------------------
// IoFile: the data stored inside each file userdata
// ---------------------------------------------------------------------------

/// Internal data for an I/O file handle, stored in `Userdata` via `Box<dyn Any>`.
///
/// Mirrors PUC-Rio's `FILE**` userdata. The `is_pipe` flag replaces PUC-Rio's
/// function-environment-based close dispatch.
struct IoFile {
    /// Raw C `FILE*` pointer, or null when closed.
    file: *mut LibcFile,
    /// `true` for handles opened via `io.popen` (use `pclose` instead of `fclose`).
    is_pipe: bool,
    /// `true` for stdin/stdout/stderr (skip close in `__gc`).
    is_std_handle: bool,
}

// IoFile contains a raw pointer which is !Send by default. The FILE*
// pointer can be safely transferred between threads (only concurrent
// access is unsafe, which is prevented by &mut Lua).
#[cfg(feature = "send")]
#[allow(unsafe_code)]
unsafe impl Send for IoFile {}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

type Ret<'s> = LuaResult<Rets<'s>>;

/// `LUA_MINSTACK`: free slots `luaL_checkstack` guarantees beyond a request.
const LUA_MINSTACK: usize = 20;

fn runtime_error(msg: &str) -> LuaError {
    LuaError::Runtime(RuntimeError {
        message: msg.to_string(),
        level: 0,
        traceback: vec![],
    })
}

fn closed_file_error() -> LuaError {
    runtime_error("attempt to use a closed file")
}

/// NUL-terminated copy of the C-string view of `bytes`.
fn c_string(bytes: &[u8]) -> Vec<u8> {
    let mut v = c_str(bytes).to_vec();
    v.push(0);
    v
}

/// The `FILE*` inside a file handle value (null when closed).
fn file_ptr(cx: &mut Scope<'_>, v: Val) -> *mut LibcFile {
    let Val::Userdata(r) = v else {
        return std::ptr::null_mut();
    };
    cx.state()
        .gc
        .userdata
        .get(r)
        .and_then(UserdataObj::downcast_ref::<IoFile>)
        .map_or(std::ptr::null_mut(), |f| f.file)
}

/// Stores an opened `FILE*` in a fresh handle.
fn set_file(cx: &mut Scope<'_>, ud: Userdata<'_>, fp: *mut LibcFile, is_pipe: bool) {
    if let Some(f) = ud.borrow_mut::<IoFile>(cx) {
        f.file = fp;
        f.is_pipe = is_pipe;
    }
}

/// Whether `v` is a userdata with the `FILE*` metatable.
fn is_file(cx: &mut Scope<'_>, v: Option<Val>) -> bool {
    let Some(Val::Userdata(r)) = v else {
        return false;
    };
    let state = cx.state();
    let actual = state.gc.userdata.get(r).and_then(UserdataObj::metatable);
    actual.is_some() && actual == super::get_registry_metatable(state, FILE_HANDLE)
}

/// `topfile`: argument `n` as a file handle, open or closed
/// (`luaL_checkudata`).
fn topfile<'s>(cx: &mut Scope<'s>, n: usize) -> LuaResult<Userdata<'s>> {
    let v = cx.arg_raw(n);
    if is_file(cx, v) {
        cx.arg(n)
    } else {
        Err(cx.state().type_error(n, FILE_HANDLE))
    }
}

/// `tofile`: argument 1 as an open file.
fn tofile<'s>(cx: &mut Scope<'s>) -> LuaResult<(Userdata<'s>, *mut LibcFile)> {
    let ud = topfile(cx, 1)?;
    let fp = file_ptr(cx, ud.to_val());
    if fp.is_null() {
        return Err(closed_file_error());
    }
    Ok((ud, fp))
}

/// The handle in a default-file slot of the registry (the
/// `LUA_ENVIRONINDEX` slots of `liolib.c`). The registry keeps it alive.
fn default_file(cx: &mut Scope<'_>, key: &str) -> LuaResult<Val> {
    cx.registry().raw_get(cx, key)
}

/// `getiofile`: the default input or output, which must be open.
fn getiofile(cx: &mut Scope<'_>, key: &str) -> LuaResult<*mut LibcFile> {
    let v = default_file(cx, key)?;
    let fp = file_ptr(cx, v);
    if fp.is_null() {
        let which = if key == IO_INPUT_KEY {
            "input"
        } else {
            "output"
        };
        return Err(runtime_error(&format!("standard {which} file is closed")));
    }
    Ok(fp)
}

/// The `nil, message, errno` triple of `pushresult`.
fn push_error<'s>(cx: &mut Scope<'s>, err: &std::io::Error, filename: Option<&[u8]>) -> Rets<'s> {
    let mut msg = Vec::new();
    if let Some(name) = filename {
        msg.extend_from_slice(c_str(name));
        msg.extend_from_slice(b": ");
    }
    msg.extend_from_slice(strerror(err).as_bytes());
    cx.ret((Option::<bool>::None, msg, err.raw_os_error().unwrap_or(0)))
}

/// `pushresult`: `true`, or `nil, "[<name>: ]<strerror>", errno`.
fn pushresult<'s>(cx: &mut Scope<'s>, ok: bool, filename: Option<&[u8]>) -> Ret<'s> {
    if ok {
        return Ok(cx.ret(true));
    }
    let err = std::io::Error::last_os_error();
    Ok(push_error(cx, &err, filename))
}

/// `fileerror`: `bad argument #n to 'f' (<name>: <strerror>)`.
fn fileerror(cx: &mut Scope<'_>, n: usize, name: &[u8], err: &std::io::Error) -> LuaError {
    let msg = format!(
        "{}: {}",
        String::from_utf8_lossy(c_str(name)),
        strerror(err)
    );
    cx.state().arg_error(n, &msg)
}

/// `luaL_checkoption`: the index of argument `n` in `names`, or of `def`
/// when the argument is absent and a default is given.
fn check_option(
    cx: &mut Scope<'_>,
    n: usize,
    def: Option<&str>,
    names: &[&str],
) -> LuaResult<usize> {
    let name = match def {
        Some(d) => match cx.arg::<Option<LuaStr<'_>>>(n)? {
            Some(s) => s.as_bytes(cx).to_vec(),
            None => d.as_bytes().to_vec(),
        },
        None => cx.arg::<LuaStr<'_>>(n)?.as_bytes(cx).to_vec(),
    };
    let name = c_str(&name);
    names
        .iter()
        .position(|o| o.as_bytes() == name)
        .ok_or_else(|| {
            let msg = format!("invalid option '{}'", String::from_utf8_lossy(name));
            cx.state().arg_error(n, &msg)
        })
}

// ---------------------------------------------------------------------------
// File handle creation and closing
// ---------------------------------------------------------------------------

/// `newfile`: a closed handle with the `FILE*` metatable, created before
/// the file is opened so an allocation failure cannot leak an open file.
fn newfile<'s>(cx: &mut Scope<'s>) -> LuaResult<Userdata<'s>> {
    let ud = cx.create_userdata(IoFile {
        file: std::ptr::null_mut(),
        is_pipe: false,
        is_std_handle: false,
    });
    let mt: Option<TableRef<'_>> = cx.registry().raw_get(cx, FILE_HANDLE)?;
    ud.set_metatable(cx, mt)?;
    Ok(ud)
}

/// `fopen` into a fresh handle. Errors carry `errno`.
#[allow(unsafe_code)]
fn open_file<'s>(
    cx: &mut Scope<'s>,
    name: &[u8],
    mode: &[u8],
) -> LuaResult<Result<Userdata<'s>, std::io::Error>> {
    let ud = newfile(cx)?;
    let (name, mode) = (c_string(name), c_string(mode));
    let fp = unsafe { fopen(name.as_ptr(), mode.as_ptr()) };
    if fp.is_null() {
        return Ok(Err(std::io::Error::last_os_error()));
    }
    set_file(cx, ud, fp, false);
    Ok(Ok(ud))
}

/// `aux_close`: `pclose` for pipes, `fclose` otherwise.
#[allow(unsafe_code)]
fn aux_close<'s>(cx: &mut Scope<'s>, ud: Userdata<'_>) -> Ret<'s> {
    let Some(f) = ud.borrow_mut::<IoFile>(cx) else {
        return Err(runtime_error("invalid file handle"));
    };
    let (fp, is_pipe) = (f.file, f.is_pipe);
    f.file = std::ptr::null_mut();
    let ok = if is_pipe {
        c_pclose(fp) != -1
    } else {
        unsafe { fclose(fp) == 0 }
    };
    pushresult(cx, ok, None)
}

// ---------------------------------------------------------------------------
// io.type, io.open, io.close, __gc, __tostring
// ---------------------------------------------------------------------------

/// `io.type(obj)`: `"file"`, `"closed file"` or nil.
pub(crate) fn io_type<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let v: Value<'_> = cx.arg(1)?;
    let v = v.to_val();
    if !is_file(cx, Some(v)) {
        return Ok(cx.ret(Option::<bool>::None));
    }
    if file_ptr(cx, v).is_null() {
        Ok(cx.ret("closed file"))
    } else {
        Ok(cx.ret("file"))
    }
}

/// `io.open(filename [, mode])`
pub(crate) fn io_open<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (filename, mode): (LuaStr<'s>, Option<LuaStr<'s>>) = cx.args()?;
    let name = filename.as_bytes(cx).to_vec();
    let mode = mode.map_or_else(|| b"r".to_vec(), |m| m.as_bytes(cx).to_vec());
    match open_file(cx, &name, &mode)? {
        Ok(ud) => Ok(cx.ret(ud)),
        Err(e) => Ok(push_error(cx, &e, Some(&name))),
    }
}

/// `io.close([file])` / `file:close()`. Only an absent argument means
/// the default output: `io.close(nil)` is a type error in 5.1.1.
pub(crate) fn io_close<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    if cx.nargs() == 0 {
        let v = default_file(cx, IO_OUTPUT_KEY)?;
        if file_ptr(cx, v).is_null() {
            return Err(closed_file_error());
        }
        let ud: Userdata<'_> = cx.adopt(v).to(cx)?;
        return aux_close(cx, ud);
    }
    let (ud, _) = tofile(cx)?;
    aux_close(cx, ud)
}

/// `__gc`: closes the file unless it is closed or a standard handle.
pub(crate) fn io_gc<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let ud = topfile(cx, 1)?;
    let close = ud
        .borrow::<IoFile>(cx)
        .is_some_and(|f| !f.file.is_null() && !f.is_std_handle);
    if close {
        aux_close(cx, ud)?;
    }
    Ok(Rets::none())
}

/// `__tostring`: `"file (0x...)"` or `"file (closed)"`.
pub(crate) fn io_tostring<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let ud = topfile(cx, 1)?;
    let fp = file_ptr(cx, ud.to_val());
    if fp.is_null() {
        Ok(cx.ret("file (closed)"))
    } else {
        Ok(cx.ret(format!("file ({fp:p})")))
    }
}

// ---------------------------------------------------------------------------
// Write and flush
// ---------------------------------------------------------------------------

/// `g_write`: writes arguments `first..` to `fp`. Once a write fails the
/// rest are only type-checked, as C's `status && ...` does.
#[allow(unsafe_code)]
fn g_write<'s>(cx: &mut Scope<'s>, fp: *mut LibcFile, first: usize) -> Ret<'s> {
    let mut status = true;
    for i in first..=cx.nargs() {
        if let Some(Val::Num(d)) = cx.arg_raw(i) {
            status = status && c_fprintf_number(fp, d) > 0;
        } else {
            let s: LuaStr<'_> = cx.arg(i)?;
            let data = s.as_bytes(cx);
            status = status && unsafe { fwrite(data.as_ptr(), 1, data.len(), fp) } == data.len();
        }
    }
    pushresult(cx, status, None)
}

/// `io.write(...)`
pub(crate) fn io_write<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let fp = getiofile(cx, IO_OUTPUT_KEY)?;
    g_write(cx, fp, 1)
}

/// `file:write(...)`
pub(crate) fn f_write<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (_, fp) = tofile(cx)?;
    g_write(cx, fp, 2)
}

/// `io.flush()`
#[allow(unsafe_code)]
pub(crate) fn io_flush<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let fp = getiofile(cx, IO_OUTPUT_KEY)?;
    let ok = unsafe { fflush(fp) } == 0;
    pushresult(cx, ok, None)
}

/// `file:flush()`
#[allow(unsafe_code)]
pub(crate) fn f_flush<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (_, fp) = tofile(cx)?;
    let ok = unsafe { fflush(fp) } == 0;
    pushresult(cx, ok, None)
}

// ---------------------------------------------------------------------------
// Read
// ---------------------------------------------------------------------------

/// `read_number`: `fscanf(f, "%lf")`. Pushes the number on success.
fn read_number(state: &mut LuaState, fp: *mut LibcFile) -> bool {
    if let Some(d) = c_fscanf_number(fp) {
        state.push(Val::Num(d));
        true
    } else {
        false
    }
}

/// `read_line`: pushes the next line without its `\n`. Reads
/// `LUAL_BUFFERSIZE` chunks with `fgets`, and like C keeps only the part
/// of each chunk before an embedded NUL. False at end of file.
#[allow(unsafe_code)]
fn read_line(state: &mut LuaState, fp: *mut LibcFile) -> bool {
    let mut result = Vec::new();
    let mut buf = [0u8; LUAL_BUFFERSIZE];
    loop {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let p = unsafe { fgets(buf.as_mut_ptr(), LUAL_BUFFERSIZE as i32, fp) };
        if p.is_null() {
            let read = !result.is_empty();
            let s = state.gc.intern_string(&result);
            state.push(Val::Str(s));
            return read;
        }
        let len = unsafe { strlen(buf.as_ptr()) };
        if len > 0 && buf[len - 1] == b'\n' {
            result.extend_from_slice(&buf[..len - 1]);
            let s = state.gc.intern_string(&result);
            state.push(Val::Str(s));
            return true;
        }
        result.extend_from_slice(&buf[..len]);
    }
}

/// `read_chars`: pushes up to `n` bytes. True if all were read or any
/// were.
#[allow(unsafe_code)]
fn read_chars(state: &mut LuaState, fp: *mut LibcFile, mut n: usize) -> bool {
    let mut result = Vec::with_capacity(n.min(LUAL_BUFFERSIZE));
    let mut buf = [0u8; LUAL_BUFFERSIZE];
    while n > 0 {
        let want = n.min(buf.len());
        let nr = unsafe { fread(buf.as_mut_ptr(), 1, want, fp) };
        result.extend_from_slice(&buf[..nr]);
        n -= nr;
        if nr < want {
            break;
        }
    }
    let success = n == 0 || !result.is_empty();
    let s = state.gc.intern_string(&result);
    state.push(Val::Str(s));
    success
}

/// `test_eof`: pushes `""`; true unless at end of file.
#[allow(unsafe_code)]
fn test_eof(state: &mut LuaState, fp: *mut LibcFile) -> bool {
    let c = unsafe { getc(fp) };
    unsafe { ungetc(c, fp) };
    let s = state.gc.intern_string(b"");
    state.push(Val::Str(s));
    c != EOF
}

/// `g_read`: reads by the formats in arguments `first..`.
#[allow(unsafe_code)]
fn g_read<'s>(cx: &mut Scope<'s>, fp: *mut LibcFile, first: usize) -> Ret<'s> {
    let nargs = cx.nargs();
    unsafe { clearerr(fp) };
    let mut count = 0;
    let mut success = true;
    if nargs < first {
        success = read_line(cx.state(), fp);
        count = 1;
    } else {
        cx.state().ensure_stack(nargs - first + 1 + LUA_MINSTACK);
        let mut n = first;
        while n <= nargs && success {
            match cx.arg_raw(n) {
                Some(Val::Num(d)) => {
                    // `(size_t)lua_tointeger`: negative counts wrap.
                    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                    let l = lua_integer(d) as usize;
                    success = if l == 0 {
                        test_eof(cx.state(), fp)
                    } else {
                        read_chars(cx.state(), fp, l)
                    };
                }
                Some(Val::Str(r)) => {
                    let state = cx.state();
                    let p = state.gc.string_arena.get(r).map_or(&b""[..], |s| s.data());
                    let (star, kind) = (p.first() == Some(&b'*'), p.get(1).copied());
                    if !star {
                        return Err(state.arg_error(n, "invalid option"));
                    }
                    success = match kind {
                        Some(b'n') => read_number(state, fp),
                        Some(b'l') => read_line(state, fp),
                        Some(b'a') => {
                            read_chars(state, fp, usize::MAX);
                            true
                        }
                        _ => return Err(state.arg_error(n, "invalid format")),
                    };
                }
                _ => return Err(cx.state().arg_error(n, "invalid option")),
            }
            count += 1;
            n += 1;
        }
    }
    if unsafe { ferror(fp) } != 0 {
        return pushresult(cx, false, None);
    }
    if !success {
        cx.state().pop();
        cx.push_raw(Val::Nil);
    }
    Ok(Rets::pushed(count))
}

/// `io.read(...)`
pub(crate) fn io_read<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let fp = getiofile(cx, IO_INPUT_KEY)?;
    g_read(cx, fp, 1)
}

/// `file:read(...)`
pub(crate) fn f_read<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (_, fp) = tofile(cx)?;
    g_read(cx, fp, 2)
}

// ---------------------------------------------------------------------------
// io.input / io.output
// ---------------------------------------------------------------------------

/// `g_iofile`: with a file name (or number) opens it in `mode`; with a
/// handle checks it is open; then makes it the default and returns the
/// current default.
fn g_iofile<'s>(cx: &mut Scope<'s>, key: &str, mode: &[u8]) -> Ret<'s> {
    match cx.arg_raw(1) {
        None | Some(Val::Nil) => {}
        Some(Val::Str(_) | Val::Num(_)) => {
            let name: LuaStr<'_> = cx.arg(1)?;
            let name = name.as_bytes(cx).to_vec();
            let ud = match open_file(cx, &name, mode)? {
                Ok(ud) => ud,
                Err(e) => return Err(fileerror(cx, 1, &name, &e)),
            };
            cx.registry().raw_set(cx, key, ud)?;
        }
        Some(_) => {
            let (ud, _) = tofile(cx)?;
            cx.registry().raw_set(cx, key, ud)?;
        }
    }
    let current: Value<'_> = cx.registry().raw_get(cx, key)?;
    Ok(cx.ret(current))
}

/// `io.input([file])`
pub(crate) fn io_input<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    g_iofile(cx, IO_INPUT_KEY, b"r")
}

/// `io.output([file])`
pub(crate) fn io_output<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    g_iofile(cx, IO_OUTPUT_KEY, b"w")
}

// ---------------------------------------------------------------------------
// file:seek / file:setvbuf
// ---------------------------------------------------------------------------

/// `file:seek([whence [, offset]])`
#[allow(unsafe_code)]
pub(crate) fn f_seek<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    const MODES: [i32; 3] = [SEEK_SET, SEEK_CUR, SEEK_END];
    let (_, fp) = tofile(cx)?;
    let op = check_option(cx, 2, Some("cur"), &["set", "cur", "end"])?;
    let offset: Option<i64> = cx.arg(3)?;
    if unsafe { fseek(fp, offset.unwrap_or(0), MODES[op]) } != 0 {
        return pushresult(cx, false, None);
    }
    #[allow(clippy::cast_precision_loss)]
    let pos = unsafe { ftell(fp) } as f64;
    Ok(cx.ret(pos))
}

/// `file:setvbuf(mode [, size])`
#[allow(unsafe_code)]
pub(crate) fn f_setvbuf<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    const MODES: [i32; 3] = [IONBF, IOFBF, IOLBF];
    let (_, fp) = tofile(cx)?;
    let op = check_option(cx, 2, None, &["no", "full", "line"])?;
    let size: Option<i64> = cx.arg(3)?;
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let size = size.map_or(LUAL_BUFFERSIZE, |s| s as usize);
    let res = unsafe { setvbuf(fp, std::ptr::null_mut(), MODES[op], size) };
    pushresult(cx, res == 0, None)
}

// ---------------------------------------------------------------------------
// Lines
// ---------------------------------------------------------------------------

/// `aux_lines`: an iterator closure over `file`, closing it at end of
/// file when `toclose`.
fn aux_lines<'s>(cx: &mut Scope<'s>, file: Val, toclose: bool) -> Rets<'s> {
    let f = super::alloc_rust_fn(
        cx.state(),
        "(for generator)",
        io_readline,
        vec![file, Val::Bool(toclose)],
    );
    cx.push_raw(f);
    Rets::pushed(1)
}

/// `io_readline`: the line iterator. Stack-style, as it reads its
/// upvalues.
#[allow(unsafe_code)]
fn io_readline(state: &mut LuaState) -> LuaResult<u32> {
    let func = state.stack_get(state.call_stack[state.ci].func);
    let upvalues = match func {
        Val::Function(r) => match state.gc.closures.get(r) {
            Some(Closure::Rust(rc)) => rc.upvalues.clone(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    let (Some(&file), Some(toclose)) = (upvalues.first(), upvalues.get(1)) else {
        return Ok(0);
    };
    let Val::Userdata(ud_ref) = file else {
        return Ok(0);
    };
    let fp = state
        .gc
        .userdata
        .get(ud_ref)
        .and_then(UserdataObj::downcast_ref::<IoFile>)
        .map_or(std::ptr::null_mut(), |f| f.file);
    if fp.is_null() {
        return Err(runtime_error("file is already closed"));
    }
    let success = read_line(state, fp);
    if unsafe { ferror(fp) } != 0 {
        let err = std::io::Error::last_os_error();
        return Err(runtime_error(&strerror(&err)));
    }
    if success {
        return Ok(1);
    }
    if toclose.is_truthy() {
        if let Some(f) = state
            .gc
            .userdata
            .get_mut(ud_ref)
            .and_then(UserdataObj::downcast_mut::<IoFile>)
        {
            let (fp, is_pipe) = (f.file, f.is_pipe);
            f.file = std::ptr::null_mut();
            if is_pipe {
                c_pclose(fp);
            } else {
                unsafe { fclose(fp) };
            }
        }
    }
    Ok(0)
}

/// `file:lines()`
pub(crate) fn f_lines<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (ud, _) = tofile(cx)?;
    Ok(aux_lines(cx, ud.to_val(), false))
}

/// `io.lines([filename])`. Only an absent argument means the default
/// input: `io.lines(nil)` is a type error in 5.1.1.
pub(crate) fn io_lines<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    match cx.arg_raw(1) {
        None => {
            let v = default_file(cx, IO_INPUT_KEY)?;
            if file_ptr(cx, v).is_null() {
                return Err(closed_file_error());
            }
            Ok(aux_lines(cx, v, false))
        }
        Some(Val::Nil) => Err(cx.state().type_error(1, FILE_HANDLE)),
        Some(_) => {
            let name: LuaStr<'_> = cx.arg(1)?;
            let name = name.as_bytes(cx).to_vec();
            match open_file(cx, &name, b"r")? {
                Ok(ud) => Ok(aux_lines(cx, ud.to_val(), true)),
                Err(e) => Err(fileerror(cx, 1, &name, &e)),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// io.tmpfile / io.popen
// ---------------------------------------------------------------------------

/// `io.tmpfile()`
#[allow(unsafe_code)]
pub(crate) fn io_tmpfile<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let ud = newfile(cx)?;
    let fp = unsafe { tmpfile() };
    if fp.is_null() {
        return pushresult(cx, false, None);
    }
    set_file(cx, ud, fp, false);
    Ok(cx.ret(ud))
}

/// `io.popen(prog [, mode])`
pub(crate) fn io_popen<'s>(cx: &mut Scope<'s>) -> Ret<'s> {
    let (prog, mode): (LuaStr<'s>, Option<LuaStr<'s>>) = cx.args()?;
    let prog = prog.as_bytes(cx).to_vec();
    let mode = mode.map_or_else(|| b"r".to_vec(), |m| m.as_bytes(cx).to_vec());
    let ud = newfile(cx)?;
    let (cmd, mode_c) = (c_string(&prog), c_string(&mode));
    let fp = c_popen(cmd.as_ptr(), mode_c.as_ptr());
    if fp.is_null() {
        return pushresult(cx, false, Some(&prog));
    }
    set_file(cx, ud, fp, true);
    Ok(cx.ret(ud))
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

/// `createmeta`: the `FILE*` metatable, indexing itself for methods.
fn createmeta(state: &mut LuaState) -> LuaResult<GcRef<Table>> {
    let mt = super::new_metatable(state, FILE_HANDLE)?;
    let index_key = state.gc.intern_string(b"__index");
    let mt_table = state
        .gc
        .tables
        .get_mut(mt)
        .ok_or_else(|| runtime_error("FILE* metatable not found"))?;
    mt_table.raw_set(Val::Str(index_key), Val::Table(mt), &state.gc.string_arena)?;
    for (name, f) in [
        ("close", crate::native!(io_close)),
        ("flush", crate::native!(f_flush)),
        ("lines", crate::native!(f_lines)),
        ("read", crate::native!(f_read)),
        ("seek", crate::native!(f_seek)),
        ("setvbuf", crate::native!(f_setvbuf)),
        ("write", crate::native!(f_write)),
        ("__gc", crate::native!(io_gc)),
        ("__tostring", crate::native!(io_tostring)),
    ] {
        super::register_table_fn(state, mt, name, f.entry())?;
    }
    Ok(mt)
}

/// `createstdfile`: a standard handle stored as `io.<field_name>` and,
/// with a key, as a default file.
fn createstdfile(
    state: &mut LuaState,
    fp: *mut LibcFile,
    io_table: GcRef<Table>,
    field_name: &str,
    registry_key: Option<&str>,
) -> LuaResult<()> {
    let mt = super::new_metatable(state, FILE_HANDLE)?;
    let io_file = IoFile {
        file: fp,
        is_pipe: false,
        is_std_handle: true,
    };
    let ud_val = Val::Userdata(
        state
            .gc
            .alloc_userdata(UserdataObj::with_metatable(Box::new(io_file), mt)),
    );
    let key = Val::Str(state.gc.intern_string(field_name.as_bytes()));
    let table = state
        .gc
        .tables
        .get_mut(io_table)
        .ok_or_else(|| runtime_error("io table not found"))?;
    table.raw_set(key, ud_val, &state.gc.string_arena)?;
    if let Some(rkey) = registry_key {
        let rkey = Val::Str(state.gc.intern_string(rkey.as_bytes()));
        let registry = state.registry;
        let reg = state
            .gc
            .tables
            .get_mut(registry)
            .ok_or_else(|| runtime_error("registry not found"))?;
        reg.raw_set(rkey, ud_val, &state.gc.string_arena)?;
    }
    Ok(())
}

/// `luaopen_io`: registers the `io` global.
pub fn open_io_lib(state: &mut LuaState) -> LuaResult<()> {
    createmeta(state)?;
    let io_table = state.gc.alloc_table(Table::new());
    for (name, f) in [
        ("close", crate::native!(io_close)),
        ("flush", crate::native!(io_flush)),
        ("input", crate::native!(io_input)),
        ("lines", crate::native!(io_lines)),
        ("open", crate::native!(io_open)),
        ("output", crate::native!(io_output)),
        ("popen", crate::native!(io_popen)),
        ("read", crate::native!(io_read)),
        ("tmpfile", crate::native!(io_tmpfile)),
        ("type", crate::native!(io_type)),
        ("write", crate::native!(io_write)),
    ] {
        super::register_table_fn(state, io_table, name, f.entry())?;
    }
    createstdfile(state, c_stdin(), io_table, "stdin", Some(IO_INPUT_KEY))?;
    createstdfile(state, c_stdout(), io_table, "stdout", Some(IO_OUTPUT_KEY))?;
    createstdfile(state, c_stderr(), io_table, "stderr", None)?;
    super::register_global_val(state, "io", Val::Table(io_table))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::any::Any;

    use super::*;

    #[test]
    fn iofile_null_on_creation() {
        let io = IoFile {
            file: std::ptr::null_mut(),
            is_pipe: false,
            is_std_handle: false,
        };
        assert!(io.file.is_null());
        assert!(!io.is_pipe);
        assert!(!io.is_std_handle);
    }

    #[test]
    fn iofile_is_any() {
        // Verify IoFile can be stored in Box<dyn Any> and downcast.
        let io = IoFile {
            file: std::ptr::null_mut(),
            is_pipe: false,
            is_std_handle: false,
        };
        let boxed: Box<dyn Any> = Box::new(io);
        assert!(boxed.downcast_ref::<IoFile>().is_some());
    }

    #[test]
    fn libc_stdin_not_null() {
        assert!(!c_stdin().is_null());
    }

    #[test]
    fn libc_stdout_not_null() {
        assert!(!c_stdout().is_null());
    }

    #[test]
    fn libc_stderr_not_null() {
        assert!(!c_stderr().is_null());
    }

    #[test]
    #[allow(unsafe_code)]
    fn libc_tmpfile_open_close() {
        let fp = unsafe { tmpfile() };
        assert!(!fp.is_null());
        let result = unsafe { fclose(fp) };
        assert_eq!(result, 0);
    }

    #[test]
    #[allow(unsafe_code)]
    fn libc_fopen_nonexistent() {
        let path = b"/tmp/__rilua_nonexistent_file__\0";
        let mode = b"r\0";
        let fp = unsafe { fopen(path.as_ptr(), mode.as_ptr()) };
        assert!(fp.is_null());
    }

    #[test]
    #[allow(unsafe_code)]
    fn libc_fopen_fwrite_fread_fclose() {
        let path = b"/tmp/__rilua_io_test__\0";
        let wmode = b"w\0";
        let rmode = b"r\0";

        // Write.
        let fp = unsafe { fopen(path.as_ptr(), wmode.as_ptr()) };
        assert!(!fp.is_null());
        let data = b"hello world";
        let written = unsafe { fwrite(data.as_ptr(), 1, data.len(), fp) };
        assert_eq!(written, data.len());
        assert_eq!(unsafe { fclose(fp) }, 0);

        // Read back.
        let fp = unsafe { fopen(path.as_ptr(), rmode.as_ptr()) };
        assert!(!fp.is_null());
        let mut buf = [0u8; 64];
        let n = unsafe { fread(buf.as_mut_ptr(), 1, buf.len(), fp) };
        assert_eq!(n, data.len());
        assert_eq!(&buf[..n], data);
        assert_eq!(unsafe { fclose(fp) }, 0);

        // Clean up.
        let _ = std::fs::remove_file("/tmp/__rilua_io_test__");
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    #[allow(unsafe_code, clippy::expect_used)]
    fn libc_popen_echo() {
        let cmd = b"echo hello\0";
        let mode = b"r\0";
        let fp = c_popen(cmd.as_ptr(), mode.as_ptr());
        assert!(!fp.is_null());
        let mut buf = [0u8; 64];
        let n = unsafe { fread(buf.as_mut_ptr(), 1, buf.len(), fp) };
        assert!(n > 0);
        assert!(
            std::str::from_utf8(&buf[..n])
                .expect("valid utf8")
                .starts_with("hello")
        );
        assert_eq!(c_pclose(fp), 0);
    }

    #[test]
    fn seek_constants() {
        assert_eq!(SEEK_SET, 0);
        assert_eq!(SEEK_CUR, 1);
        assert_eq!(SEEK_END, 2);
    }

    #[test]
    fn setvbuf_constants_distinct() {
        // Values are platform-specific but must be distinct.
        assert_ne!(IONBF, IOFBF);
        assert_ne!(IONBF, IOLBF);
        assert_ne!(IOFBF, IOLBF);
    }
}
