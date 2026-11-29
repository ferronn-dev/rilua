//! Scoped, rooted handles: one bridge between Rust and the Lua heap.
//!
//! Rust code reaches Lua objects through handles that are both **typed**
//! and **rooted**:
//!
//! - A [`Scope`] owns a region of the GC's API root area. Every handle it
//!   hands out (`Table<'s>`, `Function<'s>`, `LuaStr<'s>`, `Userdata<'s>`,
//!   `Thread<'s>`, `Value<'s>`) stays alive until the scope ends. The `'s`
//!   lifetime stops a handle from escaping its scope at compile time.
//! - A [`Global`] roots a value until the last clone is dropped, for state
//!   that must outlive a scope.
//!
//! Native functions use the same types. A function created with
//! [`Scope::create_function`] receives a `Scope` over its call frame,
//! reads typed arguments with `luaL_check*` semantics, and may capture
//! Rust state. Arguments are rooted by the caller's frame, so reading them
//! costs only a type check. Calling back into Lua is an ordinary recursive
//! call: the GC may run during it, and every handle stays valid.
//!
//! All mutation goes through handle methods that apply the write barrier.
//!
//! ```rust
//! use rilua::Lua;
//! use rilua::scope::{Function, Rets, Scope, Table};
//!
//! let mut lua = Lua::new().unwrap();
//! let total = lua
//!     .scope(|cx| {
//!         // A native function that captures Rust state.
//!         let offset = 100.0;
//!         let add = cx.create_function(move |cx| {
//!             let (a, b): (f64, f64) = cx.args()?;
//!             Ok(cx.ret(a + b + offset))
//!         });
//!         cx.globals().set(cx, "add", add)?;
//!
//!         let f: Function<'_> = cx.load("return add(1, 2)", "=example")?;
//!         f.call::<_, f64>(cx, ())
//!     })
//!     .unwrap();
//! assert_eq!(total, 103.0);
//! ```
//!
//! A handle cannot leave its scope:
//!
//! ```compile_fail
//! use rilua::Lua;
//! let mut lua = Lua::new().unwrap();
//! let leaked = lua.scope(|cx| Ok(cx.create_table()));
//! ```
//!
//! Nor can a handle from a nested scope reach the enclosing one:
//!
//! ```compile_fail
//! use rilua::Lua;
//! let mut lua = Lua::new().unwrap();
//! lua.scope(|cx| {
//!     let mut keep = None;
//!     cx.scope(|inner| keep = Some(inner.create_table()));
//!     Ok(())
//! })
//! .unwrap();
//! ```
//!
//! See `docs/src/api.md` for the design and its relation to the stack API.

use std::marker::PhantomData;

use crate::error::{LuaError, LuaResult, RuntimeError};
use crate::vm::callinfo::LUA_MULTRET;
use crate::vm::closure::{Closure, LuaClosure, NativeFn, RustClosure, Upvalue};
use crate::vm::execute::{CallResult, execute};
use crate::vm::gc::arena::GcRef;
use crate::vm::gc::collector::{ApiGlobal, ApiGlobalRef};
use crate::vm::proto::ProtoRef;
use crate::vm::state::{LuaState, LuaThread, ThreadStatus};
use crate::vm::string::LuaString;
use crate::vm::value::{Userdata as UserdataObj, Val};

type TableObj = crate::vm::table::Table;

// ---------------------------------------------------------------------------
// Scope
// ---------------------------------------------------------------------------

/// A region of rooted handles over a Lua state.
///
/// Obtain one with [`crate::Lua::scope`], or receive one as the argument
/// of a function created by [`Scope::create_function`]. Handles created
/// through a scope are rooted until the scope ends.
pub struct Scope<'s> {
    state: &'s mut LuaState,
    /// Length of the API root area before this scope's first root, or
    /// [`NO_ROOTS`] while it has rooted nothing. Set lazily so that a
    /// call which roots nothing never touches the root area.
    root_mark: usize,
    /// First argument slot of the native call frame (host scopes: unused).
    base: usize,
    /// Number of arguments in the native call frame (host scopes: 0).
    nargs: usize,
    /// `true` for scopes opened by the host, outside any native call.
    host: bool,
    /// Makes `'s` invariant so handles of one scope cannot be coerced to
    /// another scope's lifetime through `&mut Scope`.
    _brand: PhantomData<fn(&'s ()) -> &'s ()>,
}

/// `Scope::root_mark` value of a scope that has rooted nothing.
const NO_ROOTS: usize = usize::MAX;

impl Drop for Scope<'_> {
    #[inline]
    fn drop(&mut self) {
        // Scopes nest, and each one truncates on exit, so everything above
        // the mark belongs to this scope.
        if self.root_mark != NO_ROOTS {
            self.state.gc.gc_state.api_roots.truncate(self.root_mark);
        }
    }
}

impl<'s> Scope<'s> {
    #[inline]
    fn new(state: &'s mut LuaState, base: usize, nargs: usize, host: bool) -> Self {
        Self {
            state,
            root_mark: NO_ROOTS,
            base,
            nargs,
            host,
            _brand: PhantomData,
        }
    }

    /// Opens a host scope over `state`. Used by [`crate::Lua::scope`].
    pub(crate) fn host<R>(
        state: &mut LuaState,
        f: impl for<'i> FnOnce(&mut Scope<'i>) -> LuaResult<R>,
    ) -> LuaResult<R> {
        let base = state.top;
        let mut cx = Scope::new(state, base, 0, true);
        f(&mut cx)
    }

    /// Runs `f` in a nested scope. Handles created inside are released
    /// when `f` returns, which bounds root growth in loops.
    ///
    /// Handles of the enclosing scope remain usable inside.
    pub fn scope<R>(&mut self, f: impl for<'i> FnOnce(&mut Scope<'i>) -> R) -> R {
        let (base, nargs, host) = (self.base, self.nargs, self.host);
        let mut inner = Scope::new(&mut *self.state, base, nargs, host);
        f(&mut inner)
    }

    /// The underlying VM state. Internal and unstable: for rilua's own
    /// tests and tools.
    #[doc(hidden)]
    pub fn state(&mut self) -> &mut LuaState {
        self.state
    }

    /// Roots a raw value in this scope. Internal and unstable.
    #[doc(hidden)]
    pub fn adopt(&mut self, val: Val) -> Value<'s> {
        self.root(val);
        Value::wrap(val)
    }

    /// Number of values currently rooted by this scope (not counting
    /// enclosing scopes).
    pub fn rooted_count(&self) -> usize {
        if self.root_mark == NO_ROOTS {
            0
        } else {
            self.state.gc.gc_state.api_roots.len() - self.root_mark
        }
    }

    #[inline]
    fn root(&mut self, val: Val) {
        if is_collectable(val) {
            let roots = &mut self.state.gc.gc_state.api_roots;
            if self.root_mark == NO_ROOTS {
                self.root_mark = roots.len();
            }
            roots.push(val);
        }
    }

    // -----------------------------------------------------------------------
    // Object creation
    // -----------------------------------------------------------------------

    /// Creates an empty table.
    pub fn create_table(&mut self) -> Table<'s> {
        self.create_table_with(0, 0)
    }

    /// Creates a table with preallocated array and hash parts.
    pub fn create_table_with(&mut self, narray: usize, nhash: usize) -> Table<'s> {
        let r = self
            .state
            .gc
            .alloc_table(TableObj::with_sizes(narray, nhash));
        self.root(Val::Table(r));
        Table::wrap(r)
    }

    /// Creates (interns) a string.
    pub fn create_string(&mut self, bytes: impl AsRef<[u8]>) -> LuaStr<'s> {
        let r = self.state.gc.intern_string(bytes.as_ref());
        self.root(Val::Str(r));
        LuaStr::wrap(r)
    }

    /// Creates a userdata holding `data`, with no metatable.
    #[cfg(not(feature = "send"))]
    pub fn create_userdata<T: std::any::Any>(&mut self, data: T) -> Userdata<'s> {
        self.create_userdata_boxed(Box::new(data))
    }

    /// Creates a userdata holding `data`, with no metatable.
    #[cfg(feature = "send")]
    pub fn create_userdata<T: std::any::Any + Send>(&mut self, data: T) -> Userdata<'s> {
        self.create_userdata_boxed(Box::new(data))
    }

    fn create_userdata_boxed(&mut self, data: crate::vm::value::UserDataBox) -> Userdata<'s> {
        let r = self.state.gc.alloc_userdata(UserdataObj::new(data));
        self.root(Val::Userdata(r));
        Userdata::wrap(r)
    }

    /// Creates a Lua function backed by a Rust closure.
    ///
    /// The closure receives a [`Scope`] over the call frame. Read arguments
    /// with [`Scope::args`] or [`Scope::arg`] and return results with
    /// [`Scope::ret`]. Errors are reported as with `luaL_error`, including
    /// the caller position prefix.
    #[cfg(not(feature = "send"))]
    pub fn create_function<F>(&mut self, f: F) -> Function<'s>
    where
        F: for<'f> Fn(&mut Scope<'f>) -> LuaResult<Rets<'f>> + 'static,
    {
        let native: NativeFn = std::rc::Rc::new(move |state: &mut LuaState| call_native(state, &f));
        self.create_native(native)
    }

    /// Creates a Lua function backed by a Rust closure.
    ///
    /// See the non-`send` variant for details.
    #[cfg(feature = "send")]
    pub fn create_function<F>(&mut self, f: F) -> Function<'s>
    where
        F: for<'f> Fn(&mut Scope<'f>) -> LuaResult<Rets<'f>> + Send + Sync + 'static,
    {
        let native: NativeFn =
            std::sync::Arc::new(move |state: &mut LuaState| call_native(state, &f));
        self.create_native(native)
    }

    /// Creates a Lua function from a [`StaticFn`] made by [`native!`](crate::native).
    ///
    /// Unlike [`Scope::create_function`], no closure is boxed: the call
    /// goes straight to a compiled entry point, at the cost of a
    /// stack-style `RustFn`.
    pub fn create_static(&mut self, f: StaticFn) -> Function<'s> {
        let rc = RustClosure::new(f.entry, f.name);
        let r = self.state.gc.alloc_closure(Closure::Rust(rc));
        self.root(Val::Function(r));
        Function::wrap(r)
    }

    fn create_native(&mut self, native: NativeFn) -> Function<'s> {
        let mut rc = RustClosure::new(native_trampoline, "?");
        rc.native = Some(native);
        let r = self.state.gc.alloc_closure(Closure::Rust(rc));
        self.root(Val::Function(r));
        Function::wrap(r)
    }

    /// Compiles a chunk and returns it as a function.
    ///
    /// `name` follows the chunk-name conventions of `load` (`=name`,
    /// `@file`).
    pub fn load(&mut self, source: impl AsRef<[u8]>, name: &str) -> LuaResult<Function<'s>> {
        let proto = crate::compile_or_undump(source.as_ref(), name)?;
        let mut proto = ProtoRef::try_unwrap(proto).unwrap_or_else(|rc| (*rc).clone());
        crate::patch_string_constants(&mut proto, &mut self.state.gc);
        let proto = ProtoRef::new(proto);
        let num_upvalues = proto.num_upvalues as usize;
        let mut lua_cl = LuaClosure::new(proto, self.state.global);
        // Binary chunks may declare upvalues; give them fresh nil slots.
        for _ in 0..num_upvalues {
            let uv = self.state.gc.alloc_upvalue(Upvalue::new_closed(Val::Nil));
            lua_cl.upvalues.push(uv);
        }
        let r = self.state.gc.alloc_closure(Closure::Lua(lua_cl));
        self.root(Val::Function(r));
        Ok(Function::wrap(r))
    }

    /// Reads a file (or stdin if `None`) and compiles it.
    ///
    /// The chunk name is `@path`, or `=stdin`, as in `luaL_loadfile`.
    pub fn load_file(&mut self, path: Option<&str>) -> LuaResult<Function<'s>> {
        let (source, name) = if let Some(p) = path {
            let bytes = std::fs::read(p)
                .map_err(|e| crate::runtime_error(format!("cannot open {p}: {e}")))?;
            (bytes, format!("@{p}"))
        } else {
            use std::io::Read;
            let mut bytes = Vec::new();
            std::io::stdin()
                .read_to_end(&mut bytes)
                .map_err(|e| crate::runtime_error(format!("cannot read stdin: {e}")))?;
            (bytes, "=stdin".to_string())
        };
        self.load(source, &name)
    }

    /// Returns the table of globals.
    pub fn globals(&mut self) -> Table<'s> {
        let g = self.state.global;
        self.root(Val::Table(g));
        Table::wrap(g)
    }

    /// Returns the registry table.
    pub fn registry(&mut self) -> Table<'s> {
        let r = self.state.registry;
        self.root(Val::Table(r));
        Table::wrap(r)
    }

    // -----------------------------------------------------------------------
    // Native-function arguments and results
    // -----------------------------------------------------------------------

    /// Number of arguments passed to the current native call (0 in a host
    /// scope).
    pub fn nargs(&self) -> usize {
        self.nargs
    }

    /// Reads all arguments as `T`, typically a tuple.
    ///
    /// Conversion follows PUC-Rio's `luaL_check*` rules and error messages.
    pub fn args<T: FromArgs<'s>>(&mut self) -> LuaResult<T> {
        T::from_args(self, 1)
    }

    /// Reads argument `n` (1-based) as `T`.
    pub fn arg<T: FromArg<'s>>(&mut self, n: usize) -> LuaResult<T> {
        T::from_arg(self, n)
    }

    /// Converts values into the result list of a native function.
    ///
    /// The values are pushed onto the call frame right away (where they
    /// stay rooted), so build the results last, as with `lua_push*`
    /// before `return n`.
    pub fn ret<R: IntoValues<'s>>(&mut self, values: R) -> Rets<'s> {
        Rets {
            n: values.push_into(self),
            _s: PhantomData,
        }
    }

    /// Pushes one result value (crate-internal: combine with
    /// [`Rets::pushed`] to return a count built in a loop).
    #[inline]
    pub(crate) fn push_raw(&mut self, v: Val) {
        self.state.push(v);
    }

    /// Raw value of argument `n` (1-based), or `None` if absent
    /// (crate-internal: `lua_type` distinguishes nil from none).
    #[inline]
    pub(crate) fn arg_raw(&self, n: usize) -> Option<Val> {
        self.arg_val(n)
    }

    /// Raw value of argument `n` (1-based), or `None` if absent.
    #[inline]
    fn arg_val(&self, n: usize) -> Option<Val> {
        // One comparison covers `1 <= n <= nargs` (n = 0 wraps around).
        // The arguments lie below `top`, inside the stack, so `get`
        // succeeds whenever the comparison does.
        if n.wrapping_sub(1) < self.nargs {
            self.state.stack.get(self.base + n - 1).copied()
        } else {
            None
        }
    }

    /// `luaL_argerror`: `bad argument #n to 'name' (msg)`.
    #[cold]
    #[inline(never)]
    fn arg_error(&self, n: usize, msg: &str) -> LuaError {
        self.state.arg_error(n, msg)
    }

    /// `luaL_typerror`: `bad argument #n to 'name' (T expected, got U)`.
    #[cold]
    #[inline(never)]
    fn type_error(&self, n: usize, expected: &str) -> LuaError {
        let actual = self.arg_val(n).map_or("no value", Val::type_name);
        self.arg_error(n, &format!("{expected} expected, got {actual}"))
    }

    // -----------------------------------------------------------------------
    // Calls
    // -----------------------------------------------------------------------

    /// Calls `func` with `args` and converts its results.
    ///
    /// Arguments are pushed straight onto the stack and results are
    /// converted in place, so no intermediate buffer is used. Only the
    /// handles [`FromValues`] creates are rooted.
    fn call_val<A: IntoValues<'s>, R: FromValues<'s>>(
        &mut self,
        func: Val,
        args: A,
        traced: bool,
    ) -> LuaResult<R> {
        let func_idx = self.state.top;
        // Only a host scope restores frames itself (see the error branch).
        let (save_base, save_ci) = if self.host {
            (self.state.base, self.state.ci)
        } else {
            (0, 0)
        };
        self.state.push(func);
        args.push_into(self);
        let st = &mut *self.state;
        let result = if self.host {
            // Top-level call, as `lua.c` makes with `lua_pcall`: no
            // enclosing native frame, so the C-call counters stay as is.
            st.base = func_idx + 1;
            match st.precall(func_idx, R::WANTED) {
                Ok(CallResult::Lua) => execute(st),
                Ok(CallResult::Rust) => Ok(()),
                Err(e) => Err(e),
            }
        } else {
            st.call_function(func_idx, R::WANTED)
        };
        match result {
            Ok(()) => {
                let first = func_idx;
                let n = st.top - first;
                // Results stay on the stack (rooted) during conversion.
                let r = R::from_stack(self, first, n);
                self.state.top = func_idx;
                // `poscall` already restored `base` for a native frame.
                if self.host {
                    self.state.base = save_base;
                }
                r
            }
            Err(e) => {
                // The call stack is still intact here, so a traceback can
                // be built after the fact (no longjmp unwinding happened).
                let e = if traced {
                    let msg = e.to_string();
                    LuaError::Runtime(RuntimeError {
                        message: crate::stdlib::debug::generate_traceback(st, &msg, 0),
                        level: 0,
                        traceback: vec![],
                    })
                } else {
                    e
                };
                // Inside a native call the frames must stay intact for
                // error handlers (xpcall tracebacks); the enclosing pcall
                // restores them. A host scope has no such caller.
                if self.host {
                    st.top = func_idx;
                    st.base = save_base;
                    st.ci = save_ci;
                }
                Err(e)
            }
        }
    }

    /// Result `i` of `n` values starting at stack index `first`.
    #[inline]
    fn result_at(&self, first: usize, n: usize, i: usize) -> Val {
        if i < n {
            // Results lie below `top`, inside the stack.
            self.state.stack.get(first + i).copied().unwrap_or(Val::Nil)
        } else {
            Val::Nil
        }
    }
}

/// `func` of every scoped native closure: finds the running closure and
/// calls its boxed `native`. Keeping the dispatch here leaves the VM's
/// `RustFn` call path untouched.
fn native_trampoline(state: &mut LuaState) -> LuaResult<u32> {
    let func_idx = state.call_stack[state.ci].func;
    let native = match state.stack_get(func_idx) {
        Val::Function(r) => match state.gc.closures.get(r) {
            Some(Closure::Rust(rc)) => rc.native.clone(),
            _ => None,
        },
        _ => None,
    };
    match native {
        Some(native) => native(state),
        None => Err(LuaError::Runtime(RuntimeError {
            message: "native function has no body".into(),
            level: 0,
            traceback: vec![],
        })),
    }
}

/// A native function with no captured state, compiled to a static entry
/// point. Build one with [`native!`](crate::native) and register it with
/// [`Scope::create_static`].
#[derive(Clone, Copy)]
pub struct StaticFn {
    entry: crate::vm::closure::RustFn,
    name: &'static str,
}

impl StaticFn {
    #[doc(hidden)]
    pub const fn __new(entry: crate::vm::closure::RustFn, name: &'static str) -> Self {
        Self { entry, name }
    }

    /// The function's name, used in debug output.
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// The compiled entry point, for registering through VM internals.
    pub(crate) const fn entry(self) -> crate::vm::closure::RustFn {
        self.entry
    }
}

#[doc(hidden)]
#[inline]
pub fn __call_static<F>(state: &mut LuaState, f: F) -> LuaResult<u32>
where
    F: for<'f> Fn(&mut Scope<'f>) -> LuaResult<Rets<'f>>,
{
    call_native(state, &f)
}

/// Turns `fn(&mut Scope) -> LuaResult<Rets>` into a [`StaticFn`].
///
/// ```rust
/// use rilua::scope::{Rets, Scope};
/// use rilua::{Lua, LuaResult};
///
/// fn add<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
///     let (a, b): (f64, f64) = cx.args()?;
///     Ok(cx.ret(a + b))
/// }
///
/// let mut lua = Lua::new().unwrap();
/// lua.scope(|cx| {
///     let f = cx.create_static(rilua::native!(add));
///     cx.globals().set(cx, "add", f)
/// })
/// .unwrap();
/// ```
#[macro_export]
macro_rules! native {
    ($f:path) => {{
        fn __rilua_entry(state: &mut $crate::vm::state::LuaState) -> $crate::LuaResult<u32> {
            $crate::scope::__call_static(state, $f)
        }
        $crate::scope::StaticFn::__new(__rilua_entry, stringify!($f))
    }};
}

/// Entry point used by every scoped native function.
#[inline]
fn call_native<F>(state: &mut LuaState, f: &F) -> LuaResult<u32>
where
    F: for<'f> Fn(&mut Scope<'f>) -> LuaResult<Rets<'f>>,
{
    // `precall` set `base` to the first argument and `top` past the last.
    let base = state.base;
    let nargs = state.top - base;
    let mut cx = Scope::new(state, base, nargs, false);
    // `Scope::ret` already pushed the results onto the frame.
    f(&mut cx).map(|r| r.n)
}

#[inline]
fn is_collectable(v: Val) -> bool {
    matches!(
        v,
        Val::Str(_) | Val::Table(_) | Val::Function(_) | Val::Userdata(_) | Val::Thread(_)
    )
}

fn collected(kind: &str) -> LuaError {
    LuaError::Runtime(RuntimeError {
        message: format!("{kind} has been collected"),
        level: 0,
        traceback: vec![],
    })
}

fn conversion_error(expected: &str, got: Val) -> LuaError {
    LuaError::Runtime(RuntimeError {
        message: format!("{expected} expected, got {}", got.type_name()),
        level: 0,
        traceback: vec![],
    })
}

// ---------------------------------------------------------------------------
// Native-function results
// ---------------------------------------------------------------------------

/// Results of a native function, built with [`Scope::ret`].
pub struct Rets<'s> {
    n: u32,
    _s: PhantomData<&'s ()>,
}

impl Rets<'_> {
    /// `n` results the caller already pushed with [`Scope::push_raw`].
    pub(crate) const fn pushed(n: u32) -> Self {
        Self { n, _s: PhantomData }
    }

    /// No results.
    pub fn none() -> Self {
        Self {
            n: 0,
            _s: PhantomData,
        }
    }

    /// Number of results.
    pub fn len(&self) -> usize {
        self.n as usize
    }

    /// Returns `true` if there are no results.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

// ---------------------------------------------------------------------------
// Handles
// ---------------------------------------------------------------------------

macro_rules! handle {
    ($(#[$doc:meta])* $name:ident, $obj:ty, $variant:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $name<'s> {
            r: GcRef<$obj>,
            _s: PhantomData<&'s ()>,
        }

        impl<'s> $name<'s> {
            #[inline]
            const fn wrap(r: GcRef<$obj>) -> Self {
                Self { r, _s: PhantomData }
            }

            /// The raw value. It is not rooted on its own.
            #[inline]
            pub const fn to_val(self) -> Val {
                Val::$variant(self.r)
            }

            /// The value as a dynamically typed handle.
            #[inline]
            pub const fn to_value(self) -> Value<'s> {
                Value::wrap(Val::$variant(self.r))
            }
        }
    };
}

handle!(
    /// A rooted table handle.
    Table, TableObj, Table
);
handle!(
    /// A rooted function handle (Lua or Rust closure).
    Function, Closure, Function
);
handle!(
    /// A rooted string handle.
    LuaStr, LuaString, Str
);
handle!(
    /// A rooted full-userdata handle.
    Userdata, UserdataObj, Userdata
);
handle!(
    /// A rooted coroutine handle.
    Thread, LuaThread, Thread
);

/// A rooted handle to a value of any type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Value<'s> {
    v: Val,
    _s: PhantomData<&'s ()>,
}

impl Value<'_> {
    #[inline]
    const fn wrap(v: Val) -> Self {
        Self { v, _s: PhantomData }
    }

    /// The raw value. It is not rooted on its own.
    #[inline]
    pub const fn to_val(self) -> Val {
        self.v
    }

    /// The Lua type name, as returned by `type()`.
    pub fn type_name(self) -> &'static str {
        self.v.type_name()
    }

    /// Returns `true` if the value is `nil`.
    pub fn is_nil(self) -> bool {
        self.v.is_nil()
    }

    /// Lua truthiness: everything except `nil` and `false`.
    pub fn is_truthy(self) -> bool {
        self.v.is_truthy()
    }

    /// Converts to `T` (like reading a call result).
    pub fn to<'x, T: FromValue<'x>>(self, cx: &mut Scope<'x>) -> LuaResult<T> {
        T::from_value(cx, self.v)
    }
}

impl Table<'_> {
    /// `t[key]`, following `__index`.
    pub fn get<'x, K: IntoValue<'x>, V: FromValue<'x>>(
        self,
        cx: &mut Scope<'x>,
        key: K,
    ) -> LuaResult<V> {
        let key = key.into_val(cx);
        let v = cx.state.gettable(Val::Table(self.r), key)?;
        V::from_value(cx, v)
    }

    /// `t[key]` without metamethods.
    pub fn raw_get<'x, K: IntoValue<'x>, V: FromValue<'x>>(
        self,
        cx: &mut Scope<'x>,
        key: K,
    ) -> LuaResult<V> {
        let key = key.into_val(cx);
        let gc = &cx.state.gc;
        let v = gc
            .tables
            .get(self.r)
            .ok_or_else(|| collected("table"))?
            .get(key, &gc.string_arena);
        V::from_value(cx, v)
    }

    /// `t[key] = value`, following `__newindex`.
    pub fn set<'x, K: IntoValue<'x>, V: IntoValue<'x>>(
        self,
        cx: &mut Scope<'x>,
        key: K,
        value: V,
    ) -> LuaResult<()> {
        let key = key.into_val(cx);
        let value = value.into_val(cx);
        let has_mt = cx
            .state
            .gc
            .tables
            .get(self.r)
            .ok_or_else(|| collected("table"))?
            .metatable()
            .is_some();
        if has_mt {
            cx.state.settable(Val::Table(self.r), key, value)
        } else {
            raw_set(cx.state, self.r, key, value)
        }
    }

    /// `t[key] = value` without metamethods.
    pub fn raw_set<'x, K: IntoValue<'x>, V: IntoValue<'x>>(
        self,
        cx: &mut Scope<'x>,
        key: K,
        value: V,
    ) -> LuaResult<()> {
        let key = key.into_val(cx);
        let value = value.into_val(cx);
        raw_set(cx.state, self.r, key, value)
    }

    /// Length (`#t`; tables have no `__len` in Lua 5.1).
    pub fn len(self, cx: &Scope<'_>) -> LuaResult<usize> {
        let gc = &cx.state.gc;
        Ok(gc
            .tables
            .get(self.r)
            .ok_or_else(|| collected("table"))?
            .len(&gc.string_arena))
    }

    /// Like `next(t, key)`. Returned handles are rooted in `cx`.
    pub fn next<'x>(
        self,
        cx: &mut Scope<'x>,
        key: Value<'_>,
    ) -> LuaResult<Option<(Value<'x>, Value<'x>)>> {
        let gc = &cx.state.gc;
        let kv = gc
            .tables
            .get(self.r)
            .ok_or_else(|| collected("table"))?
            .next(key.v, &gc.string_arena)?;
        Ok(kv.map(|(k, v)| (cx.adopt(k), cx.adopt(v))))
    }

    /// Calls `f` for each key/value pair, in `next` order. Each call runs
    /// in its own nested scope, so roots do not accumulate.
    pub fn for_each<F>(self, cx: &mut Scope<'_>, mut f: F) -> LuaResult<()>
    where
        F: for<'i> FnMut(&mut Scope<'i>, Value<'i>, Value<'i>) -> LuaResult<()>,
    {
        let mut key = Val::Nil;
        loop {
            let next = {
                let gc = &cx.state.gc;
                gc.tables
                    .get(self.r)
                    .ok_or_else(|| collected("table"))?
                    .next(key, &gc.string_arena)?
            };
            let Some((k, v)) = next else {
                return Ok(());
            };
            key = k;
            cx.scope(|inner| {
                let (k, v) = (inner.adopt(k), inner.adopt(v));
                f(inner, k, v)
            })?;
        }
    }

    /// The metatable, if any.
    pub fn metatable<'x>(self, cx: &mut Scope<'x>) -> LuaResult<Option<Table<'x>>> {
        let mt = cx
            .state
            .gc
            .tables
            .get(self.r)
            .ok_or_else(|| collected("table"))?
            .metatable();
        Ok(mt.map(|m| {
            cx.root(Val::Table(m));
            Table::wrap(m)
        }))
    }

    /// Sets (or clears) the metatable. Applies the write barrier.
    pub fn set_metatable(self, cx: &mut Scope<'_>, mt: Option<Table<'_>>) -> LuaResult<()> {
        if cx.state.gc.set_table_metatable(self.r, mt.map(|t| t.r)) {
            Ok(())
        } else {
            Err(collected("table"))
        }
    }
}

// Crate-internal raw access for library loops. These do not root what
// they return: callers either write the value straight back, pass it as
// a call argument (rooted by the callee's frame), or root it themselves.
impl Table<'_> {
    /// `lua_rawgeti`, unrooted.
    #[inline]
    pub(crate) fn raw_geti(self, cx: &Scope<'_>, i: i64) -> Val {
        cx.state
            .gc
            .tables
            .get(self.r)
            .map_or(Val::Nil, |t| t.get_int(i))
    }

    /// `lua_rawseti`, with memory accounting and the barrier.
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn raw_seti(self, cx: &mut Scope<'_>, i: i64, v: Val) -> LuaResult<()> {
        raw_set(cx.state, self.r, Val::Num(i as f64), v)
    }

    /// `lua_next`, unrooted.
    #[inline]
    pub(crate) fn next_raw(self, cx: &Scope<'_>, key: Val) -> LuaResult<Option<(Val, Val)>> {
        let gc = &cx.state.gc;
        gc.tables
            .get(self.r)
            .ok_or_else(|| collected("table"))?
            .next(key, &gc.string_arena)
    }
}

/// Passes a raw value through unchanged (internal: it is not rooted).
#[doc(hidden)]
impl<'s> IntoValue<'s> for Val {
    #[inline]
    fn into_val(self, _cx: &mut Scope<'s>) -> Val {
        self
    }
}

/// Reads a raw value without rooting it (internal: hold it only until the
/// next allocation or call).
#[doc(hidden)]
impl<'s> FromValue<'s> for Val {
    #[inline]
    fn from_value(_cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
        Ok(v)
    }
}

/// Raw set with memory accounting and the backward barrier.
fn raw_set(state: &mut LuaState, r: GcRef<TableObj>, key: Val, value: Val) -> LuaResult<()> {
    let gc = &mut state.gc;
    let table = gc.tables.get_mut(r).ok_or_else(|| collected("table"))?;
    let before = table.estimated_memory();
    table.raw_set(key, value, &gc.string_arena)?;
    let after = table.estimated_memory();
    if after > before {
        gc.gc_state.track_alloc(after - before);
    }
    gc.barrier_back(r);
    Ok(())
}

impl Function<'_> {
    /// Calls the function. Arguments convert with [`IntoValues`]; results
    /// convert with [`FromValues`] and are rooted in `cx`.
    pub fn call<'x, A: IntoValues<'x>, R: FromValues<'x>>(
        self,
        cx: &mut Scope<'x>,
        args: A,
    ) -> LuaResult<R> {
        cx.call_val(Val::Function(self.r), args, false)
    }

    /// Like [`Function::call`], but a runtime error's message carries a
    /// `debug.traceback`-style stack trace, as `lua.c` reports errors.
    pub fn call_traced<'x, A: IntoValues<'x>, R: FromValues<'x>>(
        self,
        cx: &mut Scope<'x>,
        args: A,
    ) -> LuaResult<R> {
        cx.call_val(Val::Function(self.r), args, true)
    }

    /// The function's environment table (`getfenv`).
    pub fn env<'x>(self, cx: &mut Scope<'x>) -> LuaResult<Table<'x>> {
        let global = cx.state.global;
        let env = match cx.state.gc.closures.get(self.r) {
            Some(Closure::Lua(lc)) => lc.env,
            Some(Closure::Rust(rc)) => rc.env.unwrap_or(global),
            None => return Err(collected("function")),
        };
        cx.root(Val::Table(env));
        Ok(Table::wrap(env))
    }

    /// Sets the function's environment table. Applies the write barrier.
    pub fn set_env(self, cx: &mut Scope<'_>, env: Table<'_>) -> LuaResult<()> {
        if cx.state.gc.set_closure_env(self.r, env.r) {
            Ok(())
        } else {
            Err(collected("function"))
        }
    }

    /// Returns `true` for functions implemented in Rust.
    pub fn is_native(self, cx: &Scope<'_>) -> bool {
        cx.state
            .gc
            .closures
            .get(self.r)
            .is_some_and(Closure::is_rust)
    }
}

impl LuaStr<'_> {
    /// The string's bytes, borrowed from the state.
    pub fn as_bytes<'c>(self, cx: &'c Scope<'_>) -> &'c [u8] {
        cx.state
            .gc
            .string_arena
            .get(self.r)
            .map_or(&[], LuaString::data)
    }

    /// The string as UTF-8, replacing invalid sequences.
    pub fn to_str_lossy<'c>(self, cx: &'c Scope<'_>) -> std::borrow::Cow<'c, str> {
        String::from_utf8_lossy(self.as_bytes(cx))
    }
}

impl Userdata<'_> {
    /// Borrows the payload as `&T`, or `None` if it holds another type.
    pub fn borrow<'c, T: std::any::Any>(self, cx: &'c Scope<'_>) -> Option<&'c T> {
        cx.state.gc.userdata.get(self.r)?.downcast_ref::<T>()
    }

    /// Borrows the payload as `&mut T`, or `None` if it holds another type.
    pub fn borrow_mut<'c, T: std::any::Any>(self, cx: &'c mut Scope<'_>) -> Option<&'c mut T> {
        cx.state.gc.userdata.get_mut(self.r)?.downcast_mut::<T>()
    }

    /// The metatable, if any.
    pub fn metatable<'x>(self, cx: &mut Scope<'x>) -> LuaResult<Option<Table<'x>>> {
        let mt = cx
            .state
            .gc
            .userdata
            .get(self.r)
            .ok_or_else(|| collected("userdata"))?
            .metatable();
        Ok(mt.map(|m| {
            cx.root(Val::Table(m));
            Table::wrap(m)
        }))
    }

    /// Sets (or clears) the metatable. Applies the write barrier.
    pub fn set_metatable(self, cx: &mut Scope<'_>, mt: Option<Table<'_>>) -> LuaResult<()> {
        if cx.state.gc.set_userdata_metatable(self.r, mt.map(|t| t.r)) {
            Ok(())
        } else {
            Err(collected("userdata"))
        }
    }

    /// Sets the environment table. Applies the write barrier.
    pub fn set_env(self, cx: &mut Scope<'_>, env: Table<'_>) -> LuaResult<()> {
        if cx.state.gc.set_userdata_env(self.r, env.r) {
            Ok(())
        } else {
            Err(collected("userdata"))
        }
    }
}

impl Thread<'_> {
    /// The coroutine's status.
    pub fn status(self, cx: &Scope<'_>) -> Option<ThreadStatus> {
        cx.state.gc.threads.get(self.r).map(|t| t.status)
    }
}

// ---------------------------------------------------------------------------
// Global: rooted beyond a scope
// ---------------------------------------------------------------------------

/// A value rooted until the last clone of this handle is dropped.
///
/// `T` is the `'static` form of a scope handle, for example
/// `Global<Table<'static>>`. Convert back with [`Global::get`].
pub struct Global<T: Rootable> {
    cell: ApiGlobalRef,
    raw: T::Raw,
}

impl<T: Rootable> Clone for Global<T> {
    fn clone(&self) -> Self {
        Self {
            cell: self.cell.clone(),
            raw: self.raw,
        }
    }
}

impl<T: Rootable> std::fmt::Debug for Global<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Global").field(&self.cell.val).finish()
    }
}

/// Scope handles that can be stored in a [`Global`].
pub trait Rootable: Copy {
    /// The scope-independent part of the handle.
    type Raw: Copy;
    /// The `'static` form of the handle, used as `Global`'s parameter.
    type Static: Rootable<Raw = Self::Raw> + 'static;
    /// The handle type in another scope.
    type At<'x>: Copy;
    /// Splits off the scope-independent part.
    fn into_raw(self) -> Self::Raw;
    /// The value the GC must keep alive.
    fn raw_val(raw: Self::Raw) -> Val;
    /// Rebuilds a handle in another scope.
    fn from_raw<'x>(raw: Self::Raw) -> Self::At<'x>;
}

macro_rules! rootable {
    ($name:ident, $obj:ty, $variant:ident) => {
        impl Rootable for $name<'_> {
            type Raw = GcRef<$obj>;
            type Static = $name<'static>;
            type At<'x> = $name<'x>;
            fn into_raw(self) -> Self::Raw {
                self.r
            }
            fn raw_val(raw: Self::Raw) -> Val {
                Val::$variant(raw)
            }
            fn from_raw<'x>(raw: Self::Raw) -> $name<'x> {
                $name::wrap(raw)
            }
        }
    };
}

rootable!(Table, TableObj, Table);
rootable!(Function, Closure, Function);
rootable!(LuaStr, LuaString, Str);
rootable!(Userdata, UserdataObj, Userdata);
rootable!(Thread, LuaThread, Thread);

impl Rootable for Value<'_> {
    type Raw = Val;
    type Static = Value<'static>;
    type At<'x> = Value<'x>;
    fn into_raw(self) -> Val {
        self.v
    }
    fn raw_val(raw: Val) -> Val {
        raw
    }
    fn from_raw<'x>(raw: Val) -> Value<'x> {
        Value::wrap(raw)
    }
}

impl<T: Rootable> Global<T> {
    /// Roots `handle` beyond its scope.
    pub fn new<H: Rootable<Static = T, Raw = T::Raw>>(cx: &mut Scope<'_>, handle: H) -> Self {
        let raw = handle.into_raw();
        let cell = ApiGlobalRef::new(ApiGlobal {
            val: H::raw_val(raw),
        });
        cx.state
            .gc
            .gc_state
            .api_globals
            .push(ApiGlobalRef::downgrade(&cell));
        Self { cell, raw }
    }

    /// A scope handle for the value, rooted in `cx`.
    pub fn get<'x>(&self, cx: &mut Scope<'x>) -> T::At<'x> {
        cx.root(self.cell.val);
        T::from_raw(self.raw)
    }
}

// ---------------------------------------------------------------------------
// Conversions: Rust -> Lua
// ---------------------------------------------------------------------------

/// Converts a Rust value into a Lua value.
pub trait IntoValue<'s> {
    /// Performs the conversion (interning strings as needed).
    fn into_val(self, cx: &mut Scope<'s>) -> Val;
}

macro_rules! into_value_handle {
    ($($name:ident),*) => {$(
        impl<'s> IntoValue<'s> for $name<'_> {
            fn into_val(self, _cx: &mut Scope<'s>) -> Val {
                self.to_val()
            }
        }
    )*};
}
into_value_handle!(Table, Function, LuaStr, Userdata, Thread);

impl<'s> IntoValue<'s> for Value<'_> {
    fn into_val(self, _cx: &mut Scope<'s>) -> Val {
        self.v
    }
}

impl<'s, T: Rootable> IntoValue<'s> for &Global<T> {
    fn into_val(self, _cx: &mut Scope<'s>) -> Val {
        self.cell.val
    }
}

macro_rules! into_value_num {
    ($($t:ty),*) => {$(
        impl<'s> IntoValue<'s> for $t {
            #[allow(clippy::cast_lossless, trivial_numeric_casts)]
            fn into_val(self, _cx: &mut Scope<'s>) -> Val {
                Val::Num(self as f64)
            }
        }
    )*};
}
into_value_num!(f64, f32, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl<'s> IntoValue<'s> for bool {
    fn into_val(self, _cx: &mut Scope<'s>) -> Val {
        Val::Bool(self)
    }
}

impl<'s> IntoValue<'s> for &str {
    fn into_val(self, cx: &mut Scope<'s>) -> Val {
        Val::Str(cx.state.gc.intern_string(self.as_bytes()))
    }
}

impl<'s> IntoValue<'s> for String {
    fn into_val(self, cx: &mut Scope<'s>) -> Val {
        Val::Str(cx.state.gc.intern_string(self.as_bytes()))
    }
}

impl<'s> IntoValue<'s> for &[u8] {
    fn into_val(self, cx: &mut Scope<'s>) -> Val {
        Val::Str(cx.state.gc.intern_string(self))
    }
}

impl<'s> IntoValue<'s> for Vec<u8> {
    fn into_val(self, cx: &mut Scope<'s>) -> Val {
        Val::Str(cx.state.gc.intern_string(&self))
    }
}

impl<'s, T: IntoValue<'s>> IntoValue<'s> for Option<T> {
    fn into_val(self, cx: &mut Scope<'s>) -> Val {
        self.map_or(Val::Nil, |v| v.into_val(cx))
    }
}

/// Converts a Rust value into a list of Lua values (call arguments or
/// native-function results).
pub trait IntoValues<'s> {
    /// Pushes the converted values onto the Lua stack and returns how
    /// many were pushed.
    fn push_into(self, cx: &mut Scope<'s>) -> u32;
}

impl<'s, T: IntoValue<'s>> IntoValues<'s> for T {
    #[inline]
    fn push_into(self, cx: &mut Scope<'s>) -> u32 {
        let v = self.into_val(cx);
        cx.state.push(v);
        1
    }
}

impl<'s> IntoValues<'s> for () {
    #[inline]
    fn push_into(self, _cx: &mut Scope<'s>) -> u32 {
        0
    }
}

impl<'s> IntoValues<'s> for Variadic<'_> {
    fn push_into(self, cx: &mut Scope<'s>) -> u32 {
        let n = self.0.len() as u32;
        for v in self.0 {
            cx.state.push(v.v);
        }
        n
    }
}

macro_rules! into_values_tuple {
    ($($t:ident),+) => {
        impl<'s, $($t: IntoValues<'s>),+> IntoValues<'s> for ($($t,)+) {
            #[allow(non_snake_case)]
            #[inline]
            fn push_into(self, cx: &mut Scope<'s>) -> u32 {
                let ($($t,)+) = self;
                0 $(+ $t.push_into(cx))+
            }
        }
    };
}
into_values_tuple!(A);
into_values_tuple!(A, B);
into_values_tuple!(A, B, C);
into_values_tuple!(A, B, C, D);
into_values_tuple!(A, B, C, D, E);
into_values_tuple!(A, B, C, D, E, F);
into_values_tuple!(A, B, C, D, E, F, G);
into_values_tuple!(A, B, C, D, E, F, G, H);

// ---------------------------------------------------------------------------
// Conversions: Lua -> Rust (values: table reads, call results)
// ---------------------------------------------------------------------------

/// Converts a Lua value into a Rust value. Handle types root the value.
pub trait FromValue<'s>: Sized {
    /// Performs the conversion.
    fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self>;
}

macro_rules! from_value_handle {
    ($($name:ident: $variant:ident, $expected:literal);*) => {$(
        impl<'s> FromValue<'s> for $name<'s> {
            fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
                match v {
                    Val::$variant(r) => {
                        cx.root(v);
                        Ok($name::wrap(r))
                    }
                    other => Err(conversion_error($expected, other)),
                }
            }
        }
    )*};
}
from_value_handle!(
    Table: Table, "table";
    Function: Function, "function";
    Userdata: Userdata, "userdata";
    Thread: Thread, "thread"
);

impl<'s> FromValue<'s> for LuaStr<'s> {
    fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
        match v {
            Val::Str(r) => {
                cx.root(v);
                Ok(LuaStr::wrap(r))
            }
            Val::Num(_) => Ok(cx.create_string(format!("{v}"))),
            other => Err(conversion_error("string", other)),
        }
    }
}

impl<'s> FromValue<'s> for Value<'s> {
    fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
        Ok(cx.adopt(v))
    }
}

/// `lua_number2integer`: a C cast from `double` to `lua_Integer`.
///
/// Out-of-range and NaN values are undefined behavior in C; on x86-64,
/// where the reference interpreter runs, the conversion yields
/// `i64::MIN`. Rust's `as` would saturate instead. (NaN fails the
/// range check too.)
#[inline]
pub(crate) fn lua_integer(n: f64) -> i64 {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0; // 2^63
    if (-LIMIT..LIMIT).contains(&n) {
        n as i64
    } else {
        i64::MIN
    }
}

/// Number conversion with `lua_tonumber` coercion of numeric strings.
#[inline]
fn to_number(cx: &Scope<'_>, v: Val) -> Option<f64> {
    match v {
        Val::Num(n) => Some(n),
        Val::Str(_) => crate::vm::execute::coerce_to_number(v, &cx.state.gc),
        _ => None,
    }
}

/// String conversion with `lua_tolstring` coercion of numbers.
fn to_bytes(cx: &Scope<'_>, v: Val) -> Option<Vec<u8>> {
    match v {
        Val::Str(r) => cx.state.gc.string_arena.get(r).map(|s| s.data().to_vec()),
        Val::Num(_) => Some(format!("{v}").into_bytes()),
        _ => None,
    }
}

impl<'s> FromValue<'s> for f64 {
    #[inline]
    fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
        match v {
            Val::Num(x) => Ok(x),
            other => number_value_slow(cx, other),
        }
    }
}

/// Non-number path of a number conversion: string coercion or an error.
#[cold]
#[inline(never)]
fn number_value_slow(cx: &Scope<'_>, v: Val) -> LuaResult<f64> {
    to_number(cx, v).ok_or_else(|| conversion_error("number", v))
}

macro_rules! from_value_int {
    ($($t:ty),*) => {$(
        impl<'s> FromValue<'s> for $t {
            #[allow(trivial_numeric_casts)]
            fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
                // `lua_tointeger`: truncation toward zero.
                to_number(cx, v)
                    .map(|n| lua_integer(n) as $t)
                    .ok_or_else(|| conversion_error("number", v))
            }
        }
    )*};
}
from_value_int!(i32, i64, isize, u32, u64, usize);

impl<'s> FromValue<'s> for bool {
    fn from_value(_cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
        Ok(v.is_truthy())
    }
}

impl<'s> FromValue<'s> for Vec<u8> {
    fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
        to_bytes(cx, v).ok_or_else(|| conversion_error("string", v))
    }
}

impl<'s> FromValue<'s> for String {
    fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
        to_bytes(cx, v)
            .map(|b| Self::from_utf8_lossy(&b).into_owned())
            .ok_or_else(|| conversion_error("string", v))
    }
}

impl<'s, T: FromValue<'s>> FromValue<'s> for Option<T> {
    fn from_value(cx: &mut Scope<'s>, v: Val) -> LuaResult<Self> {
        if v.is_nil() {
            Ok(None)
        } else {
            T::from_value(cx, v).map(Some)
        }
    }
}

/// Converts a list of Lua values (call results) into a Rust value.
/// Missing values read as `nil`; extra values are ignored.
pub trait FromValues<'s>: Sized {
    /// Number of results to request from a call (`-1` for all).
    const WANTED: i32;
    /// Converts the `n` values starting at stack index `first`.
    fn from_stack(cx: &mut Scope<'s>, first: usize, n: usize) -> LuaResult<Self>;
}

impl<'s, T: FromValue<'s>> FromValues<'s> for T {
    const WANTED: i32 = 1;
    #[inline]
    fn from_stack(cx: &mut Scope<'s>, first: usize, _n: usize) -> LuaResult<Self> {
        // A fixed result count is always met: `poscall` pads with nil.
        let v = cx.state.stack.get(first).copied().unwrap_or(Val::Nil);
        T::from_value(cx, v)
    }
}

impl<'s> FromValues<'s> for () {
    const WANTED: i32 = 0;
    #[inline]
    fn from_stack(_cx: &mut Scope<'s>, _first: usize, _n: usize) -> LuaResult<Self> {
        Ok(())
    }
}

impl<'s> FromValues<'s> for Variadic<'s> {
    const WANTED: i32 = LUA_MULTRET;
    fn from_stack(cx: &mut Scope<'s>, first: usize, n: usize) -> LuaResult<Self> {
        Ok(Variadic(
            (0..n)
                .map(|i| {
                    let v = cx.result_at(first, n, i);
                    cx.adopt(v)
                })
                .collect(),
        ))
    }
}

macro_rules! from_values_tuple {
    ($($t:ident: $i:tt),+) => {
        impl<'s, $($t: FromValue<'s>),+> FromValues<'s> for ($($t,)+) {
            const WANTED: i32 = [$($i),+].len() as i32;
            fn from_stack(cx: &mut Scope<'s>, first: usize, _n: usize) -> LuaResult<Self> {
                // A fixed result count is always met: `poscall` pads with nil.
                Ok(($({
                    let v = cx.state.stack.get(first + $i).copied().unwrap_or(Val::Nil);
                    $t::from_value(cx, v)?
                },)+))
            }
        }
    };
}
from_values_tuple!(A: 0);
from_values_tuple!(A: 0, B: 1);
from_values_tuple!(A: 0, B: 1, C: 2);
from_values_tuple!(A: 0, B: 1, C: 2, D: 3);
from_values_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4);
from_values_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5);
from_values_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6);
from_values_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6, H: 7);

/// Any number of values: the remaining arguments, all call results, or
/// a variable number of results.
#[derive(Debug, Clone, Default)]
pub struct Variadic<'s>(pub Vec<Value<'s>>);

// ---------------------------------------------------------------------------
// Conversions: native-function arguments (luaL_check* semantics)
// ---------------------------------------------------------------------------

/// Reads one native-function argument, following PUC-Rio's `luaL_check*`
/// family: coercion rules, `nil` versus absent, and error messages.
///
/// | Type | Rule |
/// |---|---|
/// | `f64`, integers | `luaL_checknumber` / `luaL_checkinteger` |
/// | `Vec<u8>`, `String`, `LuaStr` | `luaL_checklstring` (numbers convert) |
/// | `bool` | `lua_toboolean` (absent is `false`) |
/// | `Table`, `Function`, `Userdata`, `Thread` | `luaL_checktype` |
/// | `Value` | `luaL_checkany` (absent is an error, `nil` is not) |
/// | `Option<T>` | `luaL_opt`: absent or `nil` is `None` |
/// | `Variadic` | all remaining arguments |
pub trait FromArg<'s>: Sized {
    /// Reads argument `n` (1-based).
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self>;
}

impl<'s> FromArg<'s> for f64 {
    #[inline]
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
        match cx.arg_val(n) {
            Some(Val::Num(x)) => Ok(x),
            other => number_arg_slow(cx, n, other),
        }
    }
}

/// Non-number path of a number argument: string coercion or an error.
#[cold]
#[inline(never)]
fn number_arg_slow(cx: &Scope<'_>, n: usize, v: Option<Val>) -> LuaResult<f64> {
    v.and_then(|v| to_number(cx, v))
        .ok_or_else(|| cx.type_error(n, "number"))
}

macro_rules! from_arg_int {
    ($($t:ty),*) => {$(
        impl<'s> FromArg<'s> for $t {
            #[allow(trivial_numeric_casts)]
            fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
                // `luaL_checkinteger`: truncation toward zero.
                f64::from_arg(cx, n).map(|v| lua_integer(v) as $t)
            }
        }
    )*};
}
from_arg_int!(i32, i64, isize, u32, u64, usize);

impl<'s> FromArg<'s> for bool {
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
        Ok(cx.arg_val(n).is_some_and(Val::is_truthy))
    }
}

impl<'s> FromArg<'s> for Vec<u8> {
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
        cx.arg_val(n)
            .and_then(|v| to_bytes(cx, v))
            .ok_or_else(|| cx.type_error(n, "string"))
    }
}

impl<'s> FromArg<'s> for String {
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
        Vec::<u8>::from_arg(cx, n).map(|b| Self::from_utf8_lossy(&b).into_owned())
    }
}

impl<'s> FromArg<'s> for LuaStr<'s> {
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
        match cx.arg_val(n) {
            Some(Val::Str(r)) => Ok(LuaStr::wrap(r)),
            Some(v @ Val::Num(_)) => {
                // `lua_tolstring` converts the stack slot in place, so the
                // string stays rooted by the frame.
                let r = cx.state.gc.intern_string(format!("{v}").as_bytes());
                cx.state.stack_set(cx.base + n - 1, Val::Str(r));
                Ok(LuaStr::wrap(r))
            }
            _ => Err(cx.type_error(n, "string")),
        }
    }
}

macro_rules! from_arg_handle {
    ($($name:ident: $variant:ident, $expected:literal);*) => {$(
        impl<'s> FromArg<'s> for $name<'s> {
            fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
                match cx.arg_val(n) {
                    // Rooted by the caller's frame.
                    Some(Val::$variant(r)) => Ok($name::wrap(r)),
                    _ => Err(cx.type_error(n, $expected)),
                }
            }
        }
    )*};
}
from_arg_handle!(
    Table: Table, "table";
    Function: Function, "function";
    Userdata: Userdata, "userdata";
    Thread: Thread, "thread"
);

impl<'s> FromArg<'s> for Value<'s> {
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
        cx.arg_val(n)
            .map(Value::wrap)
            .ok_or_else(|| cx.arg_error(n, "value expected"))
    }
}

impl<'s, T: FromArg<'s>> FromArg<'s> for Option<T> {
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
        match cx.arg_val(n) {
            None | Some(Val::Nil) => Ok(None),
            Some(_) => T::from_arg(cx, n).map(Some),
        }
    }
}

impl<'s> FromArg<'s> for Variadic<'s> {
    fn from_arg(cx: &mut Scope<'s>, n: usize) -> LuaResult<Self> {
        let n = n.max(1);
        Ok(Variadic(
            (n..=cx.nargs)
                .filter_map(|i| cx.arg_val(i))
                .map(Value::wrap)
                .collect(),
        ))
    }
}

/// Reads several native-function arguments, starting at a position.
pub trait FromArgs<'s>: Sized {
    /// Reads arguments starting at `first` (1-based).
    fn from_args(cx: &mut Scope<'s>, first: usize) -> LuaResult<Self>;
}

impl<'s, T: FromArg<'s>> FromArgs<'s> for T {
    fn from_args(cx: &mut Scope<'s>, first: usize) -> LuaResult<Self> {
        T::from_arg(cx, first)
    }
}

impl<'s> FromArgs<'s> for () {
    fn from_args(_cx: &mut Scope<'s>, _first: usize) -> LuaResult<Self> {
        Ok(())
    }
}

macro_rules! from_args_tuple {
    ($($t:ident: $i:tt),+) => {
        impl<'s, $($t: FromArg<'s>),+> FromArgs<'s> for ($($t,)+) {
            fn from_args(cx: &mut Scope<'s>, first: usize) -> LuaResult<Self> {
                Ok(($($t::from_arg(cx, first + $i)?,)+))
            }
        }
    };
}
from_args_tuple!(A: 0);
from_args_tuple!(A: 0, B: 1);
from_args_tuple!(A: 0, B: 1, C: 2);
from_args_tuple!(A: 0, B: 1, C: 2, D: 3);
from_args_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4);
from_args_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5);
from_args_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6);
from_args_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6, H: 7);
