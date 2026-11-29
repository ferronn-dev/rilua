//! rilua — Lua 5.1.1 implemented in Rust.
//!
//! A from-scratch implementation targeting behavioral equivalence with
//! the PUC-Rio reference interpreter. Designed for embedding in Rust
//! applications, with a focus on the World of Warcraft addon variant.
//!
//! # Architecture
//!
//! Pipeline: Source -> Lexer -> Parser -> AST -> Compiler -> Proto -> VM
//!
//! See `docs/src/architecture.md` for design documentation.
//!
//! # Usage
//!
//! ```rust
//! use rilua::Lua;
//!
//! let mut lua = Lua::new().unwrap();
//! lua.exec("print(1 + 2)").unwrap();
//!
//! // Rust reaches Lua values through scoped handles; see `scope`.
//! let x: f64 = lua
//!     .scope(|cx| {
//!         let g = cx.globals();
//!         g.set(cx, "x", 42.0)?;
//!         g.get(cx, "x")
//!     })
//!     .unwrap();
//! assert_eq!(x, 42.0);
//! ```

// Internal modules. They are public only so that rilua's own tools
// (`riluac`, fuzzers, benchmarks) can reach them; they are not part of
// the supported API and change without notice.
#[doc(hidden)]
pub mod compiler;
#[cfg(feature = "dynmod")]
pub mod dynmod;
pub mod error;
pub(crate) mod platform;
pub mod scope;
#[doc(hidden)]
pub mod stdlib;
#[doc(hidden)]
pub mod vm;

pub use error::{LuaError, LuaResult, RuntimeError, runtime_error};
pub use stdlib::StdLib;
pub use vm::state::ThreadStatus;

use vm::callinfo::LUA_MULTRET;
use vm::closure::{Closure, LuaClosure};
use vm::execute::{CallResult, execute};
use vm::proto::{Proto, ProtoRef};
use vm::state::{Gc, LuaState};
use vm::value::Val;

// ---------------------------------------------------------------------------
// Interrupt flag — cross-platform, WASM-safe
// ---------------------------------------------------------------------------

use std::sync::atomic::{AtomicBool, Ordering};

/// Global interrupt flag set by the embedder's signal handler.
///
/// The VM checks this in the execute loop and raises a runtime error
/// when set. `AtomicBool` is async-signal-safe on all platforms.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Sets the interrupt flag.
///
/// Call this from a signal handler or other external interrupt source.
/// The VM will check the flag on the next instruction dispatch and
/// raise a runtime error.
pub fn set_interrupted() {
    INTERRUPTED.store(true, Ordering::Relaxed);
}

/// Clears the interrupt flag.
///
/// Call this before starting execution to ensure a stale flag from a
/// previous run does not immediately trigger an error.
pub fn clear_interrupted() {
    INTERRUPTED.store(false, Ordering::Relaxed);
}

/// Checks and auto-clears the interrupt flag.
///
/// Returns `true` if the flag was set, and atomically clears it.
/// The clear-on-read avoids repeated interrupts from a single Ctrl+C.
pub(crate) fn check_interrupted() -> bool {
    // Fast path: a relaxed load (mov on x86, ldr on ARM) costs ~1 cycle.
    // Only pay for the store on the rare true path.
    if INTERRUPTED.load(Ordering::Relaxed) {
        INTERRUPTED.store(false, Ordering::Relaxed);
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// Lua struct: high-level embedding API
// ---------------------------------------------------------------------------

/// A Lua interpreter instance.
///
/// Owns the full VM state including value stack, call stack, GC heap,
/// and global table. All interaction with Lua values goes through this
/// struct.
pub struct Lua {
    state: LuaState,
}

// SAFETY: With the `send` feature enabled, all fields of `LuaState` are
// `Send`-safe:
// - `ProtoRef` is `Arc<Proto>` (Send + Sync)
// - `UserDataBox` is `Box<dyn Any + Send>` (Send)
// - `GcRef<T>` is two `u32` indices + PhantomData (Send)
// - `Gc` contains `Arena<T>` (Vec of owned data) and `StringTable` (HashMap)
// - `IoFile` has `unsafe impl Send` (FILE* can be transferred between threads)
// - All other fields are primitives, `Vec<Val>`, `Vec<CallInfo>`, etc.
//
// `Lua` requires `&mut self` for all operations, preventing concurrent access.
// This impl enables embedding rilua in frameworks (e.g., bevy_mod_scripting)
// that store script contexts behind a Mutex.
#[cfg(feature = "send")]
#[allow(unsafe_code)]
unsafe impl Send for Lua {}

impl Lua {
    /// Creates a new Lua state with all standard libraries loaded.
    pub fn new() -> LuaResult<Self> {
        let mut lua = Self {
            state: LuaState::new(),
        };
        stdlib::open_libs(&mut lua.state)?;
        Ok(lua)
    }

    /// Creates a new Lua state with no libraries loaded.
    ///
    /// The state has a global table and registry but no standard
    /// functions (`print`, `type`, etc.) are available.
    pub fn new_empty() -> Self {
        Self {
            state: LuaState::new(),
        }
    }

    /// Creates a new Lua state with selected standard libraries.
    ///
    /// ```rust
    /// use rilua::{Lua, StdLib};
    ///
    /// let lua = Lua::new_with(StdLib::BASE | StdLib::STRING).unwrap();
    /// ```
    pub fn new_with(libs: StdLib) -> LuaResult<Self> {
        let mut lua = Self {
            state: LuaState::new(),
        };
        stdlib::open_libs_selective(&mut lua.state, libs)?;
        Ok(lua)
    }

    // -----------------------------------------------------------------------
    // Execution
    // -----------------------------------------------------------------------

    /// Compiles and executes a Lua source string.
    ///
    /// The chunk name is set to `"=(string)"`.
    pub fn exec(&mut self, source: &str) -> LuaResult<()> {
        self.exec_bytes(source.as_bytes(), "=(string)")
    }

    /// Compiles and executes Lua source bytes with a given chunk name.
    ///
    /// Source is `&[u8]` because Lua files may contain arbitrary byte
    /// sequences (e.g. `\0`, `\255` in string literals).
    pub fn exec_bytes(&mut self, source: &[u8], name: &str) -> LuaResult<()> {
        let proto = compile_or_undump(source, name)?;
        self.run_proto(proto)
    }

    /// Reads a file and executes its contents as a Lua chunk.
    ///
    /// The chunk name is set to `@<path>` following PUC-Rio convention.
    pub fn exec_file(&mut self, path: &str) -> LuaResult<()> {
        let source = std::fs::read(path).map_err(|e| {
            LuaError::Runtime(RuntimeError {
                message: format!("cannot open {path}: {e}"),
                level: 0,
                traceback: vec![],
            })
        })?;
        let name = format!("@{path}");
        self.exec_bytes(&source, &name)
    }

    // -----------------------------------------------------------------------
    // Scoped handles
    // -----------------------------------------------------------------------

    /// Runs `f` with a [`scope::Scope`] over this state.
    ///
    /// Handles created inside are rooted until `f` returns. See
    /// [`scope`] for the handle types and native functions.
    pub fn scope<R>(
        &mut self,
        f: impl for<'s> FnOnce(&mut scope::Scope<'s>) -> LuaResult<R>,
    ) -> LuaResult<R> {
        scope::Scope::host(&mut self.state, f)
    }

    // -----------------------------------------------------------------------
    // Garbage collector control (`collectgarbage` equivalents)
    // -----------------------------------------------------------------------

    /// Runs a full collection cycle (`collectgarbage("collect")`).
    pub fn gc_collect(&mut self) -> LuaResult<()> {
        self.state.full_gc()
    }

    /// Stops automatic collection (`collectgarbage("stop")`).
    pub fn gc_stop(&mut self) {
        self.state.gc.gc_state.gc_threshold = usize::MAX;
    }

    /// Restarts automatic collection (`collectgarbage("restart")`).
    pub fn gc_restart(&mut self) {
        self.state.gc.gc_state.gc_threshold = self.state.gc.gc_state.total_bytes;
    }

    /// Performs an incremental step with the given work budget. Returns
    /// `true` if a cycle finished.
    pub fn gc_step(&mut self, budget: i64) -> LuaResult<bool> {
        self.state.gc_step(budget)
    }

    /// Memory in use, in bytes (`collectgarbage("count") * 1024`).
    pub fn memory_used(&self) -> usize {
        self.state.gc.gc_state.total_bytes
    }

    /// Sets the collector pause (`collectgarbage("setpause")`). Returns
    /// the previous value.
    pub fn gc_set_pause(&mut self, pause: u32) -> u32 {
        std::mem::replace(&mut self.state.gc.gc_state.gc_pause, pause)
    }

    /// Sets the collector step multiplier (`collectgarbage("setstepmul")`).
    /// Returns the previous value.
    pub fn gc_set_step_multiplier(&mut self, stepmul: u32) -> u32 {
        std::mem::replace(&mut self.state.gc.gc_state.gc_stepmul, stepmul)
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Patches string constants, creates a main closure, and executes it.
    fn run_proto(&mut self, proto: ProtoRef) -> LuaResult<()> {
        let mut proto = ProtoRef::try_unwrap(proto).unwrap_or_else(|rc| (*rc).clone());
        patch_string_constants(&mut proto, &mut self.state.gc);
        let proto = ProtoRef::new(proto);

        let num_upvalues = proto.num_upvalues as usize;
        let mut lua_cl = LuaClosure::new(proto, self.state.global);
        // Binary-loaded protos may have upvalues; create fresh nil slots.
        for _ in 0..num_upvalues {
            let uv = vm::closure::Upvalue::new_closed(Val::Nil);
            let uv_ref = self.state.gc.alloc_upvalue(uv);
            lua_cl.upvalues.push(uv_ref);
        }
        let closure_ref = self.state.gc.alloc_closure(Closure::Lua(lua_cl));

        self.state.stack_set(0, Val::Function(closure_ref));
        self.state.top = 1;
        self.state.base = 1;

        let save_ci = self.state.ci;
        let result = match self.state.precall(0, LUA_MULTRET) {
            Ok(CallResult::Lua) => execute(&mut self.state),
            Ok(CallResult::Rust) => Ok(()),
            Err(e) => Err(e),
        };
        if result.is_err() {
            // Like `lua_pcall`: drop the failed chunk's frames so later
            // calls (and their tracebacks) start from a clean stack.
            self.state.ci = save_ci;
            self.state.top = 1;
            self.state.base = 1;
        }
        result
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Resolves string constant placeholders in a Proto using the GC.
///
/// During compilation, string constants are stored as `Val::Nil` with
/// Compiles source code or loads a precompiled binary chunk.
///
/// Detects the `\x1bLua` signature and dispatches to `undump` for binary
/// chunks or `compile` for source text. Both return an unpatched Proto
/// (strings in `string_pool`, `Val::Nil` placeholders).
pub(crate) fn compile_or_undump(source: &[u8], name: &str) -> LuaResult<ProtoRef> {
    // Skip shebang line before checking for binary signature.
    // PUC-Rio's luaL_loadfile reads past the leading '#' line, then
    // checks if the remaining content starts with LUA_SIGNATURE.
    let data = if source.first() == Some(&b'#') {
        // Find end of first line.
        match source.iter().position(|&b| b == b'\n') {
            Some(pos) => &source[pos + 1..],
            None => &[], // Only a shebang line, no content.
        }
    } else {
        source
    };
    if data.starts_with(vm::dump::LUA_SIGNATURE) {
        vm::undump::undump(data, name)
    } else {
        // Pass the original source (with shebang) to the compiler.
        // The lexer handles shebang stripping internally.
        compiler::compile(source, name)
    }
}

/// their raw bytes recorded in `proto.string_pool`. This function
/// interns each string via the GC and replaces the placeholder with
/// the real `Val::Str` value. Recurses into child protos.
pub(crate) fn patch_string_constants(proto: &mut Proto, gc: &mut Gc) {
    for (idx, bytes) in proto.string_pool.drain(..) {
        let str_ref = gc.intern_string(&bytes);
        proto.constants[idx as usize] = Val::Str(str_ref);
    }
    for child in &mut proto.protos {
        patch_string_constants(ProtoRef::make_mut(child), gc);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::float_cmp)]

    use super::*;

    #[test]
    fn lua_new_creates_working_state() {
        let mut lua = Lua::new().unwrap();
        lua.exec("assert(type(print) == 'function')").unwrap();
    }

    #[test]
    fn lua_new_empty_has_no_libs() {
        let mut lua = Lua::new_empty();
        assert!(lua.exec("print(1)").is_err());
    }

    #[test]
    fn lua_new_with_selective() {
        let mut lua = Lua::new_with(StdLib::BASE | StdLib::MATH).unwrap();
        lua.exec("assert(math.floor(1.5) == 1 and string == nil)")
            .unwrap();
    }

    #[test]
    fn lua_exec_syntax_error() {
        let mut lua = Lua::new().unwrap();
        assert!(matches!(lua.exec("local = 1"), Err(LuaError::Syntax(_))));
    }

    #[test]
    fn lua_gc_controls() {
        let mut lua = Lua::new().unwrap();
        lua.exec("t = {} for i = 1, 1000 do t[i] = {} end t = nil")
            .unwrap();
        let before = lua.memory_used();
        lua.gc_collect().unwrap();
        assert!(lua.memory_used() < before);
        assert_eq!(lua.gc_set_pause(150), vm::gc::collector::DEFAULT_GC_PAUSE);
        assert_eq!(lua.gc_set_pause(200), 150);
        lua.gc_stop();
        lua.gc_restart();
        while !lua.gc_step(1 << 20).unwrap() {}
    }

    // -- Interrupt flag --

    #[test]
    fn interrupt_flag_set_and_check() {
        clear_interrupted();
        set_interrupted();
        assert!(check_interrupted(), "flag should be true after set");
        assert!(!check_interrupted(), "flag should auto-clear after check");
    }

    #[test]
    fn interrupt_flag_clear() {
        clear_interrupted();
        set_interrupted();
        clear_interrupted();
        assert!(!check_interrupted(), "flag should be false after clear");
    }

    /// Compile-time assertion that `Lua` is `Send` when the `send`
    /// feature is enabled.
    #[cfg(feature = "send")]
    #[test]
    fn lua_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Lua>();
    }
}
