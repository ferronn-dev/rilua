# Public API

## Decision

**One API: scoped, rooted handles (`rilua::scope`).** Every value Rust
holds is typed and kept alive by the GC. The stack-based C-style API
is internal to the VM and standard library.

## Overview

PUC-Rio's C API reaches the heap through a virtual stack: values are
rooted while they sit on it, but they are untyped and addressed by
index. rilua bridges Rust and Lua once instead of layering Rust types
over that stack. A `Scope<'s>` owns a root area; handles created in it
carry the brand `'s`, so the compiler rejects any handle that outlives
its scope, and the GC treats every live handle as a root.

See [future-api.md](future-api.md) for planned additions.

## Core Type: Lua

```text
impl Lua {
    pub fn new() -> LuaResult<Self>;              // all standard libraries
    pub fn new_empty() -> Self;                   // globals and registry only
    pub fn new_with(libs: StdLib) -> LuaResult<Self>;

    pub fn exec(&mut self, source: &str) -> LuaResult<()>;          // "=(string)"
    pub fn exec_bytes(&mut self, source: &[u8], name: &str) -> LuaResult<()>;
    pub fn exec_file(&mut self, path: &str) -> LuaResult<()>;       // "@<path>"

    /// Runs `f` with a scope. Handles created inside stay rooted until
    /// `f` returns.
    pub fn scope<R>(&mut self, f: impl for<'s> FnOnce(&mut Scope<'s>) -> R) -> R;

    pub fn gc_collect(&mut self) -> LuaResult<()>;
    pub fn gc_stop(&mut self);
    pub fn gc_restart(&mut self);
    pub fn gc_step(&mut self, budget: i64) -> LuaResult<bool>;
    pub fn memory_used(&self) -> usize;
    pub fn gc_set_pause(&mut self, pause: u32) -> u32;
    pub fn gc_set_step_multiplier(&mut self, stepmul: u32) -> u32;
}
```

## Selective Library Loading

```text
bitflags! {
    pub struct StdLib: u16 {
        const BASE      = 0x0001;
        const PACKAGE   = 0x0002;
        const TABLE     = 0x0004;
        const IO        = 0x0008;
        const OS        = 0x0010;
        const STRING    = 0x0020;
        const MATH      = 0x0040;
        const DEBUG     = 0x0080;
        const COROUTINE = 0x0100;
        const ALL       = 0x01FF;
    }
}
```

Use `Lua::new_with(StdLib::BASE | StdLib::STRING)` to load only
selected libraries. This enables sandboxing by excluding dangerous
libraries (IO, OS, debug).

## Scopes and Handles

| Handle | Rooted by | Lifetime |
|---|---|---|
| `Table<'s>`, `Function<'s>`, `LuaStr<'s>`, `Userdata<'s>`, `Thread<'s>`, `Value<'s>` | the enclosing `Scope` | cannot escape the scope (checked by the compiler) |
| `Global<T>` | itself | until the last clone is dropped |

`Scope` creates objects (`create_table`, `create_string`,
`create_userdata`, `create_function`, `create_static`), compiles code
(`load`, `load_file`), and reaches `globals()` and `registry()`. A
nested `cx.scope(...)` releases its handles when it returns, which
bounds root growth inside loops. The rustdoc of `rilua::scope` lists
every method.

Mirrored at [`examples/scoped_function.rs`](../../examples/scoped_function.rs).

```rust
use rilua::Lua;
use rilua::scope::{Function, Global, Table};

fn main() -> rilua::LuaResult<()> {
    let mut lua = Lua::new()?;

    // A native function that captures Rust state and calls back into Lua.
    let greeting = String::from("Hello");
    let config: Global<Table<'static>> = lua.scope(|cx| {
        let greet = cx.create_function(move |cx| {
            let (name, decorate): (String, Option<Function<'_>>) = cx.args()?;
            let mut text = format!("{greeting}, {name}!");
            if let Some(f) = decorate {
                // A plain recursive call; the GC may run inside it.
                text = f.call(cx, text)?;
            }
            Ok(cx.ret(text))
        });
        cx.globals().set(cx, "greet", greet)?;

        // State that outlives this scope.
        let config = cx.create_table();
        config.set(cx, "volume", 11)?;
        Ok(Global::new(cx, config))
    })?;

    lua.exec("print(greet('Lua', string.upper))")?; // HELLO, LUA!

    let volume: f64 = lua.scope(|cx| config.get(cx).get(cx, "volume"))?;
    println!("volume = {volume}"); // volume = 11
    Ok(())
}
```

## Conversions

| Trait | Used for |
|---|---|
| `FromArg` / `FromArgs` | native-function arguments (`cx.arg(n)`, `cx.args()`) |
| `FromValue` / `FromValues` | call results and table reads |
| `IntoValue` / `IntoValues` | arguments, results (`cx.ret(...)`) and table writes |

Arguments follow PUC-Rio's `luaL_check*` rules and messages: numbers
accept numeric strings, integers truncate like the C cast, `Option<T>`
treats nil and absence alike, and errors read
`bad argument #n to 'name' (T expected, got U)` with the name taken
from the caller. Tuples (up to eight) and `Variadic` carry several
values. The full table is in the `FromArg` rustdoc.

## Implementing Native Functions

A native function has the signature
`fn(&mut Scope<'s>) -> LuaResult<Rets<'s>>`. `native!(f)` compiles it
to a static entry point (`StaticFn`) with no allocation, which
`create_static` turns into a Lua function. `create_function` takes a
closure that captures Rust state; the VM calls it through a trampoline.
The standard library is written this way.

Mirrored at [`examples/native_function.rs`](../../examples/native_function.rs).

```rust
use rilua::scope::{Rets, Scope};
use rilua::{Lua, LuaResult};

/// A native function that adds two numbers.
fn my_add<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let (a, b): (f64, f64) = cx.args()?;
    Ok(cx.ret(a + b))
}

fn main() -> LuaResult<()> {
    let mut lua = Lua::new()?;
    lua.scope(|cx| {
        let f = cx.create_static(rilua::native!(my_add));
        cx.globals().set(cx, "my_add", f)
    })?;
    lua.exec("print(my_add(10, 20))")?; // prints 30
    Ok(())
}
```

Errors returned from a native function get the `luaL_error` position
prefix, and yielding across one fails as it does for a C function.
Userdata with a shared metatable, coroutines and error handling are
shown in [`examples/advanced_embedding.rs`](../../examples/advanced_embedding.rs).

## Rooting and Barriers

**Rooting.** The GC keeps an API root area (`GcState::api_roots`).
Creating a handle pushes its value there, and a scope truncates the
area when it ends. Arguments of a native call are already rooted by
the caller's frame and cost only a type check. `Global`s are tracked
through weak references, so dropping one needs no access to the
state. Both are marked at the start of a cycle and again in the atomic
phase, because handles created during propagation are not covered by a
barrier.

**Barriers.** Handle methods are the only way to mutate the heap
through this API, and each applies the matching barrier
(`set_closure_env`, `set_userdata_metatable`, `set_table_metatable`,
`barrier_back`). `setfenv`, `debug.setfenv`, `debug.setmetatable` and
`module` use the same helpers.

**Stack-style primitives.** A few library functions stay on the
internal stack API because they manipulate frames, threads or their
own upvalues, which handles do not model: `pcall`, `xpcall`,
`select`, the `load` family, `getfenv`/`setfenv`, the iterator
factories, `require`, `module` and the loaders, `string.gmatch`'s and
`io.lines`' iterators, and the coroutine, debug and test (`T`)
libraries.

Measured costs are in [performance.md](performance.md#scoped-handles).

## Internal Stack Model

Internally, rilua uses a virtual stack similar to PUC-Rio's C API
for stdlib function implementation. You need this model to implement
stdlib functions and the debug library.

### Stack Index Addressing

Stack indices address values relative to the current call frame:

| Index type | Range | Resolution |
|-----------|-------|------------|
| Positive | 1, 2, 3, ... | Base-relative: `base + index - 1` |
| Negative | -1, -2, -3, ... | Top-relative: `top + index` |
| Pseudo-index | special constants | Registry, globals, environment, upvalues |

**Pseudo-indices** provide access to non-stack locations:

| Pseudo-index | Target |
|-------------|--------|
| `REGISTRY_INDEX` | Global registry table (shared across all threads) |
| `GLOBALS_INDEX` | Current thread's global table |
| `ENVIRON_INDEX` | Current function's environment table |
| Upvalue indices | C closure upvalue slots (one per captured value) |

### Push/Get Protocol

**Push operations** write to `stack[top]` then increment `top`.
Operations that allocate GC objects (strings, tables, closures)
trigger a GC check. Operations on immediate values (nil, boolean,
number) do not.

**Get operations** read from the addressed stack slot. Most are
non-mutating. Exception: number-to-string conversion mutates the
stack slot in place and triggers a GC check (string allocation).

**C closure upvalues** are stored as values directly inside the
closure struct (not as UpVal objects like Lua closures). When
creating a C closure with `n` upvalues, the top `n` stack values
are popped and copied into the closure's upvalue array.

### Table Operations

**With metamethods** (`gettable`/`settable`): invoke the full
`__index`/`__newindex` chain (up to 100 iterations). `gettable`
takes the key from the stack top, replaces it with the result.
`settable` takes key and value from the top, pops both.

**Without metamethods** (`rawget`/`rawset`): bypass the metamethod
chain. Call `luaH_get`/`luaH_set` directly. The raw variants require
the target to be a table (not just anything with a metatable).

**Integer shortcuts** (`rawgeti`/`rawseti`): take the integer key
as a parameter instead of from the stack.

### Call Protocol

1. Push the function onto the stack.
2. Push arguments in order (first argument pushed first).
3. Call with `(nargs, nresults)`.
4. The function and all arguments are removed.
5. `nresults` results are pushed (excess discarded, missing padded
   with nil). `MULTRET` (-1) means push all results.

**Protected calls** return a status code. On error, the function and
arguments are replaced by a single error message on the stack. An
optional error handler function is specified by stack index (converted
to a stack offset internally because the stack may be reallocated).

### Registry and Environments

**The registry** is a global table stored in the shared state. It is
accessible via the registry pseudo-index. C libraries use it to store
private data (metatables, module state, references) that should not
be accessible from Lua code.

**Function environments**: every closure (C or Lua) has an associated
environment table. For Lua closures, the environment is the table
used for global variable lookups. The environment is captured from
the creating function when a new closure is created.

**Thread environments**: each thread has its own global table. The
main thread's global table is the default environment for new
closures.

### Reference System

The reference system provides a way to store Lua values in a table
(typically the registry) and get them later by integer handle.
It is a free-list allocator using integer keys:

- `ref(table)` pops a value from the stack, stores it at an integer
  key. If there is a free slot (from a previous `unref`), it reuses
  it. Otherwise appends at `#table + 1`.
- `unref(table, ref)` adds the slot back to the free list.
- `table[0]` stores the free list head. Each free slot stores the
  index of the next free slot as its value.
- Special constants: `REF_NIL` (-1) for nil values (never stored),
  `NO_REF` (-2) for invalid references.

### Library Registration Protocol

Each standard library is loaded by pushing its opener function,
pushing the library name as argument, then calling. The opener:

1. Creates a table for the library (or reuses an existing one from
   `_LOADED`).
2. Registers all functions via closure creation and field assignment.
3. Stores the table in both `_LOADED[name]` and as a global.

The base library uses an empty name and registers directly into the
global table.

### GC Handle Correctness

Values on the Lua stack (between `stack[0]` and `stack[top-1]`) are
marked as reachable during GC traversal. This is the primary
mechanism for protecting values from collection.

**Stack traversal during GC**:

1. Mark the thread's global table.
2. Mark all values from `stack[0]` to `stack[top-1]`.
3. Nil out slots from `top` to the maximum `ci.top` across all call
   frames (clears stale references).

**GC checks** (`checkGC`) run after operations that allocate GC
objects. The check occurs before the allocation in the API function,
This order is correct because the new object does not exist yet. After
allocation, the object is immediately placed on the stack (making it
reachable).

**Write barriers** maintain the tri-color invariant during
incremental GC:

- **Forward barrier**: when a black object (already traversed) gets
  a white value (not yet traversed) stored into it, the white value
  is immediately marked.
- **Back barrier** (for tables): the table is re-grayed so it will
  be re-traversed.

C closure upvalues and table entries both require write barriers when
mutated through the API.

