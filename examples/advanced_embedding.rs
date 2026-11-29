//! Advanced embedding example for rilua.
//!
//! Demonstrates:
//! - Creating userdata with a shared metatable (a `Vec2` type)
//! - Static native functions (`native!`) and closures (`create_function`)
//! - Typed arguments, results and table access
//! - Calling Lua functions from Rust and reading results
//! - Coroutine interaction from Rust
//! - Error handling patterns
//!
//! Usage:
//!     cargo run --example advanced_embedding

#![allow(clippy::expect_used)]

use rilua::scope::{Function, Rets, Scope, Table, Thread, Userdata, Value};
use rilua::{Lua, LuaError, LuaResult, RuntimeError, StdLib, runtime_error};

// ---------------------------------------------------------------------------
// Vec2 userdata type
// ---------------------------------------------------------------------------

/// A 2D vector stored as Lua userdata.
#[derive(Debug, Clone, Copy)]
struct Vec2 {
    x: f64,
    y: f64,
}

/// Registry key under which the shared `Vec2` metatable is stored.
const VEC2_MT: &str = "Vec2";

/// Reads argument `n` as a `Vec2`.
fn vec2_arg(cx: &mut Scope<'_>, n: usize) -> LuaResult<Vec2> {
    let ud: Userdata<'_> = cx.arg(n)?;
    ud.borrow::<Vec2>(cx)
        .copied()
        .ok_or_else(|| runtime_error("Vec2 expected"))
}

/// Creates a `Vec2` userdata with the shared metatable.
fn new_vec2<'s>(cx: &mut Scope<'s>, v: Vec2) -> LuaResult<Userdata<'s>> {
    let ud = cx.create_userdata(v);
    let mt: Option<Table<'_>> = cx.registry().raw_get(cx, VEC2_MT)?;
    ud.set_metatable(cx, mt)?;
    Ok(ud)
}

// -- Native functions exposed to Lua --

/// `vec2_new(x, y) -> Vec2`
fn vec2_new<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let (x, y): (f64, f64) = cx.args()?;
    let v = new_vec2(cx, Vec2 { x, y })?;
    Ok(cx.ret(v))
}

/// `vec2_tostring(v) -> string`, also `__tostring`
fn vec2_tostring<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let v = vec2_arg(cx, 1)?;
    Ok(cx.ret(format!("Vec2({}, {})", v.x, v.y)))
}

/// `__add`: Vec2 + Vec2
fn vec2_add<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let (a, b) = (vec2_arg(cx, 1)?, vec2_arg(cx, 2)?);
    let v = new_vec2(
        cx,
        Vec2 {
            x: a.x + b.x,
            y: a.y + b.y,
        },
    )?;
    Ok(cx.ret(v))
}

/// `__mul`: Vec2 * number
fn vec2_mul<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let a = vec2_arg(cx, 1)?;
    let s: f64 = cx.arg(2)?;
    let v = new_vec2(
        cx,
        Vec2 {
            x: a.x * s,
            y: a.y * s,
        },
    )?;
    Ok(cx.ret(v))
}

/// `__len`: #Vec2 returns the magnitude
fn vec2_len<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let v = vec2_arg(cx, 1)?;
    Ok(cx.ret(v.x.hypot(v.y)))
}

/// `__eq`: Vec2 == Vec2
#[allow(clippy::float_cmp)]
fn vec2_eq<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let (a, b) = (vec2_arg(cx, 1)?, vec2_arg(cx, 2)?);
    Ok(cx.ret(a.x == b.x && a.y == b.y))
}

// ---------------------------------------------------------------------------
// Setup: create the Vec2 metatable and register globals
// ---------------------------------------------------------------------------

fn setup(lua: &mut Lua) -> LuaResult<()> {
    lua.scope(|cx| {
        // All Vec2 userdata share one metatable, kept in the registry.
        let mt = cx.create_table();
        for (name, f) in [
            ("__add", rilua::native!(vec2_add)),
            ("__mul", rilua::native!(vec2_mul)),
            ("__len", rilua::native!(vec2_len)),
            ("__eq", rilua::native!(vec2_eq)),
            ("__tostring", rilua::native!(vec2_tostring)),
        ] {
            let f = cx.create_static(f);
            mt.raw_set(cx, name, f)?;
        }
        cx.registry().raw_set(cx, VEC2_MT, mt)?;

        let g = cx.globals();
        let f = cx.create_static(rilua::native!(vec2_new));
        g.set(cx, "vec2_new", f)?;
        let f = cx.create_static(rilua::native!(vec2_tostring));
        g.set(cx, "vec2_tostring", f)?;

        // A closure that captures Rust state.
        let bias = 0.0;
        let rust_add = cx.create_function(move |cx| {
            let (a, b): (f64, f64) = cx.args()?;
            Ok(cx.ret(a + b + bias))
        });
        g.set(cx, "rust_add", rust_add)
    })
}

// ---------------------------------------------------------------------------
// Demonstrate calling Lua from Rust
// ---------------------------------------------------------------------------

fn demo_call_lua_function(lua: &mut Lua) -> LuaResult<()> {
    println!("\n=== Calling Lua functions from Rust ===");
    lua.scope(|cx| {
        // Call make_config() defined in advanced.lua.
        let make_config: Function<'_> = cx.globals().get(cx, "make_config")?;
        let config: Table<'_> = make_config.call(cx, ())?;

        let name: String = config.get(cx, "name")?;
        println!("config.name = {name}");
        let version: f64 = config.get(cx, "version")?;
        println!("config.version = {version}");

        let features: Table<'_> = config.get(cx, "features")?;
        let mut names = Vec::new();
        for i in 1..=features.len(cx)? {
            names.push(features.get::<_, String>(cx, i)?);
        }
        println!("config.features = [{}]", names.join(", "));
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Demonstrate coroutine interaction from Rust
// ---------------------------------------------------------------------------

fn demo_coroutine(lua: &mut Lua) -> LuaResult<()> {
    println!("\n=== Coroutine interaction from Rust ===");
    lua.scope(|cx| {
        // Call make_counter(1, 5) to get a coroutine.
        let make_counter: Function<'_> = cx.globals().get(cx, "make_counter")?;
        let co: Thread<'_> = make_counter.call(cx, (1, 5))?;
        let coroutine: Table<'_> = cx.globals().get(cx, "coroutine")?;
        let resume: Function<'_> = coroutine.get(cx, "resume")?;

        println!("Resuming coroutine from Rust:");
        loop {
            let (ok, value): (bool, Value<'_>) = resume.call(cx, co)?;
            if !ok {
                println!("  coroutine finished");
                break;
            }
            match value.type_name() {
                "number" => println!("  yielded: {}", value.to::<f64>(cx)?),
                "string" => println!("  returned: {}", value.to::<String>(cx)?),
                other => println!("  returned a {other}"),
            }
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Demonstrate error handling from Rust
// ---------------------------------------------------------------------------

// Uniform signature with the other demo steps.
#[allow(clippy::unnecessary_wraps)]
fn demo_error_handling(lua: &mut Lua) -> LuaResult<()> {
    println!("\n=== Error handling from Rust ===");

    // Attempt to execute code that raises an error.
    match lua.exec("error('boom from Lua')") {
        Ok(()) => println!("  (no error)"),
        Err(e) => println!("  caught error: {e}"),
    }

    // Call a function with traced errors (includes a stack trace).
    let traced = lua.scope(|cx| {
        let bad = cx.load("return 1 + nil", "=bad")?;
        bad.call_traced::<_, f64>(cx, ())
    });
    match traced {
        Ok(v) => println!("  result: {v}"),
        Err(e) => println!("  traced error: {e}"),
    }

    // Creating Rust errors.
    let custom_err: LuaError = runtime_error("custom error from Rust");
    println!("  custom error: {custom_err}");
    let detailed_err = LuaError::Runtime(RuntimeError {
        message: "detailed error".into(),
        level: 1,
        traceback: vec![],
    });
    println!("  detailed error: {detailed_err}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Demonstrate type conversions
// ---------------------------------------------------------------------------

fn demo_type_conversions(lua: &mut Lua) -> LuaResult<()> {
    println!("\n=== Type conversions ===");
    lua.scope(|cx| {
        let g = cx.globals();
        g.set(cx, "my_int", 42i32)?;
        g.set(cx, "my_str", "hello from Rust")?;
        g.set(cx, "my_bool", true)?;
        g.set(cx, "my_float", 9.81f64)?;
        g.set(cx, "my_nil", Option::<i32>::None)?;

        println!("  i32:       {}", g.get::<_, i32>(cx, "my_int")?);
        println!("  String:    {}", g.get::<_, String>(cx, "my_str")?);
        println!("  bool:      {}", g.get::<_, bool>(cx, "my_bool")?);
        println!("  f64:       {}", g.get::<_, f64>(cx, "my_float")?);
        println!("  Option:    {:?}", g.get::<_, Option<i32>>(cx, "my_nil")?);

        // Multi-value return.
        let swap = cx.load("return function(a, b) return b, a end", "=swap")?;
        let swap: Function<'_> = swap.call(cx, ())?;
        let (a, b): (f64, f64) = swap.call(cx, (1, 2))?;
        println!("  swap(1, 2) = ({a}, {b})");
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

/// One demo step run against the shared state.
type Step = fn(&mut Lua) -> LuaResult<()>;

fn main() {
    let mut lua = Lua::new_with(StdLib::BASE | StdLib::STRING | StdLib::COROUTINE)
        .expect("failed to create Lua state");

    let steps: [(&str, Step); 5] = [
        ("setup", setup),
        ("type conversion", demo_type_conversions),
        ("call lua function", demo_call_lua_function),
        ("coroutine", demo_coroutine),
        ("error handling", demo_error_handling),
    ];
    for (i, (what, step)) in steps.iter().enumerate() {
        if let Err(e) = step(&mut lua) {
            eprintln!("{what} error: {e}");
            std::process::exit(1);
        }
        // The companion script runs after setup.
        if i == 0
            && let Err(e) = lua.exec_file("examples/advanced.lua")
        {
            eprintln!("script error: {e}");
            std::process::exit(1);
        }
    }

    println!("\nAll demos completed.");
}
