//! Example rilua-native module.
//!
//! Exports a `rilua_open_hello` entry point that returns a module table
//! with a `greet(name)` function and a `VERSION` string.
//!
//! Build with:
//! ```sh
//! cargo build --manifest-path examples/native_module/Cargo.toml
//! ```
//!
//! Then load from Lua:
//! ```lua
//! local hello = require("hello")
//! print(hello.greet("world"))  --> Hello, world!
//! print(hello.VERSION)         --> 0.1.0
//! ```

use rilua::LuaResult;
use rilua::scope::{Rets, Scope};

/// `hello.greet([name])`: returns `"Hello, <name>!"`.
fn greet<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let name: Option<String> = cx.arg(1)?;
    let name = name.unwrap_or_else(|| "world".to_string());
    Ok(cx.ret(format!("Hello, {name}!")))
}

/// Builds the module table.
fn open<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    let module = cx.create_table();
    let greet = cx.create_static(rilua::native!(greet));
    module.set(cx, "greet", greet)?;
    module.set(cx, "VERSION", "0.1.0")?;
    Ok(cx.ret(module))
}

rilua::export_module!(rilua_open_hello, open);
