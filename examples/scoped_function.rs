//! Mirrors the "Scoped Handles" code block in `docs/src/api.md`.
//!
//! Keep this file in sync with the snippet: changes here must be
//! reflected in the docs and vice versa.
//!
//! Usage:
//!     cargo run --example scoped_function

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
