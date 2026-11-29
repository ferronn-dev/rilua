//! Mirrors the "Embedding Example" code block in `docs/src/api.md`.
//!
//! Keep this file in sync with the snippet: changes here must be
//! reflected in the docs and vice versa.
//!
//! Usage:
//!     cargo run --example embedding

#![allow(clippy::float_cmp)]

use rilua::{Lua, StdLib};

fn main() -> rilua::LuaResult<()> {
    let mut lua = Lua::new_with(StdLib::ALL)?;

    // Execute Lua code
    lua.exec(
        r#"
        x = 1 + 2
        msg = string.format("x = %d", x)
    "#,
    )?;

    lua.scope(|cx| {
        let g = cx.globals();

        // Read Lua globals from Rust
        let x: f64 = g.get(cx, "x")?;
        assert_eq!(x, 3.0);
        let msg: String = g.get(cx, "msg")?;
        assert_eq!(msg, "x = 3");

        // Set Lua globals from Rust
        g.set(cx, "greeting", "hello from Rust")?;

        // Load and call a function
        let func = cx.load("print(greeting) return 1 + 2", "=example")?;
        let n: f64 = func.call(cx, ())?;
        assert_eq!(n, 3.0);
        Ok(())
    })
}
