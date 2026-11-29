//! Mirrors the "Implementing Native Functions" code block in
//! `docs/src/api.md`.
//!
//! Keep this file in sync with the snippet: changes here must be
//! reflected in the docs and vice versa.
//!
//! Usage:
//!     cargo run --example native_function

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
