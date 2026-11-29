use rilua::scope::{Function, Rets, Scope, Variadic};
use rilua::{Lua, LuaResult, StdLib};
use std::cell::RefCell;
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// Output capture
// ---------------------------------------------------------------------------

thread_local! {
    static OUTPUT: RefCell<String> = RefCell::new(String::new());
}

fn push_output(s: &str) {
    OUTPUT.with(|out| {
        let mut buf = out.borrow_mut();
        buf.push_str(s);
    });
}

fn take_output() -> String {
    OUTPUT.with(|out| out.borrow_mut().split_off(0))
}

// ---------------------------------------------------------------------------
// Custom print — mirrors rilua's lua_print but writes to OUTPUT buffer
// ---------------------------------------------------------------------------

fn wasm_print<'s>(cx: &mut Scope<'s>) -> LuaResult<Rets<'s>> {
    // Like `luaB_print`: convert each argument with the global `tostring`.
    let Variadic(args) = cx.args()?;
    let tostring: Function<'_> = cx.globals().get(cx, "tostring")?;
    let mut line = String::new();
    for (i, v) in args.into_iter().enumerate() {
        if i > 0 {
            line.push('\t');
        }
        let s: String = tostring.call(cx, v)?;
        line.push_str(&s);
    }
    line.push('\n');
    push_output(&line);
    Ok(Rets::none())
}

// ---------------------------------------------------------------------------
// WASM entry point
// ---------------------------------------------------------------------------

/// Evaluate a Lua source string and return the captured output.
///
/// Loads base, string, table, math, and coroutine libraries.
/// IO, OS, and package are excluded (no filesystem on WASM).
/// The `print` function is replaced with a version that captures output.
#[wasm_bindgen]
pub fn eval_lua(code: &str) -> String {
    // Clear any leftover output from a previous call.
    take_output();

    let libs = StdLib::BASE | StdLib::STRING | StdLib::TABLE | StdLib::MATH | StdLib::COROUTINE;

    let mut lua = match Lua::new_with(libs) {
        Ok(l) => l,
        Err(e) => return format!("[init error] {e}"),
    };

    // Replace print with our capturing version.
    let registered = lua.scope(|cx| {
        let print = cx.create_static(rilua::native!(wasm_print));
        cx.globals().set(cx, "print", print)
    });
    if let Err(e) = registered {
        return format!("[init error] {e}");
    }

    match lua.exec(code) {
        Ok(()) => take_output(),
        Err(e) => {
            let mut out = take_output();
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&format!("[error] {e}"));
            out
        }
    }
}
