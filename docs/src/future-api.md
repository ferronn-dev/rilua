# Future API Enhancements

Planned ergonomic improvements for the rilua embedding API. These are
not yet implemented. See [api.md](api.md) for the current API.

Closure-based function creation, typed table access, typed calls and
argument helpers are implemented by scoped handles; see
[api.md](api.md#scoped-handles). The sections below cover what remains.

## Trait-Based Call and Resume

Function calling and coroutine resuming currently use raw `Val` slices.
Trait-based versions would automatically convert arguments and results:

```text
impl Lua {
    /// Call a Lua function with trait-based argument/result conversion.
    pub fn call<A, R>(&mut self, func: Function, args: A) -> LuaResult<R>
    where
        A: IntoLuaMulti,
        R: FromLuaMulti,
    { ... }

    /// Protected call -- catches Lua errors.
    pub fn pcall<A, R>(
        &mut self, func: Function, args: A,
    ) -> std::result::Result<R, LuaError>
    where
        A: IntoLuaMulti,
        R: FromLuaMulti,
    { ... }

    /// Create a new coroutine from a function.
    pub fn create_thread(
        &mut self, func: Function,
    ) -> LuaResult<Thread> { ... }
}

impl Thread {
    pub fn resume<A: IntoLuaMulti, R: FromLuaMulti>(
        &self, lua: &mut Lua, args: A,
    ) -> LuaResult<R> { ... }
}

impl Function {
    pub fn call<A: IntoLuaMulti, R: FromLuaMulti>(
        &self, lua: &mut Lua, args: A,
    ) -> LuaResult<R> { ... }
}
```

This depends on tuple impls for `IntoLuaMulti` / `FromLuaMulti`
(see below).

## Tuple Multi-Value Conversions

Currently `IntoLuaMulti` and `FromLuaMulti` are only implemented for
`Vec<Val>` and `()`. Tuple impls would enable ergonomic multi-argument
and multi-return patterns:

```text
// Implemented for tuples up to reasonable arity:
impl<A: IntoLua, B: IntoLua> IntoLuaMulti for (A, B) { ... }
impl<A: FromLua, B: FromLua> FromLuaMulti for (A, B) { ... }
// ... up to 8 or 12 elements
```

This enables patterns like:

```text
let (name, age): (String, f64) = lua.call(func, ("query", 42))?;
```

## Container Conversions

Additional `IntoLua` / `FromLua` implementations for standard Rust
container types:

| Rust Type | Lua Type | Notes |
|-----------|----------|-------|
| `Vec<T>` | table (sequence) | Keys are 1-indexed integers |
| `HashMap<K, V>` | table | Key and value types must implement traits |
| `Option<T>` | T or nil | `None` maps to nil, `Some(v)` maps to v |

```text
impl<T: IntoLua> IntoLua for Vec<T> { ... }
impl<T: FromLua> FromLua for Vec<T> { ... }

impl<K: IntoLua + Eq + Hash, V: IntoLua> IntoLua for HashMap<K, V> { ... }
impl<K: FromLua + Eq + Hash, V: FromLua> FromLua for HashMap<K, V> { ... }

impl<T: IntoLua> IntoLua for Option<T> { ... }
impl<T: FromLua> FromLua for Option<T> { ... }
```

## UserData Trait

The current userdata system uses `Box<dyn Any>` with manual metatable
construction. An mlua-style `UserData` trait would allow declarative
method and field registration:

```text
pub trait UserData {
    fn add_methods(methods: &mut UserDataMethods<Self>);
    fn add_fields(fields: &mut UserDataFields<Self>);
}

struct UserDataMethods<T> { ... }

impl<T> UserDataMethods<T> {
    pub fn add_method<M, A, R>(&mut self, name: &str, method: M)
    where
        M: Fn(&T, &mut Lua, A) -> LuaResult<R>,
        A: FromLuaMulti,
        R: IntoLuaMulti,
    { ... }

    pub fn add_method_mut<M, A, R>(&mut self, name: &str, method: M)
    where
        M: FnMut(&mut T, &mut Lua, A) -> LuaResult<R>,
        A: FromLuaMulti,
        R: IntoLuaMulti,
    { ... }
}
```

Usage:

```text
struct Player { name: String, health: f64 }

impl UserData for Player {
    fn add_methods(methods: &mut UserDataMethods<Self>) {
        methods.add_method("name", |p, _, ()| Ok(p.name.clone()));
        methods.add_method_mut("heal", |p, _, amount: f64| {
            p.health += amount;
            Ok(())
        });
    }
}
```

This depends on tuple multi-value conversions.

## Priority

These enhancements improve the embedding experience but are not
required for Lua 5.1.1 compatibility. They should be implemented
after the PUC-Rio test suite passes (Phase 9e).

Suggested implementation order:

1. Container conversions (`Vec<T>`, `HashMap`) -- standalone
2. Tuple `IntoLuaMulti` / `FromLuaMulti` -- standalone
3. Trait-based resume and protected calls (`Thread::resume<A,R>`,
   `pcall`)
4. UserData trait (depends on 2 and 3)
