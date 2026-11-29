# Future API Enhancements

Planned additions to the scoped embedding API. They are not yet
implemented. See [api.md](api.md) for the current API.

Typed calls, tuple conversions, `Option<T>`, closures as functions and
typed arguments already exist. A failed `Function::call` returns `Err`,
which makes it a protected call.

## Coroutines

`Thread` handles expose only `status`. Creating and resuming threads
from Rust goes through `coroutine.create`/`coroutine.resume` as Lua
functions (see `examples/advanced_embedding.rs`). Direct methods
would avoid the global lookups:

```text
impl<'s> Scope<'s> {
    pub fn create_thread(&mut self, f: Function<'_>) -> Thread<'s>;
}

impl Thread<'_> {
    pub fn resume<'x, A: IntoValues<'x>, R: FromValues<'x>>(
        self, cx: &mut Scope<'x>, args: A,
    ) -> LuaResult<R>;
}
```

## Container Conversions

| Rust type | Lua type | Notes |
|---|---|---|
| `Vec<T>` | sequence table | keys `1..=n` |
| `HashMap<K, V>` | table | keys and values convert both ways |

## UserData Trait

Userdata currently holds any `T: Any`, with the metatable built by
hand (see `examples/advanced_embedding.rs`). An mlua-style trait would
register methods declaratively and cache the metatable in the
registry:

```text
pub trait UserData: Any {
    fn add_methods(methods: &mut UserDataMethods<Self>);
}

impl<T> UserDataMethods<T> {
    pub fn add_method<A, R>(
        &mut self, name: &str,
        f: impl for<'s> Fn(&mut Scope<'s>, &T, A) -> LuaResult<R>,
    ) where A: for<'s> FromArgs<'s>, R: for<'s> IntoValues<'s>;
}
```

## Suggested Order

1. Coroutine methods on `Scope` and `Thread`.
2. Container conversions.
3. `UserData` trait.
