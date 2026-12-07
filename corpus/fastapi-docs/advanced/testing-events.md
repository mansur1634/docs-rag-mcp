# Testing Events: lifespan and startup - shutdown

When you need `lifespan` to run in your tests, you can use the `TestClient` with a `with` statement:

You can read more details about the ["Running lifespan in tests in the official Starlette documentation site."](https://starlette.dev/lifespan/#running-lifespan-in-tests)

For the deprecated `startup` and `shutdown` events, you can use the `TestClient` as follows:
