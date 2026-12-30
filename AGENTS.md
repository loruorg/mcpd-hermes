# mcpd for Hermes Agent

- `__init__.py` connects Hermes' hooks. `recorder.py` builds the spans, `privacy.py` takes people and secrets out of
  them, `sender.py` sends them. Everything after the hook runs on the sender's one thread.
- Subscribe only to hooks that observe. Hermes blocks a turn (`turn.before_start`) or a tool (`tool.before_call`)
  when it cannot build the event for one of those.
- mcpd replaces the whole span on each write, so a span keeps all its fields until its last write.
- Never raise into Hermes, never wait in a hook, and keep each store bounded.
- No raw chat id, sender id or sender name in a span.
- Hermes imports come from `hermes_sdk` and its public modules only. The plugin catalogue checks this.
- No dependencies: Hermes would have to rebuild its Python environment to install one.

Release: raise `version` in `plugin.yaml` and `VERSION` in `__init__.py`, push, tag `vX.Y.Z`, then open a pull request
that moves the pin in Hermes' plugin catalogue.
