# Shared multi-turn fixtures

These JSON files are copied verbatim from Kibana's `@kbn/evals-runner` package
(`x-pack/platform/packages/shared/kbn-evals-runner/fixtures/multi_turn/`). Both clients run
them, so a transcript is graded and named the same way whichever client ran it.

Do not edit them here. Change them in Kibana first, then copy them over unchanged, so the two
copies stay in sync. `tests/multi_turn/test_shared_fixtures.py` runs every case the same way
as Kibana's `shared_fixtures.test.ts`.
