"""Create temporary Blackboard events, a lease, and a history report."""

from pathlib import Path
from tempfile import TemporaryDirectory

from orch.history import HistoryReporter
from orch.storage import BlackboardStore, HistoryRecord


def main() -> None:
    with TemporaryDirectory(prefix="orch-example-") as temporary:
        store = BlackboardStore(Path(temporary) / "state.db")

        event_id = store.publish_event(
            agent_id="example-backend",
            provider="demo",
            model="example-model",
            event_type="contract_published",
            contract_key="example.user",
            payload={"summary": "A fictional user record", "schema": {"id": "string"}},
        )
        print(f"Published event {event_id}: {store.get_delta_events(last_seen_id=0)}")

        locked, message = store.acquire_lock("src/example.py", "example-backend", "edit", ttl_seconds=60)
        print(f"Lock acquired={locked}: {message}")
        print("Active locks:", store.list_active_locks())
        print("Lease renewed:", store.renew_lock("src/example.py", "example-backend", ttl_seconds=60))
        store.release_lock("src/example.py", "example-backend")

        store.record_history(
            HistoryRecord(
                session_id="example-session",
                task_id="example-task",
                agent_id="example-backend",
                role="backend",
                provider="demo",
                auth_mode="example",
                requested_model="example-model",
                routed_model="example-model",
                action_type="example_execution",
                summary="Recorded a fictional successful operation",
                files_touched=["src/example.py"],
                status="completed",
            )
        )

        reporter = HistoryReporter(store)
        print("\nSummary by model:", reporter.summarize_by_model())
        print("\nMarkdown export:\n", reporter.export_changelog(fmt="md"))
        print("\nJSON export:\n", reporter.export_changelog(fmt="json"))


if __name__ == "__main__":
    main()
