"""Inspect project configuration and the locally available provider setup."""

from pathlib import Path

from orch.config import detect_environment, load_config


def main() -> None:
    config = load_config(Path.cwd())
    environment = detect_environment()

    print("Provider availability (credentials are never printed):")
    for provider, state in environment.items():
        print(
            f"- {provider}: cli_installed={state['cli_installed']}, "
            f"cli_logged_in={state['cli_logged_in']}, api_key_set={state['api_key_set']}"
        )

    print("\nConfigured roles:")
    for role, target in config.routing_policy.roles.items():
        provider = config.resolve_provider(target.provider)
        model = config.resolve_model(provider, target.tier, target.model_override)
        print(f"- {role}: provider={provider}, tier={target.tier}, model={model}")

    # These methods change only this in-memory configuration object.
    example_role = config.hot_swap_role("example-role", provider="openrouter", model="example/model")
    config.pin_all("openrouter", "example/model")
    print(f"\nIn-memory routing example: {example_role.provider}/{example_role.model_override}")
    print(f"Pinned provider for this process: {config.resolve_provider('claude')}")


if __name__ == "__main__":
    main()
