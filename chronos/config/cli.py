"""Typer CLI commands for Chronos configuration management."""

from __future__ import annotations

import sys
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from chronos.config.manager import ConfigManager, mask_api_key
from chronos.config.models import (
    DEFAULT_MODELS,
    RECOMMENDED_MODELS,
    SUPPORTED_PROVIDERS,
)

console = Console()
config_app = typer.Typer(
    name="config",
    help="Manage Chronos configuration and credentials.",
    invoke_without_command=True,
    rich_markup_mode="markdown",
)



def _is_interactive() -> bool:
    """Check if the current session can accept interactive prompt input."""
    if sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
        return True
    if hasattr(sys.stdin, "buffer") and hasattr(sys.stdin.buffer, "getvalue"):
        try:
            return bool(sys.stdin.buffer.getvalue())
        except Exception:
            pass
    if hasattr(sys.stdin, "getvalue"):
        try:
            return bool(sys.stdin.getvalue())
        except Exception:
            pass
    return False


def _get_symbols(encoding: str | Console | None = None) -> tuple[str, str]:
    """Return encoding-safe (bullet, checkmark) symbols for the active console.

    Returns:
        tuple[str, str]: ("●", "[bold green]✓[/bold green]") on UTF-8 consoles;
                         ("*", "[bold green][OK][/bold green]") on legacy (CP1252, ASCII) consoles.
    """
    if isinstance(encoding, str):
        enc = encoding
    elif hasattr(encoding, "encoding") and encoding.encoding:
        enc = encoding.encoding
    else:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "●✓".encode(enc)
        return ("●", "[bold green]✓[/bold green]")
    except (UnicodeEncodeError, LookupError, AttributeError):
        return ("*", "[bold green][OK][/bold green]")


def _show_config(json_output: bool = False) -> None:
    """Render the configuration overview in human-readable or JSON format."""
    mgr = ConfigManager()
    cfg = mgr.get_resolved_config()

    if json_output:
        out: dict[str, Any] = {
            "active_provider": cfg.active_provider,
            "active_model": cfg.active_model,
            "active_api_key": mask_api_key(cfg.active_api_key),
            "providers": {
                p: {
                    "model": s.model,
                    "api_key": mask_api_key(s.api_key),
                    "origin": cfg.source_origins.get(f"providers.{p}.api_key", "default"),
                }
                for p, s in cfg.providers.items()
            },
            "telemetry": cfg.telemetry.model_dump(),
            "paths": {
                "global": str(cfg.global_config_path),
                "global_exists": cfg.global_config_path.exists(),
                "local": str(cfg.local_config_path) if cfg.local_config_path else None,
                "local_exists": cfg.local_config_path.exists()
                if cfg.local_config_path
                else False,
            },
            "source_origins": cfg.source_origins,
        }
        console.print_json(data=out)
        return

    g_exists = cfg.global_config_path.exists()
    g_status = "[green]exists[/green]" if g_exists else "[yellow]not found[/yellow]"
    l_str = f"{cfg.local_config_path}" if cfg.local_config_path else "(no local repo detected)"
    l_exists = cfg.local_config_path.exists() if cfg.local_config_path else False
    l_status = "[green]exists[/green]" if l_exists else "[dim]not found[/dim]"

    overview_lines = [
        f"Active Provider: [bold cyan]{cfg.active_provider}[/bold cyan] [dim](origin: {cfg.source_origins.get('active_provider', 'default')})[/dim]",
        f"Active Model:    [bold cyan]{cfg.active_model}[/bold cyan] [dim](origin: {cfg.source_origins.get('active_model', 'default')})[/dim]",
        f"Global Config:   {cfg.global_config_path} ({g_status})",
        f"Local Config:    {l_str} ({l_status})",
    ]
    console.print(
        Panel("\n".join(overview_lines), title="Chronos Configuration", border_style="cyan")
    )

    table = Table(title="Configured Providers", border_style="cyan")
    table.add_column("Provider", style="bold")
    table.add_column("Active Model")
    table.add_column("API Key (Masked)")
    table.add_column("Origin / Status")
    bullet_symbol, _ = _get_symbols()
    for p in SUPPORTED_PROVIDERS:
        is_active = p == cfg.active_provider
        bullet = bullet_symbol if is_active else " "
        name_label = f"[green]{bullet} {p}[/green]" if is_active else f"  {p}"
        prov_settings = cfg.providers.get(p)
        model = prov_settings.model if prov_settings else DEFAULT_MODELS.get(p, "-")
        key_str = (
            mask_api_key(prov_settings.api_key)
            if prov_settings and prov_settings.api_key
            else "(not set)"
        )
        if p == "mock":
            key_str = "N/A (offline)"
        origin = cfg.source_origins.get(f"providers.{p}.api_key", "default")
        table.add_row(name_label, model, key_str, origin)
    console.print(table)


@config_app.callback(invoke_without_command=True)
def config_main(
    ctx: typer.Context,
    json_output: bool = typer.Option(
        False, "--json", help="Output configuration as JSON"
    ),
) -> None:
    """View or manage Chronos configuration and credentials."""
    if ctx.invoked_subcommand is None:
        _show_config(json_output=json_output)


@config_app.command("show")
def show_cmd(
    json_output: bool = typer.Option(
        False, "--json", help="Output configuration as JSON"
    ),
) -> None:
    """Display current configuration overview."""
    _show_config(json_output=json_output)


@config_app.command("provider")
def provider_cmd(
    name: str | None = typer.Argument(
        None,
        help="Provider name: gemini, groq, openai, mock",
        show_default=False,
    ),
    is_local: bool = typer.Option(
        False, "--local", help="Save to local repository configuration"
    ),
) -> None:
    """Set the active LLM provider (scriptable or interactive menu)."""
    scope = "local" if is_local else "global"
    mgr = ConfigManager()
    cfg = mgr.get_resolved_config()

    if name is None:
        if not _is_interactive():
            console.print(
                f"Active provider: [bold cyan]{cfg.active_provider}[/bold cyan] "
                f"[dim](origin: {cfg.source_origins.get('active_provider', 'default')})[/dim]"
            )
            return

        console.print("\n[bold cyan]Select an LLM Provider:[/bold cyan]")
        display_names = {
            "gemini": "Gemini",
            "groq": "Groq",
            "openai": "OpenAI",
            "mock": "Mock",
        }
        for idx, p in enumerate(SUPPORTED_PROVIDERS, start=1):
            disp = display_names.get(p, p.capitalize())
            prov_settings = cfg.providers.get(p)
            has_key = bool(prov_settings and prov_settings.api_key) or p == "mock"
            key_label = "[green]key set[/green]" if has_key else "[dim]no key[/dim]"
            active_label = (
                " [bold cyan](current)[/bold cyan]" if p == cfg.active_provider else ""
            )
            console.print(f"  [bold]{idx})[/bold] [cyan]{disp:7}[/cyan] ({key_label}){active_label}")

        default_idx = (
            str(SUPPORTED_PROVIDERS.index(cfg.active_provider) + 1)
            if cfg.active_provider in SUPPORTED_PROVIDERS
            else "1"
        )
        choice = typer.prompt("Select provider number or name", default=default_idx).strip()
        if choice.isdigit() and 1 <= int(choice) <= len(SUPPORTED_PROVIDERS):
            name = SUPPORTED_PROVIDERS[int(choice) - 1]
        else:
            name = choice.lower().strip()

    name = name.lower().strip()
    if name not in SUPPORTED_PROVIDERS:
        raise typer.BadParameter(
            f"Unsupported provider '{name}'. Must be one of: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    mgr.set_active_provider(name, scope=scope)
    _, checkmark = _get_symbols()
    console.print(
        f"{checkmark} Active provider set to '[bold cyan]{name}[/bold cyan]' ({scope} scope)."
    )
    # Helpful tip if provider has no API key configured
    prov_conf = cfg.providers.get(name)
    if name != "mock" and not (prov_conf and prov_conf.api_key):
        console.print(
            f"[dim]Tip: Set your API key with 'chronos config set api_key.{name} <KEY>'[/dim]"
        )


@config_app.command("model")
def model_cmd(
    name: str | None = typer.Argument(
        None,
        help="Model name (e.g., gemini-1.5-pro, llama-3.3-70b-versatile)",
        show_default=False,
    ),
    provider: str | None = typer.Option(
        None, "--provider", "-p", help="Target provider (defaults to active provider)"
    ),
    is_local: bool = typer.Option(
        False, "--local", help="Save to local repository configuration"
    ),
) -> None:
    """Set the active model for a provider (scriptable or interactive menu)."""
    scope = "local" if is_local else "global"
    mgr = ConfigManager()
    resolved = mgr.get_resolved_config()
    target_provider = (provider or resolved.active_provider).lower().strip()
    if target_provider not in SUPPORTED_PROVIDERS:
        raise typer.BadParameter(
            f"Unsupported provider '{target_provider}'. Must be one of: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    cur_model = (
        resolved.providers[target_provider].model
        if target_provider in resolved.providers
        else DEFAULT_MODELS.get(target_provider, "-")
    )

    if name is None:
        if not _is_interactive():
            console.print(
                f"Active model for [bold cyan]{target_provider}[/bold cyan]: [bold green]{cur_model}[/bold green]"
            )
            return

        recs = RECOMMENDED_MODELS.get(target_provider, [])
        console.print(
            f"\n[bold cyan]Select a model for {target_provider.capitalize()}:[/bold cyan]"
        )
        for idx, m in enumerate(recs, start=1):
            cur_tag = " [bold cyan](current)[/bold cyan]" if m == cur_model else ""
            console.print(f"  [bold]{idx})[/bold] [cyan]{m}[/cyan]{cur_tag}")
        custom_idx = len(recs) + 1
        console.print(f"  [bold]{custom_idx})[/bold] [dim]Custom model...[/dim]")

        default_idx = str(recs.index(cur_model) + 1) if cur_model in recs else "1"
        choice = typer.prompt(
            "Select model number or type name", default=default_idx
        ).strip()

        try:
            c_int = int(choice)
        except ValueError:
            name = choice.strip()
        else:
            if 1 <= c_int <= len(recs):
                name = recs[c_int - 1]
            elif c_int == custom_idx:
                name = typer.prompt("Enter custom model name").strip()
            else:
                raise typer.BadParameter(
                    f"Invalid selection '{choice}'. Must be between 1 and {custom_idx}."
                )

    name = name.strip()
    if not name:
        raise typer.BadParameter("Model name cannot be empty.")

    mgr.set_model(target_provider, name, scope=scope)
    _, checkmark = _get_symbols()
    console.print(
        f"{checkmark} Model for '[bold cyan]{target_provider}[/bold cyan]' set to '[bold cyan]{name}[/bold cyan]' ({scope} scope)."
    )


@config_app.command("set")
def set_cmd(
    key: str = typer.Argument(
        ..., help="Configuration key (e.g., provider, api_key.gemini, model.groq)"
    ),
    value: str = typer.Argument(..., help="Value to set"),
    is_local: bool = typer.Option(
        False, "--local", help="Save to local repository configuration"
    ),
) -> None:
    """Set a configuration key to a specific value."""
    scope = "local" if is_local else "global"
    mgr = ConfigManager()
    try:
        mgr.set_key(key, value, scope=scope)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    display_val = mask_api_key(value) if "key" in key.lower() else value
    _, checkmark = _get_symbols()
    console.print(
        f"{checkmark} Configuration updated: [cyan]{key}[/cyan] = [green]{display_val}[/green] ({scope} scope)."
    )


@config_app.command("get")
def get_cmd(
    key: str = typer.Argument(
        ..., help="Configuration key (e.g., provider, api_key.gemini, model.groq)"
    ),
    reveal: bool = typer.Option(
        False, "--reveal", "--unmask", help="Reveal unmasked API key"
    ),
) -> None:
    """Get the effective resolved value for a configuration key (masked by default)."""
    mgr = ConfigManager()
    try:
        val, _origin = mgr.get_key(key)
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if val is None:
        console.print("(not set)")
        return

    if "key" in key.lower():
        out_val = str(val) if reveal else mask_api_key(str(val))
    else:
        out_val = str(val)
    console.print(out_val)


@config_app.command("unset")
def unset_cmd(
    key: str = typer.Argument(..., help="Configuration key to unset"),
    is_local: bool = typer.Option(
        False, "--local", help="Remove from local repository configuration"
    ),
) -> None:
    """Unset a configuration key from the target scope."""
    scope = "local" if is_local else "global"
    mgr = ConfigManager()
    try:
        mgr.unset_key(key, scope=scope)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    _, checkmark = _get_symbols()
    console.print(f"{checkmark} Unset '[cyan]{key}[/cyan]' ({scope} scope).")


@config_app.command("path")
def path_cmd() -> None:
    """Show global and local configuration file paths and existence status."""
    mgr = ConfigManager()
    g_path = mgr.global_config_path
    g_exists = g_path.exists()
    l_path = mgr.local_config_path
    l_exists = l_path.exists() if l_path else False

    console.print("[bold]Configuration Paths:[/bold]")
    g_state = "[green]exists[/green]" if g_exists else "[dim]not found[/dim]"
    console.print(f"  Global: {g_path} ({g_state})")
    if l_path:
        l_state = "[green]exists[/green]" if l_exists else "[dim]not found[/dim]"
        console.print(f"  Local:  {l_path} ({l_state})")
    else:
        console.print("  Local:  (no repository detected)")
