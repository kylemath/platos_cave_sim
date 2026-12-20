"""Terminal UI and CLI for running Plato's Cave archipelago epistemological experiments."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import time
from typing import List

import numpy as np
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .charts import progress_bar, render_braille_chart, sparkline, stacked_ratio_bar
from .presets import PRESET_DESCRIPTIONS, get_preset
from .simulation import Simulation, TickMetrics
from .world import (
    TERRAIN_BARREN,
    TERRAIN_DEEP_SEA,
    TERRAIN_FERTILE,
    TERRAIN_HIGHLAND,
    TERRAIN_MOUNTAIN,
    TERRAIN_PLAINS,
    TERRAIN_SHALLOWS,
)


ROLE_GLYPHS = {
    "explorer": "E",
    "inventor": "I",
    "theorist": "T",
    "farmer": "F",
    "exploiter": "F",
    "engineer": "G",
    "warrior": "W",
}

EPIST_COLORS = {
    "empiricist": "bright_green",
    "kuhnian": "bright_magenta",
    "dogmatic": "bright_red",
    "exploiter": "bright_yellow",
}

ROLE_BAR_ORDER = [
    ("farmer", "Frm", "green"),
    ("engineer", "Eng", "blue"),
    ("warrior", "War", "red"),
    ("explorer", "Exp", "cyan"),
    ("inventor", "Inv", "yellow"),
    ("theorist", "Thr", "magenta"),
]

EPIST_BAR_ORDER = [
    ("empiricist", "Emp", "bright_green"),
    ("kuhnian", "Kuhn", "bright_magenta"),
    ("dogmatic", "Dogm", "bright_red"),
    ("exploiter", "Prag", "bright_yellow"),
]


def _render_world_grid(sim: Simulation, m: TickMetrics, view_w: int = 60, view_h: int = 23) -> Text:
    """Render a crisp overview of the vast 180x70 world (auto-downsampled to fit terminal cleanly)."""
    w = sim.world.width
    h = sim.world.height
    sx = max(1, int(np.ceil(w / view_w)))
    sy = max(1, int(np.ceil(h / view_h)))
    cols = int(np.ceil(w / sx))
    rows = int(np.ceil(h / sy))

    # Bucket agents into display sectors
    sector_agents: dict[tuple[int, int], list] = {}
    for a in sim.agents:
        sector_agents.setdefault((a.pos[0] // sx, a.pos[1] // sy), []).append(a)

    txt = Text()
    terrain = sim.world.terrain
    explored = sim.world.explored

    for ry in range(rows):
        y0, y1 = ry * sy, min(h, (ry + 1) * sy)
        for rx in range(cols):
            x0, x1 = rx * sx, min(w, (rx + 1) * sx)
            ag_list = sector_agents.get((rx, ry))
            if ag_list:
                lead = ag_list[0]
                color = EPIST_COLORS.get(lead.epistemology_name, "white")
                n_ag = len(ag_list)
                glyph = "+" if n_ag >= 10 else (str(n_ag) if n_ag > 1 else ROLE_GLYPHS.get(lead.role, "@"))
                txt.append(glyph, style=f"bold {color}")
            else:
                patch_t = terrain[y0:y1, x0:x1]
                exp = bool(np.any(explored[y0:y1, x0:x1]))
                # Priority for visually salient geographic features in each 3x3 sector:
                # Alpine peaks > Fertile valleys > Barren desert > Highlands > Plains > Shallows > Deep Sea
                if np.any(patch_t == TERRAIN_MOUNTAIN):
                    txt.append("▲", style="bold white" if exp else "white")
                elif np.any(patch_t == TERRAIN_FERTILE):
                    txt.append(",", style="bold bright_green" if exp else "green")
                elif np.any(patch_t == TERRAIN_HIGHLAND):
                    txt.append("^", style="yellow" if exp else "dim yellow")
                elif np.any(patch_t == TERRAIN_BARREN):
                    txt.append("░", style="yellow" if exp else "dim")
                elif np.any(patch_t == TERRAIN_PLAINS):
                    txt.append(".", style="green" if exp else "dim green")
                elif np.any(patch_t == TERRAIN_SHALLOWS):
                    txt.append("≈", style="cyan" if exp else "dim cyan")
                else:
                    txt.append("~", style="blue" if exp else "dim blue")
        txt.append("\n")

    txt.append(
        f"{w}x{h} ({sim.world.habitable_cell_count:,} land, {sx}x{sy}/ch) | ",
        style="dim",
    )
    txt.append("~", style="blue")
    txt.append("Sea ")
    txt.append("≈", style="cyan")
    txt.append("Shal ")
    txt.append(",", style="bold bright_green")
    txt.append("Val ")
    txt.append(".", style="green")
    txt.append("Pln ")
    txt.append("^", style="yellow")
    txt.append("Hi ")
    txt.append("▲", style="bold white")
    txt.append("Mtn ")
    txt.append("░", style="dim")
    txt.append("Dsrt")
    if m.active_wave_names:
        txt.append("\nWaves: ", style="bold yellow")
        txt.append(", ".join(m.active_wave_names[:3]), style="yellow")
    return txt


def _render_reality_solving_panel(sim: Simulation, m: TickMetrics) -> Panel:
    """Render how close the population is to 'solving' 8D reality across all 4 epistemic tiers."""
    hist = sim.history
    solved_vals = [h.reality_solved_score for h in hist]
    macro_vals = [h.mean_macro_accuracy for h in hist]
    shadow_vals = [h.mean_shadow_accuracy for h in hist]
    other_vals = [h.mean_other_accuracy for h in hist]
    self_vals = [h.mean_self_accuracy for h in hist]

    header = Text()
    header.append("Reality Solved: ", style="bold white")
    header.append_text(progress_bar(m.reality_solved_score, width=22, color="bright_green"))
    header.append(f"  |  Model Tier: ", style="dim")
    header.append(f"{m.mean_model_complexity:.2f}/4", style="bold cyan")
    header.append(f"\nEpoch: ", style="dim")
    header.append(m.cultural_epoch, style="bold yellow")
    header.append(f"  |  Paradigm: ", style="dim")
    header.append(m.dominant_paradigm, style="bold magenta")

    chart = render_braille_chart(
        series=[
            ("L1-Shad", shadow_vals, "cyan"),
            ("L2-Macro", macro_vals, "bright_green"),
            ("Other", other_vals, "yellow"),
            ("Self", self_vals, "magenta"),
            ("SOLVED", solved_vals, "bright_white"),
        ],
        width=42,
        height=6,
        ymin=0.0,
        ymax=1.0,
        y_format="{:.0%}",
    )
    return Panel(
        Group(header, Text(""), chart),
        title="Reality Modeling & Epistemic Convergence (Solving the Cave)",
        border_style="bright_green",
    )


def _render_generations_and_ratios_panel(sim: Simulation, m: TickMetrics) -> Panel:
    """Render population, exploration migration, generations, type ratios & island communities."""
    hist = sim.history
    pops = [float(h.population) for h in hist]
    pop_max = max(float(sim.config.max_agents), max(pops, default=10.0))
    pop_norm = [p / pop_max for p in pops]
    explored_vals = [h.exploration_coverage for h in hist]
    cohesion_vals = [h.mean_local_cohesion for h in hist]
    polar_vals = [min(1.0, h.mean_local_polarization) for h in hist]
    mean_gens = [float(h.mean_generation) for h in hist]
    max_gens = [float(h.max_generation) for h in hist]

    mig_chart = render_braille_chart(
        series=[
            ("Pop%", pop_norm, "bright_cyan"),
            ("Explored", explored_vals, "bright_green"),
            ("Cohesion", cohesion_vals, "yellow"),
            ("LocPol", polar_vals, "bright_red"),
        ],
        width=42,
        height=4,
        ymin=0.0,
        ymax=1.0,
        y_format="{:.0%}",
    )

    gen_max = max(3.0, max(max_gens, default=3.0))
    meta_line = Text()
    meta_line.append(
        f"Pop {m.population} (Cap~{m.carrying_capacity:.0f}, {m.pop_density_per_100_land:.1f}/100L)  ",
        style="bold cyan",
    )
    meta_line.append(f"Gen {m.mean_generation:.1f}(max G{m.max_generation}) ", style="bold yellow")
    meta_line.append(sparkline(mean_gens, width=12, vmin=1.0, vmax=gen_max), style="yellow")
    meta_line.append(f"\nRegions {m.islands_colonized}/{m.total_islands}  ", style="bold green")
    meta_line.append(f"Sea T{m.mean_seafaring_tier:.1f}  ", style="cyan")
    meta_line.append(
        f"Tex/Eng/Wpn {m.mean_textile_tier:.1f}/{m.mean_engineering_tier:.1f}/{m.mean_weapon_tier:.1f}  ",
        style="yellow",
    )
    meta_line.append(f"B/D {m.births_cum}/{m.deaths_cum}", style="dim")
    meta_line.append(
        f"\nF/M {m.female_ratio*100:.0f}/{(1-m.female_ratio)*100:.0f}%  "
        f"Juv/Adt/Eld {m.juvenile_count}/{m.adult_count}/{m.elder_count}  "
        f"Life~{m.mean_lifespan:.0f}  Care {m.maternal_care_cum}",
        style="dim",
    )

    role_hdr = Text("Role Ratios:        ", style="bold white")
    role_bar = stacked_ratio_bar(m.role_counts, ROLE_BAR_ORDER, width=36)

    epist_hdr = Text("Epistemology Ratios:", style="bold white")
    epist_bar = stacked_ratio_bar(m.epistemology_counts, EPIST_BAR_ORDER, width=36)

    # Compact per-island communities breakdown
    isl_line = Text("Islands: ", style="bold white")
    if m.island_summaries:
        for isl_id, info in sorted(m.island_summaries.items()):
            reg_code = str(info.get("regime", ""))
            color = EPIST_COLORS.get(str(info["dominant_epistemology"]), "white")
            isl_line.append(f"#{isl_id}", style="bold")
            isl_line.append(
                f"({info['pop']},{reg_code},{float(info['macro_acc'])*100:.0f}%) ",
                style=color,
            )
    else:
        isl_line.append("At sea", style="cyan")

    return Panel(
        Group(mig_chart, meta_line, role_hdr, role_bar, epist_hdr, epist_bar, isl_line),
        title="Migration, Generations, Type Ratios & Islands",
        border_style="cyan",
    )


def _render_stats_sparklines(sim: Simulation, m: TickMetrics) -> Panel:
    """Render compact trend sparklines for cultural, geographic & epistemic dynamics."""
    hist = sim.history
    tbl = Table(show_header=True, header_style="bold cyan", expand=True, box=None)
    tbl.add_column("Stat", style="bold", width=16)
    tbl.add_column("Trend", width=20)
    tbl.add_column("Now", justify="right", width=9)

    tbl.add_row(
        "Explored Land",
        f"[bright_green]{sparkline([h.exploration_coverage for h in hist], width=18, vmin=0.0, vmax=1.0)}[/bright_green]",
        f"{m.exploration_coverage * 100:4.1f}%",
    )
    tbl.add_row(
        "Local Cohesion",
        f"[bright_green]{sparkline([h.mean_local_cohesion for h in hist], width=18, vmin=0.0, vmax=1.0)}[/bright_green]",
        f"{m.mean_local_cohesion * 100:4.0f}%",
    )
    tbl.add_row(
        "Local Polariz.",
        f"[bright_red]{sparkline([h.mean_local_polarization for h in hist], width=18, vmin=0.0)}[/bright_red]",
        f"{m.mean_local_polarization:.3f}",
    )
    tbl.add_row(
        "Island Diverg.",
        f"[yellow]{sparkline([h.between_island_divergence for h in hist], width=18, vmin=0.0)}[/yellow]",
        f"{m.between_island_divergence:.3f}",
    )
    tbl.add_row(
        "Anomaly Load",
        f"[red]{sparkline([h.mean_anomaly for h in hist], width=18, vmin=0.0)}[/red]",
        f"{m.mean_anomaly:.3f}",
    )
    tbl.add_row(
        "Paradigm Shifts",
        f"[magenta]{sparkline([float(h.paradigm_shifts_cum) for h in hist], width=18, vmin=0.0)}[/magenta]",
        f"{m.paradigm_shifts_cum}",
    )
    tbl.add_row(
        "Epist. Converts",
        f"[bright_magenta]{sparkline([float(h.epistemic_conversions_cum) for h in hist], width=18, vmin=0.0)}[/bright_magenta]",
        f"{m.epistemic_conversions_cum}",
    )
    tbl.add_row(
        "Excl/Geo/Reg",
        f"[red]{sparkline([float(h.cultural_exclusions_cum) for h in hist], width=18, vmin=0.0)}[/red]",
        f"{m.cultural_exclusions_cum}/{m.geological_events_cum}/{m.cultural_regime_shifts_cum}",
    )
    tbl.add_row(
        "Gifts/Thefts",
        f"[bright_green]{sparkline([float(h.gifts_cum) for h in hist], width=18, vmin=0.0)}[/bright_green]",
        f"{m.gifts_cum}/{m.thefts_cum}",
    )
    tbl.add_row(
        "Battles/Conq",
        f"[bright_red]{sparkline([float(h.battles_cum) for h in hist], width=18, vmin=0.0)}[/bright_red]",
        f"{m.battles_cum}/{m.conquests_cum}",
    )
    tbl.add_row(
        "Inventions/Adop",
        f"[cyan]{sparkline([float(h.inventions_cum) for h in hist], width=18, vmin=0.0)}[/cyan]",
        f"{m.inventions_cum}/{m.adoptions_cum}",
    )
    tbl.add_row(
        "Model Complex.",
        f"[blue]{sparkline([h.mean_model_complexity for h in hist], width=18, vmin=1.0, vmax=4.0)}[/blue]",
        f"{m.mean_model_complexity:.2f}",
    )
    return Panel(tbl, title=f"Dynamics & Geographic Stats (Tick {m.tick})", border_style="yellow")


def _render_dashboard(sim: Simulation, m: TickMetrics) -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(name="upper", ratio=5),
        Layout(name="lower", ratio=5),
        Layout(name="events", ratio=2),
    )
    layout["upper"].split_row(
        Layout(
            Panel(
                _render_world_grid(sim, m),
                title=f"Archipelago World Map ({sim.config.reality.name} | {sim.config.origin_mode})",
                border_style="blue",
            ),
            name="world",
            ratio=3,
        ),
        Layout(_render_reality_solving_panel(sim, m), name="solving", ratio=3),
    )
    layout["lower"].split_row(
        Layout(_render_stats_sparklines(sim, m), name="stats", ratio=2),
        Layout(_render_generations_and_ratios_panel(sim, m), name="gen", ratio=3),
    )
    recent = sim.event_log[-4:] if sim.event_log else ["No major epistemic/migration events yet..."]
    layout["events"].update(
        Panel("\n".join(recent), title="Recent Epistemic, Migration & Zeitgeist Events", border_style="dim")
    )
    return layout


def run_comparison_sweep(
    ticks: int, seed: int, console: Console, origin_mode: str = "central", compare_origins: bool = False
) -> None:
    """Run presets headlessly and print a side-by-side comparison table."""
    modes = ["central", "archipelago"] if compare_origins else [origin_mode]
    tbl = Table(
        title=f"Epistemological & Geographic Experiment Comparison ({ticks} ticks, seed={seed})"
    )
    tbl.add_column("Preset", style="bold cyan")
    tbl.add_column("Origin", style="yellow")
    tbl.add_column("Solved %", justify="right", style="bold green")
    tbl.add_column("L2 Macro", justify="right")
    tbl.add_column("Explored", justify="right")
    tbl.add_column("Islands", justify="right")
    tbl.add_column("Polariz", justify="right")
    tbl.add_column("Div(Isl)", justify="right")
    tbl.add_column("Shifts/Conv", justify="right")
    tbl.add_column("Tier", justify="right")

    for name in PRESET_DESCRIPTIONS:
        for mode in modes:
            cfg = get_preset(name, seed=seed, ticks=ticks, origin_mode=mode)
            sim = Simulation(cfg)
            hist = sim.run()
            last = hist[-1]
            tbl.add_row(
                name,
                mode,
                f"{last.reality_solved_score * 100:5.1f}%",
                f"{last.mean_macro_accuracy:.3f}",
                f"{last.exploration_coverage * 100:4.0f}%",
                f"{last.islands_colonized}/{last.total_islands}",
                f"{last.belief_polarization:.3f}",
                f"{last.between_island_divergence:.3f}",
                f"{last.paradigm_shifts_cum}/{last.epistemic_conversions_cum}",
                f"{last.mean_model_complexity:.2f}",
            )
    console.print(tbl)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="platos-cave",
        description="Terminal-based Plato's Cave & Archipelago Computational Epistemology Simulator",
    )
    parser.add_argument(
        "--preset",
        choices=list(PRESET_DESCRIPTIONS.keys()),
        default="pinball_circuit",
        help="Epistemological experiment preset to run.",
    )
    parser.add_argument(
        "--origin",
        choices=["central", "archipelago"],
        default="central",
        help="Evolutionary origin model: single-seed central migration or isolated archipelago communities.",
    )
    parser.add_argument("--ticks", type=int, default=180, help="Number of simulation ticks.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--delay", type=float, default=0.05, help="Seconds per tick in live mode.")
    parser.add_argument("--headless", action="store_true", help="Run without live animation (renders map + final graphs).")
    parser.add_argument("--compare", action="store_true", help="Run & compare all 4 presets.")
    parser.add_argument(
        "--compare-origins",
        action="store_true",
        help="Compare central migration vs isolated archipelago communities across all presets.",
    )
    parser.add_argument(
        "--llm-backend",
        choices=["local-ensemble", "ollama"],
        default="local-ensemble",
        help="Cognitive ensemble backend.",
    )
    parser.add_argument(
        "--no-regional-regimes",
        action="store_true",
        help="Disable per-island institutional regime variation and temporal regime drift.",
    )
    parser.add_argument("--export-json", type=str, default="", help="Optional path to export tick history JSON.")
    args = parser.parse_args(argv)

    console = Console()

    if args.compare or args.compare_origins:
        run_comparison_sweep(
            ticks=args.ticks,
            seed=args.seed,
            console=console,
            origin_mode=args.origin,
            compare_origins=args.compare_origins,
        )
        return

    cfg = get_preset(args.preset, seed=args.seed, ticks=args.ticks, origin_mode=args.origin)
    cfg.llm_backend = args.llm_backend
    if args.no_regional_regimes:
        cfg.culture.enable_regional_regimes = False
        cfg.culture.regime_drift_interval = 0
    sim = Simulation(cfg)

    if args.headless:
        hist = sim.run()
        last = hist[-1]
        console.print(
            Panel(
                _render_world_grid(sim, last),
                title=f"Archipelago World Map ({sim.config.reality.name} | {sim.config.origin_mode})",
                border_style="blue",
            )
        )
        console.print(_render_reality_solving_panel(sim, last))
        console.print(_render_generations_and_ratios_panel(sim, last))
        console.print(_render_stats_sparklines(sim, last))
        if sim.event_log:
            console.print(Panel("\n".join(sim.event_log[-8:]), title="Key Events", border_style="yellow"))
    else:
        with Live(console=console, refresh_per_second=12, screen=False) as live:
            for _ in range(args.ticks):
                m = sim.step()
                live.update(_render_dashboard(sim, m))
                if args.delay > 0:
                    time.sleep(args.delay)

    if args.export_json:
        payload = [asdict(m) for m in sim.history]
        with open(args.export_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        console.print(f"[green]Exported {len(payload)} ticks to {args.export_json}[/green]")


if __name__ == "__main__":
    main()
