"""Generate charts from recorded experiment metrics."""

from pathlib import Path

import matplotlib.pyplot as plt
from pawn_passant.config.settings import get_settings
from pawn_passant.training.metrics import MetricsTracker


def generate_chart(
    records: list[dict],
    field: str,
    title: str,
    output_path: Path,
    ylabel: str = "",
) -> bool:
    values = [float(r[field]) for r in records if r.get(field) is not None]
    if not values:
        return False

    iterations = [
        r.get("iteration", i + 1) for i, r in enumerate(records) if r.get(field) is not None
    ]

    plt.figure(figsize=(8, 5))
    plt.plot(iterations, values, marker="o")
    plt.title(title)
    plt.xlabel("Iteration")
    plt.ylabel(ylabel or field)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return True


def main() -> None:
    settings = get_settings()
    tracker = MetricsTracker(settings.metrics_dir)
    records = tracker.load_all()

    if not records:
        print("No metrics found. Run a training cycle first.")
        return

    charts_dir = settings.metrics_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    chart_specs = [
        ("total_loss", "Total Training Loss", "total_loss.png", "Loss"),
        ("policy_loss", "Policy Loss", "policy_loss.png", "Loss"),
        ("value_loss", "Value Loss", "value_loss.png", "Loss"),
        ("candidate_score_rate", "Candidate Score Rate", "score_rate.png", "Score Rate"),
        ("candidate_promoted", "Promotion History", "promotions.png", "Promoted (1/0)"),
        ("average_game_length", "Average Game Length", "game_length.png", "Plies"),
        ("draws", "Draw Rate (per cycle)", "draw_rate.png", "Draws"),
        ("checkmate_count", "Checkmate Rate", "checkmate_rate.png", "Checkmates"),
        ("replay_buffer_size", "Replay Buffer Growth", "buffer_size.png", "Size"),
    ]

    generated = 0
    for field, title, filename, ylabel in chart_specs:
        if generate_chart(records, field, title, charts_dir / filename, ylabel):
            generated += 1
            print(f"Generated: {charts_dir / filename}")

    print(f"Generated {generated} chart(s) in {charts_dir}")


if __name__ == "__main__":
    main()
