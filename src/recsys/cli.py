# src/recsys/cli.py
from __future__ import annotations
import json, os
from dataclasses import dataclass, asdict
from typing import Optional, List
import pandas as pd
import typer

# make sure local imports work even when run as module
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest, post_vector

app = typer.Typer(add_completion=False)

@dataclass
class Scaling:
    likes_p95: float
    shares_p95: float
    age_p95: float

@dataclass
class Rules:
    viral_alone: bool = True  # stored for transparency (logic lives in fuzzy_core)

@dataclass
class Weights:
    interest: float = 0.6
    cosine: float = 0.4

@dataclass
class ModelArtifact:
    version: str
    scaling: Scaling
    rules: Rules
    weights: Weights
    cohorts: List[str]

    @staticmethod
    def load(path: str) -> "ModelArtifact":
        with open(path, "r") as f:
            j = json.load(f)
        return ModelArtifact(
            version=j["version"],
            scaling=Scaling(**j["scaling"]),
            rules=Rules(**j["rules"]),
            weights=Weights(**j["weights"]),
            cohorts=j.get("cohorts", []),
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                {
                    "version": self.version,
                    "scaling": asdict(self.scaling),
                    "rules": asdict(self.rules),
                    "weights": asdict(self.weights),
                    "cohorts": self.cohorts,
                },
                f,
                indent=2,
            )

def _read_config_yaml(path: Optional[str]) -> dict:
    if not path:
        return {}
    try:
        import yaml  # optional
    except ImportError:
        raise SystemExit("Install pyyaml to use --config (pip install pyyaml)")
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}

@app.command()
def fit(
    csv: str = typer.Option(..., help="Training CSV to compute p95 scalers"),
    timestamp_col: str = typer.Option("timestamp"),
    likes_col: str = typer.Option("likes_count"),
    shares_col: str = typer.Option("shares_count"),
    cohorts: List[str] = typer.Option([], help="Cohort columns (stored in artifact metadata)"),
    percentile: float = typer.Option(0.95, help="Percentile for scaling"),
    out: str = typer.Option("artifacts/fuzzy_model.json"),
    config: Optional[str] = typer.Option(None, help="Optional YAML to set rule toggles/weights"),
):
    """Compute dataset percentiles and save a reusable fuzzy model artifact."""
    df = pd.read_csv(csv)
    if timestamp_col not in df.columns:
        raise SystemExit(f"Missing timestamp column: {timestamp_col}")
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    df = df.dropna(subset=[timestamp_col])
    if df.empty:
        raise SystemExit("No valid timestamps after parsing.")

    # global p95s (simple and robust). Cohort-aware scaling can be added later if needed.
    likes_p = float(df[likes_col].quantile(percentile)) if likes_col in df.columns else 2000.0
    shares_p = float(df[shares_col].quantile(percentile)) if shares_col in df.columns else 2000.0
    age_hours = (df[timestamp_col].max() - df[timestamp_col]).dt.total_seconds() / 3600.0
    age_p = float(age_hours.quantile(percentile))

    # defaults, can be overridden by config
    rules = Rules(viral_alone=True)
    weights = Weights(interest=0.6, cosine=0.4)

    cfg = _read_config_yaml(config)
    if cfg:
        r = cfg.get("rules", {})
        rules.viral_alone = bool(r.get("viral_alone", rules.viral_alone))
        w = cfg.get("rules", {}).get("weights", {})
        weights.interest = float(w.get("interest", weights.interest))
        weights.cosine = float(w.get("cosine", weights.cosine))

    art = ModelArtifact(
        version="b1.0.0",
        scaling=Scaling(likes_p95=likes_p, shares_p95=shares_p, age_p95=age_p),
        rules=rules,
        weights=weights,
        cohorts=list(cohorts),
    )
    art.save(out)
    typer.echo(f"[fit] Saved artifact → {out}")
    typer.echo(
        f"[fit] p95 likes={likes_p:.1f}  shares={shares_p:.1f}  age_hours={age_p:.1f}  cohorts={cohorts}"
    )

@app.command()
def score(
    csv: str = typer.Option(..., help="CSV to score"),
    artifacts: str = typer.Option("artifacts/fuzzy_model.json"),
    post_id_col: str = typer.Option("post_id"),
    timestamp_col: str = typer.Option("timestamp"),
    likes_col: str = typer.Option("likes_count"),
    shares_col: str = typer.Option("shares_count"),
    out: Optional[str] = typer.Option("scored_posts.csv", help="Output CSV with interest & vector"),
    topk: int = typer.Option(0, help="If >0, also print Top-K by interest to stdout"),
):
    """Score posts with saved artifact (reproducible scaling)."""
    art = ModelArtifact.load(artifacts)
    df = pd.read_csv(csv)
    if timestamp_col not in df.columns or post_id_col not in df.columns:
        raise SystemExit(f"CSV must have columns: {post_id_col}, {timestamp_col}")
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    df = df.dropna(subset=[timestamp_col])
    if df.empty:
        raise SystemExit("No valid timestamps after parsing.")

    max_ts = df[timestamp_col].max()
    df["_age_hours"] = (max_ts - df[timestamp_col]).dt.total_seconds() / 3600.0

    rows = []
    for _, r in df.iterrows():
        raw = {
            "dwell_s": 0.0,
            "likes": float(r.get(likes_col, 0) or 0.0),
            "shares": float(r.get(shares_col, 0) or 0.0),
            "age_hours": float(r["_age_hours"]),
            "session_depth": 1.0,
        }
        z = normalize(
            raw,
            max_likes=art.scaling.likes_p95 or 1.0,
            max_shares=art.scaling.shares_p95 or 1.0,
            max_age_hours=art.scaling.age_p95 or 72.0,
        )
        F = fuzzify(z)
        interest = infer_interest(F)
        pv = post_vector(F, interest)
        rows.append(
            {
                post_id_col: r[post_id_col],
                "interest": round(interest, 6),
                "vector": [round(x, 6) for x in pv],
                "likes": int(r.get(likes_col, 0) or 0),
                "shares": int(r.get(shares_col, 0) or 0),
                "age_hours": round(raw["age_hours"], 2),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values("interest", ascending=False).reset_index(drop=True)

    if out:
        out_path = out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        out_df.to_csv(out_path, index=False)
        typer.echo(f"[score] Wrote {len(out_df)} rows → {out_path}")

    if topk and topk > 0:
        typer.echo(out_df[[post_id_col, "interest"]].head(topk).to_string(index=False))

def main():
    app()

if __name__ == "__main__":
    main()
