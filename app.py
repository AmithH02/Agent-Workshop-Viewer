"""
Interactive single-cell RNA viewer for WB_MERFISH whole-brain sagittal dataset.
Allen Brain Cell Atlas (Nature 2023) — 215k cells, 1120 MERFISH genes, mouse brain.
"""

import subprocess
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
from dash import Dash, dcc, html, Input, Output, State, callback_context, no_update
import plotly.graph_objects as go

# ── Load data ──────────────────────────────────────────────────────────────────
H5AD_PATH = subprocess.check_output(
    ["find", "/Users/Amith/Documents", "-name", "8362065d-2a03-4081-8256-058f747f7ac6.h5ad"],
    text=True,
).strip()

print("Loading dataset…")
adata = ad.read_h5ad(H5AD_PATH, backed="r")

# Pull coords and metadata into memory once
umap = adata.obsm["X_umap"].copy()
spatial = adata.obsm["X_spatial_coords"].copy()

meta = adata.obs[
    ["cell_type", "subclass_transfer", "major_brain_region", "ccf_region_name",
     "donor_id", "sex", "development_stage", "cluster_confidence_score"]
].copy()
meta["umap_x"] = umap[:, 0]
meta["umap_y"] = umap[:, 1]
meta["sp_x"] = spatial[:, 0]
meta["sp_y"] = spatial[:, 1]

# Gene lookup: name → column index in adata.X
gene_name_to_idx = {name: i for i, name in enumerate(adata.var["gene_name"])}
GENES = sorted(gene_name_to_idx.keys())

# Category options
CELL_TYPES = sorted(meta["cell_type"].unique())
SUBCLASSES = sorted(meta["subclass_transfer"].unique())
REGIONS = sorted(meta["major_brain_region"].unique())
REGION_OPTIONS = [{"label": r, "value": r} for r in REGIONS]

COLOR_VARS = [
    {"label": "Cell type", "value": "cell_type"},
    {"label": "Subclass", "value": "subclass_transfer"},
    {"label": "Brain region", "value": "major_brain_region"},
    {"label": "CCF region", "value": "ccf_region_name"},
    {"label": "Cluster confidence", "value": "cluster_confidence_score"},
    {"label": "Gene expression", "value": "gene"},
]

# Consistent color palette for categories
_PALETTE = [
    "#e6194b","#3cb44b","#4363d8","#f58231","#911eb4","#42d4f4","#f032e6",
    "#bfef45","#fabed4","#469990","#dcbeff","#9A6324","#fffac8","#800000",
    "#aaffc3","#808000","#ffd8b1","#000075","#a9a9a9","#ffffff","#000000",
]

def get_color_map(values):
    cats = sorted(pd.Series(values).unique())
    return {c: _PALETTE[i % len(_PALETTE)] for i, c in enumerate(cats)}


def fetch_gene_expression(gene_name: str) -> np.ndarray:
    """Return log1p-normalised expression for one gene across all cells."""
    idx = gene_name_to_idx[gene_name]
    # backed dataset: read one column
    col = adata.X[:, idx]
    if sp.issparse(col):
        col = col.toarray().ravel()
    elif hasattr(col, "toarray"):
        col = np.asarray(col).ravel()
    else:
        col = np.asarray(col).ravel()
    return np.log1p(col)


def make_scatter(x, y, color_values, color_label, is_continuous, title, marker_size=3):
    """Build a Scattergl figure."""
    fig = go.Figure()
    if is_continuous:
        fig.add_trace(go.Scattergl(
            x=x, y=y,
            mode="markers",
            marker=dict(
                color=color_values,
                colorscale="Viridis",
                size=marker_size,
                opacity=0.7,
                colorbar=dict(title=color_label, thickness=15, len=0.7),
                showscale=True,
            ),
            text=[f"{color_label}: {v:.3f}" for v in color_values],
            hovertemplate="%{text}<extra></extra>",
        ))
    else:
        cmap = get_color_map(color_values)
        # One trace per category for legend
        df_tmp = pd.DataFrame({"x": x, "y": y, "c": color_values})
        for cat, grp in df_tmp.groupby("c", observed=True):
            fig.add_trace(go.Scattergl(
                x=grp["x"].values, y=grp["y"].values,
                mode="markers",
                name=str(cat),
                marker=dict(color=cmap[cat], size=marker_size, opacity=0.7),
                hovertemplate=f"{color_label}: {cat}<extra></extra>",
            ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        template="plotly_dark",
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        legend=dict(font=dict(size=9), itemsizing="constant",
                    x=1.01, y=0.99, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=40, r=20, t=40, b=40),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=False, zeroline=False, scaleanchor="x" if "Spatial" in title else None),
        uirevision=title,
    )
    return fig


# ── Dash app ───────────────────────────────────────────────────────────────────
app = Dash(__name__, title="Brain Cell Atlas Viewer")

app.layout = html.Div(
    style={"backgroundColor": "#0f0e17", "minHeight": "100vh", "fontFamily": "Inter, sans-serif", "color": "#e8e8e8"},
    children=[
        # Header
        html.Div(
            style={"background": "linear-gradient(135deg,#1a1a2e,#16213e)", "padding": "16px 24px",
                   "borderBottom": "1px solid #2a2a4a", "display": "flex", "alignItems": "center", "gap": "16px"},
            children=[
                html.Div("🧠", style={"fontSize": "32px"}),
                html.Div([
                    html.H1("Whole-Brain MERFISH Viewer", style={"margin": 0, "fontSize": "20px", "fontWeight": 700}),
                    html.P("Allen Brain Cell Atlas · C57BL/6J · 215,278 cells · 1,120 genes · sagittal",
                           style={"margin": 0, "fontSize": "12px", "color": "#8888aa"}),
                ]),
                html.A("Nature 2023 paper", href="https://doi.org/10.1038/s41586-023-06808-9",
                       target="_blank",
                       style={"marginLeft": "auto", "fontSize": "12px", "color": "#7b9cff", "textDecoration": "none"}),
            ],
        ),

        # Main layout
        html.Div(
            style={"display": "flex", "height": "calc(100vh - 72px)"},
            children=[
                # ── Sidebar ────────────────────────────────────────────────
                html.Div(
                    style={"width": "260px", "minWidth": "260px", "background": "#1a1a2e",
                           "padding": "16px", "overflowY": "auto", "borderRight": "1px solid #2a2a4a"},
                    children=[
                        html.H3("Controls", style={"margin": "0 0 12px", "fontSize": "14px", "color": "#aaaacc"}),

                        html.Label("Color by", style={"fontSize": "12px", "color": "#aaaacc"}),
                        dcc.Dropdown(
                            id="color-by",
                            options=COLOR_VARS,
                            value="cell_type",
                            clearable=False,
                            style={"marginBottom": "12px"},
                        ),

                        html.Label("Gene expression", style={"fontSize": "12px", "color": "#aaaacc"}),
                        dcc.Dropdown(
                            id="gene-select",
                            options=[{"label": g, "value": g} for g in GENES],
                            value=None,
                            placeholder="Search gene…",
                            searchable=True,
                            style={"marginBottom": "12px"},
                        ),

                        html.Hr(style={"borderColor": "#2a2a4a", "margin": "12px 0"}),

                        html.Label("Filter: Brain region", style={"fontSize": "12px", "color": "#aaaacc"}),
                        dcc.Checklist(
                            id="region-filter",
                            options=REGION_OPTIONS,
                            value=REGIONS,
                            labelStyle={"display": "block", "fontSize": "11px", "marginBottom": "3px"},
                            inputStyle={"marginRight": "6px"},
                            style={"marginBottom": "12px", "maxHeight": "200px", "overflowY": "auto"},
                        ),

                        html.Hr(style={"borderColor": "#2a2a4a", "margin": "12px 0"}),

                        html.Label("Marker size", style={"fontSize": "12px", "color": "#aaaacc"}),
                        dcc.Slider(id="marker-size", min=1, max=8, step=0.5, value=2.5,
                                   marks={1: "1", 4: "4", 8: "8"},
                                   tooltip={"placement": "bottom"},
                                   ),

                        html.Hr(style={"borderColor": "#2a2a4a", "margin": "12px 0"}),

                        html.Div(id="cell-count-label",
                                 style={"fontSize": "11px", "color": "#8888aa", "textAlign": "center"}),
                    ],
                ),

                # ── Plot area ──────────────────────────────────────────────
                html.Div(
                    style={"flex": 1, "display": "flex", "flexDirection": "column", "overflow": "hidden"},
                    children=[
                        # Two plots side by side
                        html.Div(
                            style={"display": "flex", "flex": 1, "gap": "0", "overflow": "hidden"},
                            children=[
                                dcc.Graph(id="umap-plot", style={"flex": 1, "height": "100%"},
                                          config={"displayModeBar": True, "scrollZoom": True}),
                                dcc.Graph(id="spatial-plot", style={"flex": 1, "height": "100%"},
                                          config={"displayModeBar": True, "scrollZoom": True}),
                            ],
                        ),

                        # Info bar
                        html.Div(
                            id="hover-info",
                            style={"background": "#1a1a2e", "borderTop": "1px solid #2a2a4a",
                                   "padding": "8px 20px", "fontSize": "11px", "color": "#8888aa",
                                   "minHeight": "32px"},
                            children="Hover over a point to see cell details.",
                        ),
                    ],
                ),
            ],
        ),
    ],
)


@app.callback(
    Output("gene-select", "value"),
    Input("color-by", "value"),
    prevent_initial_call=True,
)
def clear_gene_on_metadata_select(color_by):
    if color_by != "gene":
        return None
    return no_update


@app.callback(
    Output("color-by", "value"),
    Input("gene-select", "value"),
    prevent_initial_call=True,
)
def set_gene_mode_on_gene_select(gene):
    if gene:
        return "gene"
    return no_update


@app.callback(
    Output("umap-plot", "figure"),
    Output("spatial-plot", "figure"),
    Output("cell-count-label", "children"),
    Input("color-by", "value"),
    Input("gene-select", "value"),
    Input("region-filter", "value"),
    Input("marker-size", "value"),
)
def update_plots(color_by, gene, selected_regions, marker_size):
    # Filter by region
    mask = meta["major_brain_region"].isin(selected_regions)
    df = meta[mask]
    n_cells = len(df)

    if color_by == "gene" and gene:
        expr_full = fetch_gene_expression(gene)
        color_vals = expr_full[mask.values]
        is_cont = True
        color_label = f"{gene} (log1p)"
    else:
        color_vals = df[color_by].astype(str).values
        is_cont = color_by == "cluster_confidence_score"
        if is_cont:
            color_vals = df[color_by].values.astype(float)
        color_label = color_by.replace("_", " ").title()

    umap_fig = make_scatter(
        df["umap_x"].values, df["umap_y"].values,
        color_vals, color_label, is_cont,
        "UMAP", marker_size=marker_size,
    )
    sp_fig = make_scatter(
        df["sp_x"].values, df["sp_y"].values,
        color_vals, color_label, is_cont,
        "Spatial (tissue)", marker_size=marker_size,
    )

    label = f"{n_cells:,} cells displayed"
    return umap_fig, sp_fig, label


@app.callback(
    Output("hover-info", "children"),
    Input("umap-plot", "hoverData"),
    Input("spatial-plot", "hoverData"),
    State("region-filter", "value"),
)
def show_hover_info(umap_hover, sp_hover):
    ctx = callback_context
    if not ctx.triggered:
        return "Hover over a point to see cell details."
    triggered_id = ctx.triggered[0]["prop_id"].split(".")[0]
    hover = umap_hover if triggered_id == "umap-plot" else sp_hover
    if not hover or not hover.get("points"):
        return "Hover over a point to see cell details."
    pt = hover["points"][0]
    text = pt.get("text", "")
    return f"Point index: {pt.get('pointIndex', '?')} | Curve: {pt.get('curveNumber', '?')} | {text}"


if __name__ == "__main__":
    print(f"\n✓ Dataset loaded: {adata.shape[0]:,} cells × {adata.shape[1]:,} genes")
    print("  Starting viewer at http://127.0.0.1:8050")
    app.run(debug=False, port=8050)
