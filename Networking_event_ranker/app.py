import base64
import io
import math
import pandas as pd
from dateutil import parser as dtparser
from zoneinfo import ZoneInfo

from dash import Dash, dcc, html, dash_table, Input, Output, State, no_update, ctx
from dash.dcc import send_data_frame

from pypdf import PdfReader

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from dash import Dash, dcc, html, dash_table, Input, Output, State, no_update

TZ = ZoneInfo("America/New_York")

# Approx home coords for ZIP 10528 (Harrison, NY)
HOME_LATLON_10528 = (40.9670, -73.7120)

# Minimal city centroid map (extend freely)
CITY_COORDS = {
    ("Boston", "MA"): (42.3601, -71.0589),
    ("Cambridge", "MA"): (42.3736, -71.1097),
    ("Somerville", "MA"): (42.3876, -71.0995),
    ("Waltham", "MA"): (42.3765, -71.2356),
    ("New York", "NY"): (40.7128, -74.0060),
    ("Harrison", "NY"): (40.9690, -73.7123),
    ("White Plains", "NY"): (41.0330, -73.7629),
}

def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.7613
    p = math.pi / 180.0
    dlat = (lat2 - lat1) * p
    dlon = (lon2 - lon1) * p
    a = (math.sin(dlat/2)**2
         + math.cos(lat1*p) * math.cos(lat2*p) * (math.sin(dlon/2)**2))
    return 2 * r * math.asin(math.sqrt(a))

def parse_bool(x):
    if pd.isna(x):
        return False
    s = str(x).strip().lower()
    return s in {"true", "t", "1", "yes", "y", "online"}

def parse_dt_to_local(s):
    if pd.isna(s) or str(s).strip() == "":
        return None
    dt = dtparser.parse(str(s))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ)
    else:
        dt = dt.astimezone(TZ)
    return dt

def compute_distance_miles(row, home_latlon):
    if bool(row.get("is_online", False)):
        return 0.0
    city = row.get("city")
    state = row.get("state")
    if not city or not state:
        return None
    key = (str(city).strip(), str(state).strip())
    if key not in CITY_COORDS:
        return None
    lat2, lon2 = CITY_COORDS[key]
    lat1, lon1 = home_latlon
    return round(haversine_miles(lat1, lon1, lat2, lon2), 1)

def build_fit_scores(df, resume_text):
    # Combine event fields into one document per row
    docs = (
        df["title"].fillna("").astype(str) + "\n" +
        df.get("description", pd.Series([""]*len(df))).fillna("").astype(str) + "\n" +
        df.get("focus_tags", pd.Series([""]*len(df))).fillna("").astype(str) + "\n" +
        df.get("host_org", pd.Series([""]*len(df))).fillna("").astype(str) + "\n" +
        df.get("companies_attending", pd.Series([""]*len(df))).fillna("").astype(str) + "\n" +
        df.get("event_type", pd.Series([""]*len(df))).fillna("").astype(str)
    ).tolist()

    vectorizer = TfidfVectorizer(stop_words="english", max_features=8000)
    X = vectorizer.fit_transform([resume_text] + docs)
    resume_vec = X[0]
    doc_vecs = X[1:]
    sims = cosine_similarity(doc_vecs, resume_vec).reshape(-1)
    fit = (sims * 100.0).round(1)
    return fit

def signal_score_row(row, target_companies):
    text = " ".join([
        str(row.get("title","")),
        str(row.get("description","")),
        str(row.get("event_type","")),
        str(row.get("host_org","")),
        str(row.get("companies_attending","")),
    ]).lower()

    score = 0
    for kw in ["network", "mixer", "career", "hiring", "recruit", "meet recruiters",
               "roundtable", "speed networking", "career fair", "job fair", "industry night"]:
        if kw in text:
            score += 12
    score = min(score, 60)

    if target_companies:
        hits = 0
        for c in target_companies:
            if c and c.lower() in text:
                hits += 1
        score += min(40, hits * 15)

    return float(min(100, score))
def career_impact_heuristic(row):
    text = " ".join([
        str(row.get("title","")),
        str(row.get("description","")),
        str(row.get("event_type","")),
        str(row.get("host_org","")),
        str(row.get("companies_attending","")),
    ]).lower()

    score = 0

    # VERY high-signal “don’t drive to Boston for nothing” indicators
    if any(k in text for k in [
        "recruiter", "recruiters", "talent acquisition", "hiring manager",
        "on-site interviews", "interviews"
    ]):
        score += 70

    if any(k in text for k in [
        "1:1", "one-on-one", "office hours", "meet the team"
    ]):
        score += 55

    if any(k in text for k in [
        "career fair", "job fair", "speed networking"
    ]):
        score += 60

    # Medium signal boosters
    if any(k in text for k in ["roundtable", "small group", "breakout room", "facilitated networking"]):
        score += 20

    # Company names matter
    comps = str(row.get("companies_attending","") or "").strip()
    if comps:
        score += 15

    return float(min(100, score))


def logistics_score(distance_miles, is_online, max_reasonable=250.0):
    if is_online:
        return 85.0
    if distance_miles is None:
        return 40.0
    x = max(0.0, min(max_reasonable, float(distance_miles)))
    return round(100.0 - (90.0 * (x / max_reasonable)), 1)

def normalize_weights(wf, wl, ws):
    total = (wf or 0) + (wl or 0) + (ws or 0)
    if total <= 0:
        return 0.5, 0.3, 0.2
    return wf/total, wl/total, ws/total

def standardize_df(df):
    """
    Make sure expected columns exist and normalize types.
    Works with either your clean schema or messy-but-close schema.
    """
    df = df.copy()

    # Required-ish columns
    for col in ["id", "title", "start_datetime", "is_online", "city", "state", "description", "url"]:
        if col not in df.columns:
            df[col] = None

    # Optional columns
    for col in ["end_datetime", "venue_name", "host_org", "event_type", "focus_tags", "companies_attending", "cost_usd"]:
        if col not in df.columns:
            df[col] = None

    df["is_online"] = df["is_online"].apply(parse_bool)
    df["cost_usd"] = pd.to_numeric(df["cost_usd"], errors="coerce").fillna(0).astype(int)

    return df

def rank_events(
    df,
    resume_text,
    weights,
    target_companies,
    max_miles,
    far_miles=140.0,
    gate_min_impact=70.0,
):

    df = standardize_df(df)

    df["start_dt"] = df["start_datetime"].apply(parse_dt_to_local)
    df["distance_miles"] = df.apply(lambda r: compute_distance_miles(r, HOME_LATLON_10528), axis=1)

    df["fit_score"] = build_fit_scores(df, resume_text or "")
    df["signal_score"] = df.apply(lambda r: signal_score_row(r, target_companies), axis=1)
    df["logistics_score"] = df.apply(
        lambda r: logistics_score(r["distance_miles"], bool(r.get("is_online", False)), max_reasonable=max_miles),
        axis=1
    )
    df["career_impact"] = df.apply(career_impact_heuristic, axis=1)
    wf, wl, ws = weights
    # Example weights for B
    df["final_score"] = (0.35*df["fit_score"] + 0.15*df["logistics_score"] + 0.50*df["career_impact"]).round(1)
    # ---------------- FAR TRIP GATE (B RULE) ----------------
    
    
    mask_far = df["distance_miles"].notna() & (df["distance_miles"] >= far_miles)
    mask_fail = mask_far & (df["career_impact"] < gate_min_impact)

    df.loc[mask_fail, "final_score"] = (
    df.loc[mask_fail, "final_score"] * 0.35
    ).round(1)

    df["start_local"] = df["start_dt"].apply(lambda d: d.strftime("%Y-%m-%d %I:%M %p") if d else "")
    df["where"] = df.apply(
    lambda r: "Online"
    if bool(r.get("is_online", False))
    else f'{r.get("city","")}, {r.get("state","")}',
    axis=1
)
    FAR_MILES = 140.0
    GATE_MIN_IMPACT = 70.0

    def far_penalty(row):
     d = row.get("distance_miles")
     if d is None:
         return 0.0

     if (
         float(d) >= FAR_MILES
         and float(row.get("career_impact", 0)) < GATE_MIN_IMPACT
        ):
         return 35.0  # big shove down

     return 0.0

    df["final_score"] = (df["final_score"] - df.apply(far_penalty, axis=1)).round(1)


    df = df.sort_values(["final_score", "fit_score"], ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    show_cols = [
        "rank",
        "final_score","fit_score","logistics_score","signal_score",
        "start_local","where","distance_miles",
        "title","host_org","event_type","cost_usd","url",
        "description","career_impact"
    ]
    return df[show_cols]


def parse_uploaded_csv(contents, filename):
    content_type, content_string = contents.split(",", 1)
    decoded = base64.b64decode(content_string)
    try:
        # Try utf-8, then fallback
        s = decoded.decode("utf-8")
    except UnicodeDecodeError:
        s = decoded.decode("latin-1")

    return pd.read_csv(io.StringIO(s))

# ---------------- Dash App ----------------
app = Dash(__name__)
server = app.server
app.title = "Event Ranker (UI Upload)"
app.layout = html.Div([
    html.Div([
        html.H2("Networking Event Ranker (Home ZIP: 10528)"),
        html.Div("Upload events CSV, paste your resume or upload a resume PDF, tweak weights, and rank."),
    ], style={"maxWidth":"1200px","margin":"0 auto","padding":"16px"}),

    html.Div([
        # ---------------- LEFT PANEL ----------------
        html.Div([
            html.H4("1) Upload Events CSV"),
            dcc.Upload(
                id="upload",
                children=html.Div(["Drag & drop or ", html.A("select a CSV file")]),
                style={
                    "width":"100%","height":"70px","lineHeight":"70px","borderWidth":"1px",
                    "borderStyle":"dashed","borderRadius":"12px","textAlign":"center","background":"white"
                },
                multiple=False
            ),
            html.Div(id="file_info", style={"marginTop":"8px","fontSize":"12px","color":"#555"}),

            # --- NEW: Resume PDF upload ---
            html.H4("2) Resume (Paste OR Upload PDF)", style={"marginTop":"16px"}),
            dcc.Upload(
                id="resume_upload",
                children=html.Div(["Drag & drop or ", html.A("select a resume PDF")]),
                style={
                    "width":"100%","height":"70px","lineHeight":"70px","borderWidth":"1px",
                    "borderStyle":"dashed","borderRadius":"12px","textAlign":"center","background":"white"
                },
                multiple=False
            ),
            html.Div(id="resume_file_info", style={"marginTop":"8px","fontSize":"12px","color":"#555"}),

            html.Div(
                "Tip: PDF upload fills the box below. You can edit it after.",
                style={"fontSize":"12px","color":"#777","marginTop":"6px"}
            ),

            # Resume textarea (used for scoring)
            dcc.Textarea(
                id="resume",
                value="",
                placeholder="Paste your resume text here (or upload a PDF above)...",
                style={"width":"100%","height":"180px","borderRadius":"12px","padding":"10px","marginTop":"10px"}
            ),

            html.Label("Target companies (comma-separated, optional)", style={"marginTop":"12px","display":"block"}),
            dcc.Input(
                id="targets",
                value="",
                placeholder="Broad Institute, Moderna, Vertex, ...",
                style={"width":"100%","borderRadius":"12px","padding":"10px"}
            ),

            html.Label("Max distance (miles) for in-person events (soft penalty)", style={"marginTop":"12px","display":"block"}),
            dcc.Input(
                id="max_miles",
                type="number",
                value=250,
                min=1,
                style={"width":"100%","borderRadius":"12px","padding":"10px"}
            ),

            html.H4("Weights (auto-normalized)", style={"marginTop":"16px"}),
            html.Div([
                html.Div([
                    html.Div(["Fit: ", html.B(id="wfVal")]),
                    dcc.Slider(0, 1, 0.05, value=0.5, id="w_fit"),
                ]),
                html.Div([
                    html.Div(["Logistics: ", html.B(id="wlVal")]),
                    dcc.Slider(0, 1, 0.05, value=0.3, id="w_log"),
                ]),
                html.Div([
                    html.Div(["Signal: ", html.B(id="wsVal")]),
                    dcc.Slider(0, 1, 0.05, value=0.2, id="w_sig"),
                ]),
            ], style={"display":"grid","gap":"10px"}),

            html.Button(
                "Rank events",
                id="rank_btn",
                n_clicks=0,
                style={
                    "marginTop":"12px",
                    "padding":"10px 14px",
                    "borderRadius":"12px",
                    "border":"1px solid #ddd",
                    "background":"white",
                    "fontWeight":"600"
                }
            ),
            html.Button(
    	           "Download ranked CSV",
                   id="download_btn",
                   n_clicks=0,
                   style={
                    "marginTop":"10px",
                    "padding":"10px 14px",
                    "borderRadius":"12px",
        	    "border":"1px solid #ddd",
                    "background":"white",
                    "fontWeight":"600"
          }
),
dcc.Download(id="download_csv"),

            html.Div(id="upload_msg"),
            html.Div(id="resume_msg"),
            html.Div(id="rank_msg"),

            # Stores
            dcc.Store(id="events_store"),
            dcc.Store(id="ranked_store"),

        ], style={
            "flex":"1",
            "minWidth":"320px",
            "padding":"12px",
            "border":"1px solid #ddd",
            "borderRadius":"12px",
            "background":"#fafafa"
        }),

        # ---------------- RIGHT PANEL ----------------
        html.Div([
            dash_table.DataTable(
    		id="table",
    		columns=[{"name": c, "id": c} for c in
             	["rank","final_score","fit_score","logistics_score","signal_score",
             	"start_local","where","distance_miles","title","host_org","event_type",
             	"cost_usd","url","description"]],
    		hidden_columns=["description"],   # <-- NEW
    		data=[],
    		page_size=12,
    		sort_action="native",
    		row_selectable="single",
   		style_table={"overflowX":"auto", "maxHeight":"420px", "overflowY":"auto"},
    	        style_cell={"textAlign":"left","whiteSpace":"normal","height":"auto"},
    		style_header={"fontWeight":"bold", "position":"sticky", "top":0, "background":"white"},
),

            html.H4("Why this ranked here", style={"marginTop":"12px"}),
            html.Div(
                id="detail",
                style={
                    "whiteSpace":"pre-wrap",
                    "border":"1px dashed #ddd",
                    "borderRadius":"12px",
                    "padding":"10px",
                    "background":"white"
                }
            ),
        ], style={
            "flex":"2",
            "minWidth":"520px",
            "padding":"12px",
            "border":"1px solid #ddd",
            "borderRadius":"12px",
            "background":"#fafafa"
        }),

    ], style={
        "display":"flex",
        "gap":"12px",
        "flexWrap":"wrap",
        "maxWidth":"1200px",
        "margin":"0 auto",
        "padding":"16px"
    })
])


@app.callback(
    Output("wfVal","children"),
    Output("wlVal","children"),
    Output("wsVal","children"),
    Input("w_fit","value"),
    Input("w_log","value"),
    Input("w_sig","value"),
)
def show_weight_vals(wf, wl, ws):
    wf, wl, ws = normalize_weights(wf, wl, ws)
    return f"{wf:.2f}", f"{wl:.2f}", f"{ws:.2f}"

@app.callback(
    Output("events_store","data"),
    Output("file_info","children"),
    Output("upload_msg","children"),
    Input("upload","contents"),
    State("upload","filename"),
)
def handle_upload(contents, filename):
    if not contents:
        return no_update, "No file uploaded yet.", ""
    try:
        df = parse_uploaded_csv(contents, filename)
        df = standardize_df(df)
        info = f"Loaded {len(df)} events from: {filename}"
        return df.to_json(date_format="iso", orient="split"), info, "CSV loaded. Now paste resume and click Rank events."
    except Exception as e:
        return None, f"Failed to read CSV: {filename}", f"Error: {e}"

@app.callback(
    Output("ranked_store","data"),
    Output("table","data"),
    Output("rank_msg","children"),
    Input("rank_btn","n_clicks"),
    State("events_store","data"),
    State("resume","value"),
    State("targets","value"),
    State("w_fit","value"),
    State("w_log","value"),
    State("w_sig","value"),
    State("max_miles","value"),
)
def do_rank(n, events_json, resume_text, targets, wf, wl, ws, max_miles):
    if not n:
        return no_update, no_update, ""
    if not events_json:
        return no_update, no_update, "Upload a CSV first."
    if not (resume_text or "").strip():
        return no_update, no_update, "Paste your resume text first (it drives fit scoring)."

    df = pd.read_json(events_json, orient="split")
    wf, wl, ws = normalize_weights(wf, wl, ws)
    target_list = [t.strip() for t in (targets or "").split(",") if t.strip()]
    max_miles = float(max_miles or 250)

    ranked = rank_events(df, resume_text, (wf, wl, ws), target_list, max_miles)

    # Table data excludes description but store keeps it for detail panel
    table_df = ranked.drop(columns=["description"])
    msg = f"Ranked {len(ranked)} events. Weights: Fit={wf:.2f}, Logistics={wl:.2f}, Signal={ws:.2f}"
    return ranked.to_json(date_format="iso", orient="split"), table_df.to_dict("records"), msg



@app.callback(
    Output("resume", "value"),
    Output("resume_file_info", "children"),
    Output("resume_msg", "children"),
    Input("resume_upload", "contents"),
    State("resume_upload", "filename"),
    prevent_initial_call=True
)
def handle_resume_pdf(contents, filename):
    if not contents:
        return no_update, no_update, no_update

    # Only accept PDFs (basic check)
    if filename and not filename.lower().endswith(".pdf"):
        return no_update, f"Not a PDF: {filename}", "Please upload a .pdf resume."

    try:
        content_type, content_string = contents.split(",", 1)
        pdf_bytes = base64.b64decode(content_string)

        text = extract_text_from_pdf_bytes(pdf_bytes, max_pages=5)

        if not text or len(text.strip()) < 50:
            return "", f"Loaded {filename}, but extracted little/no text.", (
                "If this resume is a scanned PDF, text extraction won’t work without OCR. "
                "Try uploading a text-based PDF or paste resume text."
            )

        return text, f"Loaded resume from: {filename}", "Resume PDF parsed. You can now rank events."
    except Exception as e:
        return no_update, f"Failed to read {filename}", f"Resume PDF parse error: {e}"


def extract_text_from_pdf_bytes(pdf_bytes: bytes, max_pages: int = 5) -> str:
    """
    Extract text from a PDF (first max_pages pages by default to keep it fast).
    If your resume is longer, bump max_pages.
    """
    reader = PdfReader(io.BytesIO(pdf_bytes))
    texts = []
    n_pages = min(len(reader.pages), max_pages)
    for i in range(n_pages):
        page = reader.pages[i]
        page_text = page.extract_text() or ""
        texts.append(page_text)
    # Cleanup: collapse excessive whitespace a bit
    return "\n".join(t.strip() for t in texts if t.strip()).strip()

def show_detail(selected, ranked_json):
    if not ranked_json:
        return "Upload a CSV, paste your resume, and rank events."
    if not selected:
        return "Click a row to see details."

    df = pd.read_json(ranked_json, orient="split")
    i = selected[0]
    row = df.iloc[i].to_dict()

    lines = [
        f"Title: {row.get('title','')}",
        f"When: {row.get('start_local','')}",
        f"Where: {row.get('where','')} (Distance: {row.get('distance_miles','?')} mi)",
        f"Host/Type: {row.get('host_org','')} / {row.get('event_type','')}",
        f"Cost: ${row.get('cost_usd',0)}",
        "",
        f"Scores: Final={row.get('final_score')} | Fit={row.get('fit_score')} | Logistics={row.get('logistics_score')} | Signal={row.get('signal_score')}",
        "",
        "Description:",
        str(row.get("description","") or "").strip(),
        "",
        f"Link: {row.get('url','')}",
        "",
        "How scoring works:",
        "- Fit: TF-IDF similarity between your resume and the event text (title/description/tags/host/companies).",
        "- Logistics: closer (or online) is better; unknown distance gets a mild penalty.",
        "- Signal: looks for networking/hiring language + your target company mentions.",
    ]
    return "\n".join(lines)

from dash import callback  # optional, if you prefer @callback style

@app.callback(
    Output("detail", "children"),
    Input("table", "derived_virtual_selected_rows"),
    State("table", "derived_virtual_data"),
    State("ranked_store", "data"),
)
def update_detail(virt_selected_rows, virt_data, ranked_json):
    if not ranked_json:
        return "Upload a CSV, paste your resume, and rank events."
    if not virt_selected_rows:
        return "Click a row to see details."
    if not virt_data:
        return "No rows to show yet. Try ranking events."

    sel_i = virt_selected_rows[0]
    if sel_i is None or sel_i >= len(virt_data):
        return "Selection out of range (try clicking again)."

    # This is the row the user clicked in the current sorted/filtered view
    clicked = virt_data[sel_i]
    clicked_rank = clicked.get("rank")

    df = pd.read_json(ranked_json, orient="split")

    # Prefer a stable key: rank
    if clicked_rank is not None and "rank" in df.columns:
        hit = df[df["rank"] == clicked_rank]
        if not hit.empty:
            row = hit.iloc[0].to_dict()
        else:
            # fallback if something odd happened
            row = clicked
    else:
        row = clicked

    lines = [
        f"Title: {row.get('title','')}",
        f"When: {row.get('start_local','')}",
        f"Where: {row.get('where','')} (Distance: {row.get('distance_miles','?')} mi)",
        f"Host/Type: {row.get('host_org','')} / {row.get('event_type','')}",
        f"Cost: ${row.get('cost_usd',0)}",
        "",
        f"Scores: Final={row.get('final_score')} | Fit={row.get('fit_score')} | Logistics={row.get('logistics_score')} | Signal={row.get('signal_score')}",
        "",
        "Description:",
        str(row.get("description","") or "").strip(),
        "",
        f"Link: {row.get('url','')}",
        "",
        "How scoring works:",
        "- Fit: TF-IDF similarity between your resume and the event text (title/description/tags/host/companies).",
        "- Logistics: closer (or online) is better; unknown distance gets a mild penalty.",
        "- Signal: looks for networking/hiring language + your target company mentions.",
    ]
    return "\n".join(lines)

@app.callback(
    Output("download_csv", "data"),
    Input("download_btn", "n_clicks"),
    State("ranked_store", "data"),
    prevent_initial_call=True
)
def download_ranked_csv(n_clicks, ranked_json):
    if not ranked_json:
        return no_update

    df = pd.read_json(ranked_json, orient="split")

    # Optional: order columns nicely
    preferred = [
        "rank",
        "final_score","fit_score","logistics_score","signal_score",
        "start_local","where","distance_miles",
        "title","host_org","event_type","cost_usd","url",
        "description"
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    df = df[cols]

    return send_data_frame(df.to_csv, "ranked_events.csv", index=False)
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
