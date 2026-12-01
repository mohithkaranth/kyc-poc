"""KYC workflow: intake -> PEP/sanctions -> credit bureau -> AI risk review -> decision."""
import base64
import json
import os
import secrets
import socket
import threading
import time
import uuid
from urllib.parse import urlencode

import httpx
from fastapi import FastAPI, Request
from opentelemetry import trace
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

app = FastAPI(title="KYC Workflow POC")

# --- OpenTelemetry: switched on only when OTEL_EXPORTER_OTLP_ENDPOINT is set ---
if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create(
        {"service.name": os.getenv("OTEL_SERVICE_NAME", "kyc-app")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))  # sends to the endpoint
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app)   # a span for every incoming request
    HTTPXClientInstrumentor().instrument()    # a span for every outgoing call + passes the trace ID on
tracer = trace.get_tracer("kyc-app")
POD = socket.gethostname()

# Inside OpenShift, apps reach each other by their service name.
PEP_URL = os.getenv("PEP_URL", "http://mock-pep:8080/check")
CREDIT_URL = os.getenv("CREDIT_URL", "http://mock-credit:8080/report")
# Adverse media check: FinBERT on OpenShift AI, reached through KrakenD.
# The step is switched on only when MEDIA_URL is set.
MEDIA_URL = os.getenv("MEDIA_URL", "")
# On-demand models: when MODEL_SWAP=true the app starts the model a check needs
# (and stops the other one) because the sandbox only has room for one at a time.
MODEL_SWAP = os.getenv("MODEL_SWAP", "false").lower() == "true"
MODEL_FOR = {"media": "finbert", "ai": "qwen-small"}  # check -> model (InferenceService name)
SA_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"  # the pod's badge (token) lives here
K8S_API = "https://kubernetes.default.svc"
JOBS = {}  # job id -> progress and result (kept in memory, fine for a POC)

# GDELT: free global news search (no key). Asks for at most one search every 5 seconds.
GDELT_URL = os.getenv("GDELT_URL", "https://api.gdeltproject.org/api/v2/doc/doc")

# Fictional news headlines for test names (stands in for a real news feed).
MOCK_NEWS = {
    "kevin lim": [
        "Kevin Lim's trading firm under investigation for money laundering",
        "Regulator fines Kevin Lim's company for false accounting",
        "Kevin Lim's firm wins new logistics contract",
    ],
    "john tan": [
        "John Tan's company posts record quarterly profit",
        "John Tan's company expands into Malaysia",
    ],
    "maria santos": ["Maria Santos faces corruption inquiry over land deals"],
    "viktor petrov": ["Assets linked to Viktor Petrov frozen under new sanctions"],
}
# AI provider: OpenAI is used if OPENAI_API_KEY is set, else Claude if ANTHROPIC_API_KEY is set,
# else simple rules. Keys come from an OpenShift Secret, never from the code.
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
# If set, AI calls go through the KrakenD gateway, which adds the OpenAI key itself.
LLM_GATEWAY_URL = os.getenv("LLM_GATEWAY_URL", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
CLAUDE_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

# Keycloak login. Login is switched on only when KEYCLOAK_URL is set.
KC_URL = os.getenv("KEYCLOAK_URL", "").rstrip("/")            # public address (browser)
KC_INTERNAL = os.getenv("KEYCLOAK_INTERNAL_URL", KC_URL).rstrip("/")  # in-cluster address (app)
KC_REALM = os.getenv("KEYCLOAK_REALM", "kyc")
KC_CLIENT = os.getenv("KEYCLOAK_CLIENT_ID", "kyc-app")
KC_SECRET = os.getenv("KEYCLOAK_CLIENT_SECRET", "")
APP_URL = os.getenv("APP_URL", "").rstrip("/")                # this app's public address
SESSIONS = {}  # session id -> logged-in user (kept in memory, fine for a POC)


def oidc(base: str, path: str) -> str:
    return f"{base}/realms/{KC_REALM}/protocol/openid-connect/{path}"


def current_user(request: Request):
    if not KC_URL:
        return {"username": "anonymous (login not configured)"}
    return SESSIONS.get(request.cookies.get("kyc_session", ""))


class Applicant(BaseModel):
    name: str
    country: str
    age: int
    source_of_income: str
    net_worth_sgd: float
    # Which checks to run, chosen per case on the form: pep, credit, media, ai
    checks: list[str] = ["pep", "credit", "media", "ai"]
    # Where adverse-media headlines come from: "mock" (fake list) or "gdelt" (real news)
    news_source: str = "mock"


def step(name, fn):
    t = time.time()
    with tracer.start_as_current_span(name) as span:  # one span per KYC step
        try:
            out = fn()
            ok = True
        except Exception as e:  # keep the workflow going and show the error
            out, ok = {"error": str(e)}, False
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR))
        span.set_attribute("kyc.step.ok", ok)
    return {"step": name, "ok": ok, "ms": int((time.time() - t) * 1000), "output": out}


def intake(a: Applicant):
    issues = []
    age = a.age
    if age < 18:
        issues.append("Applicant is under 18")
    if age > 120:
        issues.append("Age looks wrong")
    if not a.name.strip() or not a.country.strip():
        issues.append("Name and country are required")
    if a.net_worth_sgd < 0:
        issues.append("Net worth cannot be negative")
    return {"age": age, "issues": issues, "valid": not issues}


def call(url, payload):
    r = httpx.post(url, json=payload, timeout=10)
    r.raise_for_status()
    return r.json()


def gdelt_news(name: str):
    """Search real news (last ~3 months, English) for the exact name. Returns [(headline, source)]."""
    r = httpx.get(GDELT_URL, params={"query": f'"{name}" sourcelang:english', "mode": "artlist",
                                     "format": "json", "maxrecords": 10, "sort": "datedesc"}, timeout=30)
    r.raise_for_status()
    if not r.text.strip():
        return []  # GDELT returns an empty body when nothing is found
    try:
        articles = r.json().get("articles", [])
    except ValueError:  # GDELT answers errors (e.g. "too many requests") as plain text
        raise RuntimeError("GDELT said: " + r.text.strip()[:200])
    seen, out = set(), []
    for art in articles:
        title = (art.get("title") or "").strip()
        if title and title.lower() not in seen:
            seen.add(title.lower())
            out.append((title, f"{art.get('domain', '')} {art.get('seendate', '')[:8]}".strip()))
    return out


def adverse_media(a: Applicant):
    """Find news headlines about the applicant and let FinBERT judge each one."""
    if a.news_source == "gdelt":
        found = gdelt_news(a.name.strip())
    else:
        found = [(h, "mock") for h in MOCK_NEWS.get(a.name.strip().lower(), [])]
    headlines = [h for h, _ in found]
    if not headlines:
        return {"news_source": a.news_source, "engine": "none (no news found)", "headlines_checked": 0,
                "negative": 0, "adverse_media": False, "results": []}
    r = httpx.post(MEDIA_URL, json={"model": "finbert", "input": headlines}, timeout=30)
    r.raise_for_status()
    resp = r.json()
    results = [{"headline": h, "source": src, "label": d["label"], "confidence": round(max(d["probs"]), 2)}
               for (h, src), d in zip(found, resp["data"])]
    negative = sum(1 for x in results if x["label"] == "negative")
    span = trace.get_current_span()
    span.set_attribute("gen_ai.response.model", resp.get("model", ""))
    span.set_attribute("kyc.media.negative", negative)
    return {"news_source": a.news_source, "engine": f"{resp.get('model') or 'unknown'} via KrakenD",
            "headlines_checked": len(results), "negative": negative,
            "adverse_media": negative > 0, "results": results}


# ---------- On-demand models (talks to the OpenShift API with the pod's badge) ----------
def k8s(method, path, **kw):
    token = open(f"{SA_DIR}/token").read()
    r = httpx.request(method, K8S_API + path, headers={"Authorization": f"Bearer {token}", **kw.pop("headers", {})},
                      verify=f"{SA_DIR}/ca.crt", timeout=15, **kw)
    r.raise_for_status()
    return r.json()


def namespace():
    return open(f"{SA_DIR}/namespace").read().strip()


def model_ready(name):
    isvc = k8s("GET", f"/apis/serving.kserve.io/v1beta1/namespaces/{namespace()}/inferenceservices/{name}")
    stopped = isvc["metadata"].get("annotations", {}).get("serving.kserve.io/stop") == "true"
    ready = any(c["type"] == "Ready" and c["status"] == "True" for c in isvc.get("status", {}).get("conditions", []))
    return ready and not stopped


def set_stopped(name, stop: bool):
    """Flip the same switch as Stop/Start in OpenShift AI."""
    k8s("PATCH", f"/apis/serving.kserve.io/v1beta1/namespaces/{namespace()}/inferenceservices/{name}",
        headers={"Content-Type": "application/merge-patch+json"},
        json={"metadata": {"annotations": {"serving.kserve.io/stop": "true" if stop else "false"}}})


def model_pods(name):
    sel = f"serving.kserve.io/inferenceservice={name}"
    return k8s("GET", f"/api/v1/namespaces/{namespace()}/pods", params={"labelSelector": sel})["items"]


def ensure_model(name, log):
    """Make sure `name` is running; stop the other model first so it fits in the quota."""
    t = time.time()
    if model_ready(name):
        log(f"{name} is already running")
        return {"model": name, "action": "already running", "waited_s": 0}
    for other in set(MODEL_FOR.values()) - {name}:
        if model_pods(other):
            log(f"Stopping {other} to free memory...")
            set_stopped(other, True)
            while model_pods(other):  # wait until its pod is really gone (memory freed)
                if time.time() - t > 180:
                    raise TimeoutError(f"{other} did not stop within 3 minutes")
                time.sleep(3)
            log(f"{other} stopped")
    log(f"Starting {name}... (a few minutes on CPU)")
    set_stopped(name, False)
    while not model_ready(name):
        waited = int(time.time() - t)
        if waited > 600:
            raise TimeoutError(f"{name} was not ready within 10 minutes")
        if waited % 15 < 3:
            log(f"Waiting for {name} to be ready... {waited // 60}:{waited % 60:02d}")
        time.sleep(3)
    log(f"{name} is ready")
    return {"model": name, "action": "started", "waited_s": int(time.time() - t)}


def record_llm_usage(resp: dict, system: str):
    """Add standard GenAI details (model, tokens) to the current trace span."""
    span = trace.get_current_span()
    usage = resp.get("usage", {})
    span.set_attribute("gen_ai.system", system)
    span.set_attribute("gen_ai.request.model", OPENAI_MODEL)
    span.set_attribute("gen_ai.response.model", resp.get("model", ""))
    span.set_attribute("gen_ai.usage.input_tokens", usage.get("prompt_tokens", 0))
    span.set_attribute("gen_ai.usage.output_tokens", usage.get("completion_tokens", 0))


def ai_review(a: Applicant, pep: dict, credit: dict, media: dict = None):
    facts = {"applicant": a.model_dump(), "pep_check": pep, "credit_report": credit,
             "adverse_media": media or "not checked"}
    prompt = (
        "You are a KYC analyst at a Singapore bank. Review this onboarding case and reply "
        "with ONLY a JSON object: {\"risk_level\": \"LOW|MEDIUM|HIGH\", "
        "\"recommendation\": \"APPROVE|ENHANCED_DUE_DILIGENCE|REJECT\", "
        "\"reasons\": [short strings]}. Consider PEP/sanction hits, credit grade and "
        "defaults, negative news (adverse media), and whether net worth is plausible for the stated source of income.\n\n"
        + json.dumps(facts)
    )
    if LLM_GATEWAY_URL:
        r = httpx.post(
            LLM_GATEWAY_URL,
            json={"model": OPENAI_MODEL,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=60,
        )
        r.raise_for_status()
        resp = r.json()
        record_llm_usage(resp, "openai via KrakenD")
        # Show the model that ACTUALLY answered (from the response), not the one we asked for.
        actual = resp.get("model") or "unknown"
        text = resp["choices"][0]["message"]["content"]
        engine = f"{actual} via KrakenD (requested: {OPENAI_MODEL})"
    elif OPENAI_KEY:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_KEY}"},
            json={"model": OPENAI_MODEL,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=60,
        )
        r.raise_for_status()
        resp = r.json()
        record_llm_usage(resp, "openai")
        text = resp["choices"][0]["message"]["content"]
        engine = f"{resp.get('model') or 'unknown'} (requested: {OPENAI_MODEL})"
    elif CLAUDE_KEY:
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": CLAUDE_KEY, "anthropic-version": "2023-06-01"},
            json={"model": CLAUDE_MODEL, "max_tokens": 500,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=60,
        )
        r.raise_for_status()
        text, engine = r.json()["content"][0]["text"], CLAUDE_MODEL
    else:
        return {"engine": "rules (no AI key set)", **rules_review(a, pep, credit, media)}
    start, end = text.find("{"), text.rfind("}")
    return {"engine": engine, **json.loads(text[start:end + 1])}


def rules_review(a, pep, credit, media=None):
    reasons, level = [], "LOW"
    if pep.get("match_type") == "SANCTION":
        return {"risk_level": "HIGH", "recommendation": "REJECT", "reasons": ["Sanctions match"]}
    if pep.get("match_type") == "PEP":
        reasons.append("Politically exposed person"); level = "HIGH"
    if credit.get("grade") in ("GG", "HH") or credit.get("defaults", 0) > 0:
        reasons.append("Weak credit history"); level = "HIGH" if level == "HIGH" else "MEDIUM"
    if (media or {}).get("adverse_media"):
        reasons.append("Negative news found"); level = "HIGH" if level == "HIGH" else "MEDIUM"
    if a.net_worth_sgd > 5_000_000:
        reasons.append("High net worth: verify source of wealth")
        level = "HIGH" if level == "HIGH" else "MEDIUM"
    rec = {"LOW": "APPROVE", "MEDIUM": "ENHANCED_DUE_DILIGENCE", "HIGH": "ENHANCED_DUE_DILIGENCE"}[level]
    return {"risk_level": level, "recommendation": rec, "reasons": reasons or ["No concerns found"]}


@app.get("/health")
def health():
    return {"status": "ok", "pod": POD}


@app.get("/login")
def login():
    # Step 1: send the browser to Keycloak's login page.
    state = secrets.token_urlsafe(16)
    params = {"client_id": KC_CLIENT, "response_type": "code", "scope": "openid",
              "redirect_uri": f"{APP_URL}/callback", "state": state}
    resp = RedirectResponse(oidc(KC_URL, "auth") + "?" + urlencode(params))
    resp.set_cookie("kyc_state", state, httponly=True, secure=True, samesite="lax")
    return resp


@app.get("/callback")
def callback(request: Request, code: str = "", state: str = ""):
    # Step 2: Keycloak sends the browser back with a one-time code.
    if not code or state != request.cookies.get("kyc_state"):
        return HTMLResponse("Login failed: invalid state. <a href='/login'>Try again</a>", 400)
    # Step 3: the app swaps the code for tokens, server to server.
    r = httpx.post(oidc(KC_INTERNAL, "token"), data={
        "grant_type": "authorization_code", "code": code,
        "redirect_uri": f"{APP_URL}/callback",
        "client_id": KC_CLIENT, "client_secret": KC_SECRET}, timeout=10)
    if r.status_code != 200:
        return HTMLResponse(f"Token exchange failed: {r.text}", 400)
    tokens = r.json()
    # Read who logged in from the ID token (received directly from Keycloak over HTTPS).
    payload = tokens["id_token"].split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    sid = secrets.token_urlsafe(24)
    SESSIONS[sid] = {"username": claims.get("preferred_username"),
                     "name": claims.get("name"), "id_token": tokens["id_token"]}
    resp = RedirectResponse("/")
    resp.set_cookie("kyc_session", sid, httponly=True, secure=True, samesite="lax")
    resp.delete_cookie("kyc_state")
    return resp


@app.get("/logout")
def logout(request: Request):
    user = SESSIONS.pop(request.cookies.get("kyc_session", ""), None)
    params = {"client_id": KC_CLIENT, "post_logout_redirect_uri": f"{APP_URL}/"}
    if user:
        params["id_token_hint"] = user["id_token"]
    resp = RedirectResponse(oidc(KC_URL, "logout") + "?" + urlencode(params))
    resp.delete_cookie("kyc_session")
    return resp


@app.post("/kyc")
def kyc(a: Applicant, request: Request):
    """Start the KYC case in the background and return a job id straight away.
    (A model swap can take minutes; the browser would give up waiting.)"""
    user = current_user(request)
    if not user:
        return JSONResponse({"detail": "Not logged in"}, 401)
    job_id = uuid.uuid4().hex[:12]
    job = JOBS[job_id] = {"status": "running", "log": [], "result": None, "owner": user["username"]}
    log = lambda msg: job["log"].append(f"{time.strftime('%H:%M:%S')}  {msg}")

    def work():
        with tracer.start_as_current_span("KYC case"):  # one trace for the whole case
            try:
                job["result"] = run_case(a, user, log)
            except Exception as e:
                job["result"] = {"decision": "ERROR", "error": str(e), "steps": []}
            job["status"] = "done"
    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


@app.get("/kyc/jobs/{job_id}")
def kyc_job(job_id: str, request: Request):
    user = current_user(request)
    job = JOBS.get(job_id)
    if not user or not job or job["owner"] != user["username"]:
        return JSONResponse({"detail": "Not found"}, 404)
    return job


def run_case(a: Applicant, user: dict, log):
    person = {"name": a.name, "country": a.country, "age": a.age}
    steps = [step("1. Intake and validation", lambda: intake(a))]
    if not steps[0]["output"].get("valid"):
        log("Intake failed")
        return {"decision": "REJECT_INCOMPLETE", "steps": steps, "pod": POD, "checked_by": user["username"]}
    run = set(a.checks)  # only the checks ticked on the form run
    n = lambda: len(steps) + 1  # number the steps that actually run
    log("Checks chosen: " + ", ".join(sorted(run)))

    def need_model(check):
        """Start the model this check needs (if swapping is on). True if it is usable."""
        if not MODEL_SWAP:
            return True
        name = MODEL_FOR[check]
        steps.append(step(f"{n()}. Model: make sure {name} is running", lambda: ensure_model(name, log)))
        return steps[-1]["ok"]
    pep, credit, media = {}, {}, {}
    if "pep" in run:
        log("Running PEP and sanctions check")
        steps.append(step(f"{n()}. PEP and sanctions check", lambda: call(PEP_URL, person)))
        pep = steps[-1]["output"]
    if "credit" in run:
        log("Running credit bureau check")
        steps.append(step(f"{n()}. Credit bureau check", lambda: call(CREDIT_URL, person)))
        credit = steps[-1]["output"]
    if "media" in run and MEDIA_URL and need_model("media"):
        log(f"Running adverse media check (news: {a.news_source}, judged by FinBERT)")
        steps.append(step(f"{n()}. Adverse media check", lambda: adverse_media(a)))
        media = steps[-1]["output"]
    if "ai" in run and need_model("ai"):
        log("Running AI risk review (Qwen)")
        steps.append(step(f"{n()}. AI risk review", lambda: ai_review(a, pep, credit, media)))
    elif "ai" not in run:  # AI not chosen: decide with simple rules instead
        steps.append(step(f"{n()}. Rules risk review", lambda: {"engine": "rules", **rules_review(a, pep, credit, media)}))
    review = steps[-1]["output"]
    if not all(s["ok"] for s in steps):
        decision = "MANUAL_REVIEW (a step failed)"
    elif pep.get("match_type") == "SANCTION":
        decision = "REJECT"  # hard rule: never left to the AI
    else:
        decision = review.get("recommendation", "MANUAL_REVIEW")
        if media.get("adverse_media") and decision == "APPROVE":
            decision = "ENHANCED_DUE_DILIGENCE"  # hard rule: negative news always gets a human look
    steps.append({"step": f"{len(steps) + 1}. Decision", "ok": True, "ms": 0, "output": {"decision": decision}})
    log(f"Decision: {decision}")
    span = trace.get_current_span()  # the span for this whole KYC case
    span.set_attribute("kyc.decision", decision)
    span.set_attribute("kyc.checked_by", user["username"])
    span.set_attribute("kyc.pep_match", bool(pep.get("pep_match")))
    span.set_attribute("kyc.sanctions_match", bool(pep.get("sanctions_match")))
    span.set_attribute("kyc.credit_grade", str(credit.get("grade")))
    span.set_attribute("kyc.adverse_media", bool(media.get("adverse_media")))
    span.set_attribute("kyc.checks_run", ",".join(sorted(run)))
    return {"decision": decision, "checks_run": sorted(run), "steps": steps, "pod": POD, "checked_by": user["username"]}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    user = current_user(request)
    if not user:
        return RedirectResponse("/login")
    who = f"Logged in as <b>{user['username']}</b>" + (" &middot; <a href='/logout'>Log out</a>" if KC_URL else "")
    return """<!doctype html><html><head><meta charset="utf-8"><title>KYC Workflow POC</title>
<style>body{font-family:sans-serif;max-width:760px;margin:32px auto;padding:0 16px}
label{display:block;margin-top:10px;font-weight:600}input{width:100%;padding:6px}
.ck{display:block;margin:4px 0}.ck input{width:auto;margin-right:6px}
pre{background:#f3f3f3;padding:12px;white-space:pre-wrap}button{margin-top:14px;padding:8px 16px}</style></head>
<body><p style="text-align:right">""" + who + """</p><h2>KYC Workflow POC</h2>
<p>Try real public figures for PEP screening, <b>Bad Debtor</b> for poor credit, <b>Kevin Lim</b> for negative news, or <b>John Tan</b> as a clean case.</p>
<label>Full name</label><input id="name" value="John Tan">
<label>Country</label><input id="country" value="SG">
<label>Age</label><input id="age" type="number" value="41">
<label>Source of income</label><input id="soi" value="Salaried engineer, SGD 8,500 per month">
<label>Net worth (SGD)</label><input id="nw" value="450000">
<label>Checks to run</label>
<span class="ck"><input type="checkbox" id="c_pep" checked> PEP / sanctions</span>
<span class="ck"><input type="checkbox" id="c_credit" checked> Credit bureau</span>
<span class="ck"><input type="checkbox" id="c_media" checked> Adverse media (FinBERT)</span>
<label>News source for adverse media</label>
<select id="news"><option value="mock">Mock headlines (test names)</option><option value="gdelt">GDELT (real news, last ~3 months)</option></select>
<span class="ck" style="margin-top:10px"><input type="checkbox" id="c_ai" checked> AI review (Qwen) &ndash; untick to use rules</span>
<button onclick="go()">Run KYC</button><h3 id="d"></h3>
<b>Progress</b><pre id="lg"></pre><b>Steps</b><pre id="o"></pre>
<script>async function go(){document.getElementById('d').textContent='Running...';
const v=id=>document.getElementById(id).value;
const b={name:v('name'),country:v('country'),age:parseInt(v('age')),source_of_income:v('soi'),net_worth_sgd:parseFloat(v('nw')),
checks:['pep','credit','media','ai'].filter(c=>document.getElementById('c_'+c).checked),
news_source:v('news')};
const r=await fetch('/kyc',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
const s=await r.json();
if(!r.ok){document.getElementById('d').textContent='Error '+r.status;document.getElementById('o').textContent=JSON.stringify(s,null,2);return;}
const t0=Date.now();
while(true){  // ask the app how the case is going every 2 seconds
  await new Promise(ok=>setTimeout(ok,2000));
  const job=await (await fetch('/kyc/jobs/'+s.job_id)).json();
  document.getElementById('lg').textContent=(job.log||[]).join('\\n');
  if(job.status!=='done'){document.getElementById('d').textContent='Running... '+Math.round((Date.now()-t0)/1000)+'s';continue;}
  const j=job.result;
  document.getElementById('d').textContent='Decision: '+j.decision+'  (checked by '+(j.checked_by||'')+')';
  document.getElementById('o').textContent=JSON.stringify(j.steps,null,2);break;}}</script></body></html>"""
