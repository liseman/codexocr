import json
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import Optional

from authlib.integrations.starlette_client import OAuth
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from rapidfuzz import process
from sqlalchemy import (JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text,
                        create_engine, text)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker
from starlette.middleware.sessions import SessionMiddleware

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
EXPORT_DIR = BASE_DIR / "exports"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'ocr.db'}")
SECRET_KEY = os.getenv("SECRET_KEY", secrets.token_hex(32))
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    google_sub = Column(String(255), unique=True, nullable=True)
    email = Column(String(255), unique=True)
    name = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow)


class Page(Base):
    __tablename__ = "pages"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    source_name = Column(String(255))
    source_type = Column(String(50), default="upload")
    image_path = Column(String(500))
    raw_text = Column(Text)
    tuned_text = Column(Text)
    confidence = Column(Float, default=0.0)
    uncertainty_score = Column(Float, default=1.0)
    metadata_json = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow)

    corrections = relationship("Correction", back_populates="page")


class Correction(Base):
    __tablename__ = "corrections"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    page_id = Column(Integer, ForeignKey("pages.id"))
    original_text = Column(Text)
    corrected_text = Column(Text)
    accepted_by_voice = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    page = relationship("Page", back_populates="corrections")


class UserLexicon(Base):
    __tablename__ = "user_lexicon"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    token = Column(String(255))
    weight = Column(Integer, default=1)


Base.metadata.create_all(bind=engine)
with engine.connect() as conn:
    conn.execute(text("CREATE VIRTUAL TABLE IF NOT EXISTS page_search USING fts5(page_id UNINDEXED, user_id UNINDEXED, text_content)"))
    conn.commit()

app = FastAPI(title="Adaptive Handwriting OCR")
app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

oauth = OAuth()
if GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET:
    oauth.register(
        name="google",
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
        client_kwargs={"scope": "openid email profile https://www.googleapis.com/auth/photoslibrary.readonly"},
    )


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_current_user(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    return db.query(User).filter(User.id == user_id).first()


def require_user(user: Optional[User]) -> User:
    if not user:
        raise HTTPException(status_code=401, detail="Please log in")
    return user


def run_ocr(image_path: Path):
    try:
        import pytesseract

        data = pytesseract.image_to_data(Image.open(image_path), output_type=pytesseract.Output.DICT)
        words = [w for w in data["text"] if w.strip()]
        confidences = [float(c) for c in data["conf"] if c not in {"-1", -1}]
        text_out = " ".join(words)
        confidence = (sum(confidences) / len(confidences)) / 100 if confidences else 0.0
        return text_out, max(min(confidence, 1.0), 0.0)
    except Exception:
        return "", 0.0


def apply_lexicon_bias(db: Session, user_id: int, recognized_text: str):
    lex = db.query(UserLexicon).filter(UserLexicon.user_id == user_id).all()
    if not lex:
        return recognized_text
    lexicon = {l.token: l.weight for l in lex}
    tokens = recognized_text.split()
    output = []
    choices = list(lexicon.keys())
    for token in tokens:
        if not token.isalpha() or not choices:
            output.append(token)
            continue
        best = process.extractOne(token, choices, score_cutoff=88)
        if best and len(best[0]) == len(token):
            output.append(best[0])
        else:
            output.append(token)
    return " ".join(output)


def sync_search_index(conn, page: Page):
    conn.execute(text("DELETE FROM page_search WHERE page_id = :pid"), {"pid": page.id})
    conn.execute(
        text("INSERT INTO page_search (page_id, user_id, text_content) VALUES (:pid, :uid, :txt)"),
        {"pid": page.id, "uid": page.user_id, "txt": page.tuned_text or page.raw_text or ""},
    )


@app.get("/", response_class=HTMLResponse)
def home(request: Request, user: Optional[User] = Depends(get_current_user)):
    return templates.TemplateResponse("index.html", {"request": request, "user": user, "google_enabled": bool(GOOGLE_CLIENT_ID)})


@app.get("/auth/google")
async def auth_google(request: Request):
    if not (GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET):
        return RedirectResponse("/?error=google-not-configured")
    redirect_uri = request.url_for("auth_google_callback")
    return await oauth.google.authorize_redirect(request, redirect_uri)


@app.get("/auth/google/callback")
async def auth_google_callback(request: Request, db: Session = Depends(get_db)):
    token = await oauth.google.authorize_access_token(request)
    user_info = token.get("userinfo")
    if not user_info:
        user_info = await oauth.google.userinfo(token=token)
    user = db.query(User).filter(User.email == user_info["email"]).first()
    if not user:
        user = User(google_sub=user_info.get("sub"), email=user_info["email"], name=user_info.get("name", "User"))
        db.add(user)
        db.commit()
        db.refresh(user)
    request.session["user_id"] = user.id
    request.session["google_token"] = token
    return RedirectResponse("/", status_code=302)


@app.post("/auth/demo-login")
def demo_login(request: Request, email: str = Form("demo@local"), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == email).first()
    if not user:
        user = User(email=email, name="Demo User")
        db.add(user)
        db.commit()
        db.refresh(user)
    request.session["user_id"] = user.id
    return RedirectResponse("/", status_code=302)


@app.post("/auth/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=302)


@app.post("/api/upload")
async def upload_page(
    request: Request,
    file: UploadFile = File(...),
    source_type: str = Form("upload"),
    source_name: str = Form("upload"),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    user = require_user(user)
    ext = Path(file.filename).suffix or ".jpg"
    target = UPLOAD_DIR / f"{datetime.utcnow().timestamp()}_{secrets.token_hex(4)}{ext}"
    with target.open("wb") as f:
        f.write(await file.read())

    raw_text, conf = run_ocr(target)
    tuned_text = apply_lexicon_bias(db, user.id, raw_text)
    uncertainty = 1 - conf
    page = Page(
        user_id=user.id,
        source_name=source_name or file.filename,
        source_type=source_type,
        image_path=str(target.relative_to(BASE_DIR)),
        raw_text=raw_text,
        tuned_text=tuned_text,
        confidence=conf,
        uncertainty_score=uncertainty,
        metadata_json={"filename": file.filename},
    )
    db.add(page)
    db.commit()
    db.refresh(page)
    with engine.connect() as conn:
        sync_search_index(conn, page)
        conn.commit()
    return {"page_id": page.id, "confidence": conf, "uncertainty": uncertainty, "preview_text": tuned_text[:240]}


@app.post("/api/google-photos/import")
def import_google_photo(
    image_url: str = Form(...),
    source_name: str = Form("Google Photos"),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    user = require_user(user)
    page = Page(
        user_id=user.id,
        source_name=source_name,
        source_type="google_photos",
        image_path=image_url,
        raw_text="",
        tuned_text="",
        confidence=0,
        uncertainty_score=1,
        metadata_json={"remote": True},
    )
    db.add(page)
    db.commit()
    db.refresh(page)
    return {"page_id": page.id, "status": "queued", "message": "Google Photos connector placeholder saved."}


@app.get("/api/pages")
def list_pages(db: Session = Depends(get_db), user: Optional[User] = Depends(get_current_user)):
    user = require_user(user)
    pages = (
        db.query(Page)
        .filter(Page.user_id == user.id)
        .order_by(Page.created_at.desc())
        .limit(200)
        .all()
    )
    return [
        {
            "id": p.id,
            "source_name": p.source_name,
            "source_type": p.source_type,
            "image_url": p.image_path if p.image_path.startswith("http") else f"/{p.image_path}",
            "text": p.tuned_text or p.raw_text,
            "confidence": p.confidence,
            "uncertainty": p.uncertainty_score,
        }
        for p in pages
    ]


@app.get("/api/search")
def search_pages(q: str, db: Session = Depends(get_db), user: Optional[User] = Depends(get_current_user)):
    user = require_user(user)
    sql = text(
        "SELECT page_id, snippet(page_search, 2, '<b>', '</b>', '…', 12) AS snip "
        "FROM page_search WHERE user_id=:uid AND page_search MATCH :q LIMIT 50"
    )
    rows = db.execute(sql, {"uid": user.id, "q": q}).fetchall()
    ids = [r.page_id for r in rows]
    if not ids:
        return []
    pages = {p.id: p for p in db.query(Page).filter(Page.id.in_(ids)).all()}
    results = []
    for r in rows:
        p = pages.get(r.page_id)
        if not p:
            continue
        results.append(
            {
                "page_id": p.id,
                "snippet": r.snip,
                "image_url": p.image_path if p.image_path.startswith("http") else f"/{p.image_path}",
                "source_name": p.source_name,
            }
        )
    return results


@app.get("/api/review/next")
def next_review(db: Session = Depends(get_db), user: Optional[User] = Depends(get_current_user)):
    user = require_user(user)
    page = (
        db.query(Page)
        .filter(Page.user_id == user.id)
        .order_by(Page.uncertainty_score.desc(), Page.created_at.desc())
        .first()
    )
    if not page:
        return JSONResponse({"message": "No pages yet"}, status_code=404)
    return {
        "page_id": page.id,
        "image_url": page.image_path if page.image_path.startswith("http") else f"/{page.image_path}",
        "recognized_text": page.tuned_text or page.raw_text or "",
        "confidence": page.confidence,
    }


@app.post("/api/review/{page_id}/correct")
def submit_correction(
    page_id: int,
    corrected_text: str = Form(...),
    mode: str = Form("type"),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    user = require_user(user)
    page = db.query(Page).filter(Page.id == page_id, Page.user_id == user.id).first()
    if not page:
        raise HTTPException(404, "Page not found")
    corr = Correction(
        user_id=user.id,
        page_id=page.id,
        original_text=page.tuned_text or page.raw_text,
        corrected_text=corrected_text,
        accepted_by_voice=1 if mode == "voice" else 0,
    )
    db.add(corr)
    page.tuned_text = corrected_text
    page.uncertainty_score = max(0, page.uncertainty_score - 0.25)

    for tok in corrected_text.split():
        tok = tok.strip().lower()
        if len(tok) < 3:
            continue
        lex = db.query(UserLexicon).filter(UserLexicon.user_id == user.id, UserLexicon.token == tok).first()
        if lex:
            lex.weight += 1
        else:
            db.add(UserLexicon(user_id=user.id, token=tok, weight=1))

    db.commit()
    with engine.connect() as conn:
        sync_search_index(conn, page)
        conn.commit()
    return {"status": "ok", "new_uncertainty": page.uncertainty_score}


@app.get("/api/model/export")
def export_model(db: Session = Depends(get_db), user: Optional[User] = Depends(get_current_user)):
    user = require_user(user)
    corrections = db.query(Correction).filter(Correction.user_id == user.id).all()
    lexicon = db.query(UserLexicon).filter(UserLexicon.user_id == user.id).all()
    payload = {
        "user": {"id": user.id, "email": user.email, "name": user.name},
        "exported_at": datetime.utcnow().isoformat(),
        "corrections": [
            {"page_id": c.page_id, "original": c.original_text, "corrected": c.corrected_text, "voice": bool(c.accepted_by_voice)}
            for c in corrections
        ],
        "lexicon": [{"token": l.token, "weight": l.weight} for l in lexicon],
    }
    export_file = EXPORT_DIR / f"model_user_{user.id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    export_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return FileResponse(str(export_file), media_type="application/json", filename=export_file.name)


@app.get("/health")
def health():
    return {"ok": True}
