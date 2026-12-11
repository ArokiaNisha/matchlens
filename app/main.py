from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.api.routes import health, router
from app.config import settings
from app.errors import AppError
from app.logging import request_id_var, setup_logging
from app.web.routes import web

log = logging.getLogger("matchlens.http")


def create_app() -> FastAPI:
    setup_logging(settings.log_level)
    app = FastAPI(title="MatchLens", version="0.1.0", description="Evidence-grounded job matching with a reproducible evaluation harness.")
    app.add_middleware(
        SessionMiddleware, secret_key=settings.secret_key, same_site="lax", https_only=settings.cookie_secure, max_age=14 * 86400
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"method": request.method, "path": request.url.path})
            response = JSONResponse({"error": {"code": "internal_error", "message": "Something went wrong.", "request_id": rid}}, status_code=500)
        response.headers["X-Request-ID"] = rid
        log.info("request", extra={"method": request.method, "path": request.url.path, "status": response.status_code,
                                   "duration_ms": int((time.perf_counter() - t0) * 1000)})
        request_id_var.reset(token)
        return response

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        if not request.url.path.startswith("/api") and exc.status == 401:
            return RedirectResponse("/login", status_code=303)
        return JSONResponse(
            {"error": {"code": exc.code, "message": exc.message, "request_id": request_id_var.get()}}, status_code=exc.status
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            {"error": {"code": "validation_error", "message": "Invalid request.", "details": jsonable(exc.errors()), "request_id": request_id_var.get()}},
            status_code=422,
        )

    app.include_router(health)
    app.include_router(router)
    app.include_router(web)
    static = Path(__file__).parent / "web" / "static"
    static.mkdir(exist_ok=True)
    app.mount("/static", StaticFiles(directory=static), name="static")
    return app


def jsonable(errors: list[dict]) -> list[dict]:
    return [{"loc": list(e.get("loc", [])), "msg": str(e.get("msg", ""))} for e in errors]


app = create_app()
