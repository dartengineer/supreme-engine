"""Serves files from local storage through signed, expiring links: the local stand-in for S3 presigned URLs.

The link itself is the permission (like a presigned URL), so no login header is needed; it only works until
it expires and only for the exact key and filename it was signed for. With STORAGE_BACKEND=s3 this route is
unused (downloads go straight to S3) and returns 404.
"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.config import settings
from app.services import storage

router = APIRouter(prefix="/files", tags=["files"], include_in_schema=False)

MEDIA_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@router.get("/{key:path}")
def get_file(key: str, expires: int, filename: str, sig: str):
    if settings.storage_backend != "local":
        raise HTTPException(status_code=404, detail="Not found")
    if not storage.verify_local_link(key, expires, filename, sig):
        raise HTTPException(status_code=403, detail="This download link is invalid or has expired")
    local = storage.get_storage()
    try:
        path = local.path(key)
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    media_type = MEDIA_TYPES.get(path.suffix.lstrip("."), "application/octet-stream")
    return FileResponse(path, media_type=media_type, filename=filename)
