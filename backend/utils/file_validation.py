"""
File upload validation utility.

Validates uploaded files for type, size, and basic integrity
before passing them to the inference engine.
"""

import logging
from typing import Optional, Set

from fastapi import UploadFile

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


async def validate_upload_file(
    file: UploadFile,
    max_size_bytes: int,
    allowed_types: Set[str],
) -> Optional[str]:
    """
    Validate an uploaded file for content type, extension, and size.

    Args:
        file: The uploaded file object.
        max_size_bytes: Maximum allowed file size in bytes.
        allowed_types: Set of allowed MIME types.

    Returns:
        Error message string if validation fails, None if valid.
    """
    if not file.filename:
        return "Filename is required."

    # Extension check
    suffix = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if suffix not in ALLOWED_EXTENSIONS:
        return f"File extension '{suffix}' is not supported. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"

    # Content type check
    if file.content_type and file.content_type not in allowed_types:
        logger.warning(f"Unexpected content type: {file.content_type} for {file.filename}")
        # Don't fail on content type mismatch — some clients send wrong type. Log and continue.

    # Size check (read a chunk to verify)
    chunk = await file.read(max_size_bytes + 1)
    await file.seek(0)

    if len(chunk) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        return f"File size exceeds the maximum allowed size of {max_mb:.0f} MB."

    if len(chunk) < 8:
        return "File is too small to be a valid image."

    return None
