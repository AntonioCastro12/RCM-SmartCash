from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

CameraKind = Literal["usb", "http", "rtsp"]
CameraState = Literal["disconnected", "connecting", "connected", "reconnecting"]


class CameraConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: CameraKind
    source: Annotated[int, Field(strict=True, ge=0)] | str

    @model_validator(mode="after")
    def validate_source(self):
        if self.kind == "usb":
            if not isinstance(self.source, int):
                raise ValueError("La cámara USB requiere un índice entero mayor o igual a 0.")
            return self

        expected = {"http", "https"} if self.kind == "http" else {"rtsp"}
        if not isinstance(self.source, str) or any(char.isspace() for char in self.source):
            raise ValueError("Indica una URL de cámara válida.")
        try:
            url = urlsplit(self.source)
            valid = url.scheme in expected and bool(url.hostname) and url.port != 0
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("El protocolo o la dirección de la cámara no son válidos.")
        return self


class Resolution(BaseModel):
    width: int
    height: int


class CameraStatus(BaseModel):
    state: CameraState
    kind: CameraKind | None = None
    resolution: Resolution | None = None
    fps: float | None = None
    error: str | None = None
