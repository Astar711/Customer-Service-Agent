"""FastAPI 应用 — 客服智能体 HTTP 接口

端点：
  GET  /health  — 健康检查
  POST /chat    — 主聊天接口（文本 + 多模态）
"""
from datetime import datetime, timezone
from typing import Any
import base64

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from service.chat_service import ChatService


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    images: list[str] = Field(default_factory=list, description="Base64 图片列表")
    session_id: str | None = Field(default=None, description="会话ID")
    stream: bool = Field(default=False, description="是否流式响应")


class ChatData(BaseModel):
    answer: str
    session_id: str
    timestamp: int
    images: list[str] = Field(default_factory=list)
    prompt: str = Field(default="", description="检索上下文（供调试使用）")


class ChatResponse(BaseModel):
    code: int
    msg: str
    data: ChatData


app = FastAPI(title="客服智能体 API", version="1.0.0")
chat_service = ChatService()


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理：将内部错误转为标准 JSON 响应，避免暴露 traceback"""
    return JSONResponse(
        status_code=500,
        content={"code": -1, "msg": f"服务内部错误: {str(exc)}", "data": None},
    )


def _validate_images(images: list[str]) -> None:
    """校验图片：数量 ≤3，格式正确，单张 ≤5MB"""
    if len(images) > 3:
        raise HTTPException(status_code=400, detail="images 最多支持 3 张")

    for image in images:
        if not isinstance(image, str) or not image.startswith("data:image/") or ";base64," not in image:
            raise HTTPException(status_code=400, detail="images 必须为 data:image/{png/jpg/jpeg/webp};base64,... 格式")

        try:
            raw = image.split(",", 1)[1]
            decoded = base64.b64decode(raw, validate=True)
            if len(decoded) > 5 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="单张图片不能超过 5MB")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"图片 Base64 解析失败: {str(exc)}") from exc


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest, authorization: str | None = Header(default=None)) -> Any:
    """主聊天接口：接收用户问题，调用 ChatService 返回回答和会话 ID"""
    # 鉴权：必须携带 Bearer Token
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="缺少或无效的 Authorization Bearer Token")

    # 校验图片格式（必须为 data:image/{type};base64,...）
    _validate_images(payload.images)

    # 调用业务层处理问题
    answer, session_id, prompt = chat_service.chat(
        payload.question,
        session_id=payload.session_id,   # 不传则自动创建新会话
        images=payload.images,
    )
    # 优先使用 ChatService 返回的 session_id，其次用请求中的
    resolved_session_id = session_id or payload.session_id or ""

    if payload.images:
        answer = answer.strip()

    # 组装统一响应
    return ChatResponse(
        code=0,
        msg="success",
        data=ChatData(
            answer=answer,
            session_id=resolved_session_id,
            timestamp=int(datetime.now(timezone.utc).timestamp()),
            images=payload.images,
            prompt=prompt or "",
        ),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
