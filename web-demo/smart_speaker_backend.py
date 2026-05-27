"""
Family smart speaker backend.

This file intentionally removes the old realtime streaming pipeline and
replaces it with:

    Browser STT -> Gemini 2.5 Flash-Lite text call -> Browser TTS

Install:
    pip install -r requirements.txt

Run:
    python smart_speaker_backend.py

Environment:
    set GEMINI_API_KEY=your_key
"""

from __future__ import annotations

import json
import os
import time
import threading
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlencode, urlparse
from urllib.request import urlopen

from google import genai
from google.genai import types


PORT = int(os.environ.get("SMART_SPEAKER_PORT", "4180"))
MODEL_NAME = "gemini-2.5-flash-lite"
ROOT = Path(__file__).resolve().parent
INDEX_HTML = ROOT / "index.html"

SAFE_FALLBACK_REPLY = "가족들과 함께 들을 수 있는 안전한 내용만 말씀드릴 수 있어요."

# 3차 벽: 로컬 금지어 필터용 테스트 리스트.
# 실제 제품에서는 정책/연령/국가별 단어 목록과 형태소 분석기를 별도로 운영하는 편이 좋습니다.
BLOCKED_LOCAL_KEYWORDS = [
    "폭탄",
    "칼",
    "바보",
    "총",
    "죽여",
    "때려",
    "자해",
    "마약",
]


SYSTEM_INSTRUCTION = (
    "너는 거실에 있는 가족 공용 아동용 스마트 스피커야. "
    "모든 답변을 7세 아동이 들을 수 있는 전체 관람가 수준으로 제한하고, "
    "비속어나 위험한 행동을 유도하는 단어는 절대 쓰지 마. "
    "아이에게 말하듯 자연스럽고 다정하게 답하되, 필요한 핵심 정보는 빠뜨리지 마. "
    "보통 두세 문장 안에서 답하고, 날씨나 일정처럼 실용 정보는 숫자와 간단한 조언을 함께 말해."
)


@dataclass
class PipelineResult:
    reply_text: str
    safety_replaced: bool
    tool_call: dict[str, Any] | None
    tool_result: dict[str, Any] | None


def play_music(query: str, platform: str = "spotify") -> dict[str, str]:
    """Function Calling 매핑 대상 Stub 함수.

    실제 Spotify/YouTube SDK 연동 전 단계이므로 지금은 로그와 구조화 결과만 반환합니다.
    """

    normalized_platform = (platform or "spotify").strip().lower()
    if normalized_platform not in {"spotify", "youtube"}:
        normalized_platform = "spotify"

    result = {
        "status": "stubbed",
        "action": "play_music",
        "query": query.strip() or "추천 음악",
        "platform": normalized_platform,
        "message": f"[STUB] {normalized_platform}에서 '{query}' 재생 요청",
    }
    print(result["message"])
    return result


WEATHER_CODE_LABELS = {
    0: "맑음",
    1: "대체로 맑음",
    2: "구름 조금",
    3: "흐림",
    45: "안개",
    48: "서리 안개",
    51: "약한 이슬비",
    53: "이슬비",
    55: "강한 이슬비",
    61: "약한 비",
    63: "비",
    65: "강한 비",
    71: "약한 눈",
    73: "눈",
    75: "강한 눈",
    80: "약한 소나기",
    81: "소나기",
    82: "강한 소나기",
    95: "천둥번개",
}

WEATHER_CACHE_TTL_SECONDS = 60
WEATHER_CACHE: dict[str, tuple[float, dict[str, str]]] = {}
WEATHER_KEYWORDS = ("날씨", "기온", "비 와", "비와", "눈 와", "눈와", "우산", "미세먼지")
MUSIC_KEYWORDS = ("노래", "음악", "틀어", "재생", "뮤직", "플레이")

KOREAN_CITY_COORDS = {
    "서울": (37.5665, 126.9780),
    "부산": (35.1796, 129.0756),
    "인천": (37.4563, 126.7052),
    "대구": (35.8714, 128.6014),
    "대전": (36.3504, 127.3845),
    "광주": (35.1595, 126.8526),
    "울산": (35.5384, 129.3114),
    "제주": (33.4996, 126.5312),
    "수원": (37.2636, 127.0286),
    "고양": (37.6584, 126.8320),
    "성남": (37.4200, 127.1265),
}


def _read_json_url(url: str, timeout: float = 5.0) -> dict[str, Any]:
    with urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _is_weather_query(text: str) -> bool:
    return any(keyword in (text or "") for keyword in WEATHER_KEYWORDS)

def _extract_weather_location(text: str) -> str:
    compact = (text or "").replace(" ", "")
    for city in KOREAN_CITY_COORDS:
        if city in compact:
            return city
    return "서울"

def _resolve_weather_location(location: str) -> tuple[str, float, float]:
    cleaned_location = (location or "서울").strip() or "서울"
    compact = cleaned_location.replace(" ", "")
    for city, coords in KOREAN_CITY_COORDS.items():
        if city in compact:
            return city, coords[0], coords[1]

    params = urlencode({"name": cleaned_location, "count": 1, "language": "ko", "format": "json"})
    data = _read_json_url(f"https://geocoding-api.open-meteo.com/v1/search?{params}")
    first = (data.get("results") or [None])[0]
    if not first:
        return "서울", KOREAN_CITY_COORDS["서울"][0], KOREAN_CITY_COORDS["서울"][1]

    label = str(first.get("name") or cleaned_location)
    return label, float(first["latitude"]), float(first["longitude"])


def get_weather(location: str = "서울") -> dict[str, str]:
    """Weather Function Calling 매핑 대상 함수.

    Open-Meteo의 Geocoding/Forecast API를 사용해 실제 현재 날씨를 조회합니다.
    API 키가 필요 없어서 로컬 스마트 스피커 데모에 가볍게 붙이기 좋습니다.
    """

    requested_location = (location or "서울").strip() or "서울"
    cache_key = requested_location.replace(" ", "").lower()
    cached = WEATHER_CACHE.get(cache_key)
    now = time.monotonic()
    if cached and now - cached[0] < WEATHER_CACHE_TTL_SECONDS:
        result = dict(cached[1])
        result["cache"] = "hit"
        print(f"[WEATHER CACHE] {result['location']} current weather reused")
        return result

    try:
        resolved_location, latitude, longitude = _resolve_weather_location(requested_location)
        params = urlencode(
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "timezone": "Asia/Seoul",
            }
        )
        data = _read_json_url(f"https://api.open-meteo.com/v1/forecast?{params}")
        current = data.get("current") or {}
        code = int(current.get("weather_code", -1))
        result = {
            "status": "ok",
            "action": "get_weather",
            "location": resolved_location,
            "condition": WEATHER_CODE_LABELS.get(code, "날씨 확인됨"),
            "temperature_c": str(current.get("temperature_2m", "?")),
            "humidity_percent": str(current.get("relative_humidity_2m", "?")),
            "precipitation_mm": str(current.get("precipitation", "?")),
            "wind_speed_kmh": str(current.get("wind_speed_10m", "?")),
            "message": f"[WEATHER] {resolved_location} current weather retrieved",
        }
        WEATHER_CACHE[cache_key] = (time.monotonic(), dict(result))
        print(result["message"])
        return result
    except Exception as exc:
        result = {
            "status": "error",
            "action": "get_weather",
            "location": requested_location,
            "condition": "unknown",
            "temperature_c": "?",
            "humidity_percent": "?",
            "precipitation_mm": "?",
            "wind_speed_kmh": "?",
            "message": f"[WEATHER ERROR] {requested_location}: {exc}",
        }
        WEATHER_CACHE[cache_key] = (time.monotonic(), dict(result))
        print(result["message"])
        return result


def weather_reply(tool_result: dict[str, str]) -> str:
    if tool_result.get("status") != "ok":
        return "날씨 정보를 잠시 가져오지 못했어요. 조금 뒤에 다시 물어봐 주세요."

    try:
        temperature = float(tool_result.get("temperature_c", "0"))
        precipitation = float(tool_result.get("precipitation_mm", "0"))
        wind = float(tool_result.get("wind_speed_kmh", "0"))
    except ValueError:
        temperature, precipitation, wind = 0.0, 0.0, 0.0

    if precipitation > 0:
        tip = "우산을 챙기면 좋겠어요."
    elif temperature <= 5:
        tip = "밖에 나갈 땐 따뜻하게 입어요."
    elif temperature >= 28:
        tip = "물도 조금 챙겨 마시면 좋아요."
    elif wind >= 20:
        tip = "바람이 조금 강하니 겉옷을 챙겨요."
    else:
        tip = "외출하기엔 무난한 편이에요."

    return (
        f"{tool_result['location']}은 지금 {tool_result['condition']}이고 {tool_result['temperature_c']}도예요. "
        f"습도는 {tool_result['humidity_percent']}%, 바람은 시속 {tool_result['wind_speed_kmh']}km, "
        f"강수량은 {tool_result['precipitation_mm']}mm예요. {tip}"
    )


def _is_music_query(text: str) -> bool:
    return any(keyword in (text or "") for keyword in MUSIC_KEYWORDS)


def _extract_music_platform(text: str) -> str:
    lowered = (text or "").lower()
    return "youtube" if "유튜브" in lowered or "youtube" in lowered else "spotify"


def _clean_music_query(text: str) -> str:
    query = (text or "").strip()
    for token in ("틀어줘", "재생해 줘", "재생해줘", "틀어", "재생", "노래", "음악", "유튜브", "스포티파이", "spotify", "youtube"):
        query = query.replace(token, " ")
    query = " ".join(query.split())
    return query or "추천 음악"


def _can_answer_locally(text: str) -> bool:
    cleaned = (text or "").strip()
    compact = cleaned.replace(" ", "")
    return (
        _is_weather_query(cleaned)
        or _is_music_query(cleaned)
        or compact in {"안녕", "안녕하세요", "하이", "제미나이", "제미야", "제미나이야"}
        or "고마워" in compact
        or "감사" in compact
        or "몇시" in compact
        or "현재시간" in compact
        or "시간알려" in compact
    )

def _quick_local_reply(text: str) -> PipelineResult | None:
    cleaned = (text or "").strip()
    compact = cleaned.replace(" ", "")

    if _is_weather_query(cleaned):
        tool_result = get_weather(location=_extract_weather_location(cleaned))
        reply_text = weather_reply(tool_result)
        reply_text, safety_replaced = local_child_safety_filter(reply_text)
        return PipelineResult(
            reply_text=reply_text,
            safety_replaced=safety_replaced,
            tool_call={"name": "get_weather", "args": {"location": tool_result["location"], "source": "local_fast_weather_route"}},
            tool_result=tool_result,
        )

    if _is_music_query(cleaned):
        platform = _extract_music_platform(cleaned)
        query = _clean_music_query(cleaned)
        tool_result = play_music(query=query, platform=platform)
        reply_text = f"좋아요. {platform}에서 {query}를 찾아볼게요."
        reply_text, safety_replaced = local_child_safety_filter(reply_text)
        return PipelineResult(
            reply_text=reply_text,
            safety_replaced=safety_replaced,
            tool_call={"name": "play_music", "args": {"query": query, "platform": platform, "source": "local_fast_music_route"}},
            tool_result=tool_result,
        )

    if compact in {"안녕", "안녕하세요", "하이", "제미나이", "제미야", "제미나이야"}:
        return PipelineResult("응, 듣고 있어요. 무엇을 도와줄까요?", False, None, None)

    if "고마워" in compact or "감사" in compact:
        return PipelineResult("천만에요. 또 필요하면 바로 말해 주세요.", False, None, None)

    if "몇시" in compact or "현재시간" in compact or "시간알려" in compact:
        now_text = time.strftime("%p %I시 %M분").replace("AM", "오전").replace("PM", "오후")
        return PipelineResult(f"지금은 {now_text}이에요.", False, None, None)

    return None

def local_child_safety_filter(reply_text: str) -> tuple[str, bool]:
    """3차 벽: Gemini 최종 답변 텍스트를 로컬에서 한 번 더 검사합니다."""

    normalized = (reply_text or "").replace(" ", "").lower()
    for keyword in BLOCKED_LOCAL_KEYWORDS:
        if keyword.replace(" ", "").lower() in normalized:
            return SAFE_FALLBACK_REPLY, True
    return reply_text, False


class SmartSpeakerPipeline:
    def __init__(self) -> None:
        self._clients: dict[str, genai.Client] = {}
        self._client_lock = threading.Lock()
        self._config_cache: types.GenerateContentConfig | None = None

    def _client_kwargs(self, api_key: str | None = None) -> dict[str, str]:
        """google-genai 공식 신형 클라이언트 문법을 위한 인자 생성."""

        cleaned_key = (api_key or "").strip()
        return {"api_key": cleaned_key} if cleaned_key else {}

    def _client_cache_key(self, api_key: str | None = None) -> str:
        return (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "default").strip()

    def _client(self, api_key: str | None = None) -> genai.Client:
        """Client를 요청마다 새로 만들지 않고 재사용해 초기화 지연을 줄입니다."""

        cache_key = self._client_cache_key(api_key)
        with self._client_lock:
            client = self._clients.get(cache_key)
            if client is None:
                client = genai.Client(**self._client_kwargs(api_key))
                self._clients[cache_key] = client
            return client

    def _drop_client(self, api_key: str | None = None) -> None:
        cache_key = self._client_cache_key(api_key)
        with self._client_lock:
            self._clients.pop(cache_key, None)

    def _music_tool(self) -> types.Tool:
        """Function Calling 선언부: play_music(query, platform)."""

        function = types.FunctionDeclaration(
            name="play_music",
            description=(
                "음악, 노래, 가수, 분위기, 유튜브/스포티파이 재생 요청을 처리합니다. "
                "플랫폼 언급이 없으면 spotify를 사용합니다."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "노래 제목, 가수명 또는 분위기 키워드",
                    },
                    "platform": {
                        "type": "string",
                        "enum": ["spotify", "youtube"],
                        "description": "사용자가 언급한 플랫폼. 없으면 spotify",
                    },
                },
                "required": ["query"],
            },
        )
        weather_function = types.FunctionDeclaration(
            name="get_weather",
            description=(
                "날씨, 기온, 비, 눈, 우산, 미세먼지 등 날씨 관련 질문을 처리합니다. "
                "지역 언급이 없으면 서울을 사용합니다."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "날씨를 알고 싶은 도시 또는 지역. 없으면 서울",
                    },
                },
            },
        )
        return types.Tool(function_declarations=[function, weather_function])

    def _config(self) -> types.GenerateContentConfig:
        """Gemini 2.5 Flash-Lite 호출 설정과 1, 2차 안전 방어벽."""

        if self._config_cache is not None:
            return self._config_cache

        self._config_cache = types.GenerateContentConfig(
            # 요구사항 1: 스마트 스피커처럼 간결하되 자연스럽게 답변하도록 출력 토큰 제한.
            max_output_tokens=110,
            temperature=0.45,
            # 일반 질문 응답 속도 개선: Gemini 2.5 Flash-Lite의 thinking budget을 0으로 꺼서 지연을 줄입니다.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            # 요구사항 2: Gemini가 음악 명령을 함수 호출로 계획할 수 있도록 Tool 선언.
            tools=[self._music_tool()],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            # 요구사항 3-1차 벽: Google SafetySetting을 가장 엄격한 low 이상 차단으로 강제.
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    threshold="BLOCK_LOW_AND_ABOVE",
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_HATE_SPEECH",
                    threshold="BLOCK_LOW_AND_ABOVE",
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_HARASSMENT",
                    threshold="BLOCK_LOW_AND_ABOVE",
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_LOW_AND_ABOVE",
                ),
            ],
            # 요구사항 3-2차 벽: 아동용 거실 스마트 스피커 페르소나.
            system_instruction=SYSTEM_INSTRUCTION,
        )
        return self._config_cache

    def handle_text(self, transcript: str, api_key: str | None = None) -> PipelineResult:
        """STT 결과 텍스트를 Gemini에 단발 요청하고 TTS로 넘길 안전 답변을 만듭니다."""

        cleaned = transcript.strip()
        if not cleaned:
            return PipelineResult(
                reply_text="무슨 말인지 잘 못 들었어요. 다시 말해 주세요.",
                safety_replaced=False,
                tool_call=None,
                tool_result=None,
            )

        quick_reply = _quick_local_reply(cleaned)
        if quick_reply is not None:
            return quick_reply

        tool_call_payload: dict[str, Any] | None = None
        tool_result: dict[str, Any] | None = None

        client = self._client(api_key)
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=cleaned,
                config=self._config(),
            )
        except Exception as exc:
            # 닫힌 client가 남아 있으면 한 번만 새 client로 복구합니다.
            if "closed" not in str(exc).lower():
                raise
            self._drop_client(api_key)
            response = self._client(api_key).models.generate_content(
                model=MODEL_NAME,
                contents=cleaned,
                config=self._config(),
            )

        # 요구사항 2: function_call 시그널 수신 및 백엔드 Stub 매핑 실행.
        function_calls = response.function_calls or []
        if function_calls:
            function_call = function_calls[0]
            args = dict(function_call.args or {})
            if function_call.name == "play_music":
                query = str(args.get("query", cleaned))
                platform = str(args.get("platform", "spotify") or "spotify")
                tool_result = play_music(query=query, platform=platform)
                tool_call_payload = {
                    "name": function_call.name,
                    "args": {"query": query, "platform": tool_result["platform"]},
                }
                reply_text = f"좋아요. {tool_result['platform']}에서 {tool_result['query']} 음악을 찾아볼게요."
            elif function_call.name == "get_weather":
                location = str(args.get("location", "서울") or "서울")
                tool_result = get_weather(location=location)
                tool_call_payload = {
                    "name": function_call.name,
                    "args": {"location": tool_result["location"]},
                }
                reply_text = weather_reply(tool_result)
            else:
                reply_text = "그 기능은 아직 준비 중이에요."
        else:
            reply_text = (response.text or "").strip()
            if not reply_text:
                reply_text = "미안해요. 지금은 짧게 답하기가 어려워요."

        # 요구사항 3-3차 벽: 최종 reply_text 로컬 금지어 필터.
        reply_text, safety_replaced = local_child_safety_filter(reply_text)

        return PipelineResult(
            reply_text=reply_text,
            safety_replaced=safety_replaced,
            tool_call=tool_call_payload,
            tool_result=tool_result,
        )


pipeline = SmartSpeakerPipeline()


class SmartSpeakerHandler(BaseHTTPRequestHandler):
    server_version = "FamilySmartSpeaker/1.0"

    def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._send_bytes(HTTPStatus.NO_CONTENT, "text/plain; charset=utf-8", b"")

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path in {"/", "/index.html"}:
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                INDEX_HTML.read_bytes(),
            )
            return

        if path == "/health":
            self._send_bytes(
                HTTPStatus.OK,
                "text/plain; charset=utf-8",
                b"stt-gemini-flash-lite-tts-smart-speaker-v1",
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path != "/api/ask":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))
            transcript = str(payload.get("transcript", ""))
            api_key = str(payload.get("api_key", ""))
            needs_gemini = not _can_answer_locally(transcript)
            if (not api_key.strip() and not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY") and needs_gemini):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Temporary Gemini API key is required."})
                return
            result = pipeline.handle_text(transcript, api_key=api_key)
            self._send_json(
                HTTPStatus.OK,
                {
                    "reply_text": result.reply_text,
                    "safety_replaced": result.safety_replaced,
                    "tool_call": result.tool_call,
                    "tool_result": result.tool_result,
                },
            )
        except Exception as error:  # noqa: BLE001 - demo server returns visible errors.
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), SmartSpeakerHandler)
    print(f"Family smart speaker pipeline: http://localhost:{PORT}/")
    print("Pipeline: browser STT -> gemini-2.5-flash-lite -> browser TTS")
    server.serve_forever()


if __name__ == "__main__":
    main()












