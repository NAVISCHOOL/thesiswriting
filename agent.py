"""
YouTube 자막 추출 + 콘텐츠 변환 에이전트
Usage: python agent.py "https://www.youtube.com/watch?v=VIDEO_ID"
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import anthropic
from youtube_transcript_api import YouTubeTranscriptApi

# ──────────────────────────────────────────
# 시스템 프롬프트 (캐시 대상 — 안정적인 부분)
# ──────────────────────────────────────────
SYSTEM_PROMPT = """당신은 YouTube 콘텐츠 전문 에디터입니다.
사용자가 제공하는 자막 텍스트를 분석하여 아래 세 가지 결과물을 **반드시 순서대로, 구분자를 정확히 지켜서** 출력합니다.

=== 출력 형식 ===

[핵심 요약]
(500자 이내의 핵심 요약)

[숏츠 대본]
(60초 분량 대본. 훅(0~5초) → 본론(5~50초) → CTA(50~60초) 구조. 각 구간을 레이블로 표시)

[네이버 블로그 SEO 초안]
(SEO를 고려한 블로그 글. 제목·소제목·본문·해시태그 포함. 약 800~1200자)

=== 작성 원칙 ===
- 핵심 요약은 반드시 500자 이내
- 숏츠 대본은 발화 속도 기준 60초(약 180~220 음절/초)
- 블로그 글은 네이버 SEO에 최적화 (키워드 자연 삽입, 가독성 구조)
- 모든 출력은 한국어"""

# ──────────────────────────────────────────
# 유틸리티 함수
# ──────────────────────────────────────────

def extract_video_id(url: str) -> str:
    """YouTube URL에서 video ID(11자)를 추출합니다."""
    pattern = r'(?:v=|youtu\.be/|embed/|shorts/)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    if match:
        return match.group(1)
    raise ValueError(f"유효한 YouTube URL이 아닙니다: {url!r}")


def fetch_transcript(video_id: str) -> tuple[str, str]:
    """
    자막을 가져옵니다.
    한국어 우선, 없으면 영어 fallback.
    반환: (자막 전체 텍스트, 사용된 언어 코드)
    """
    ytt = YouTubeTranscriptApi()

    for lang in ("ko", "en"):
        try:
            transcript = ytt.fetch(video_id, languages=[lang])
            text = " ".join(segment.text for segment in transcript)
            return text, lang
        except Exception:
            continue

    raise RuntimeError(
        "자막을 불러올 수 없습니다. "
        "이 영상은 한국어·영어 자막이 모두 없거나 비활성화되어 있습니다."
    )


def process_with_claude(transcript: str, video_url: str) -> str:
    """
    Claude Opus 4.8 로 자막을 처리해 세 가지 콘텐츠를 생성합니다.
    시스템 프롬프트에 prompt caching을 적용해 반복 호출 비용을 절감합니다.
    """
    client = anthropic.Anthropic()

    # 자막이 너무 길면 앞부분만 사용 (8000자 제한 — 토큰 절약)
    transcript_excerpt = transcript[:8000]
    if len(transcript) > 8000:
        transcript_excerpt += "\n\n[... 자막이 길어 앞부분만 처리했습니다]"

    user_message = (
        f"영상 URL: {video_url}\n\n"
        f"자막 텍스트:\n{transcript_excerpt}"
    )

    resp = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                # 시스템 프롬프트가 안정적이므로 ephemeral 캐시 적용
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {"role": "user", "content": user_message}
        ],
    )

    # 텍스트 블록만 추출 (thinking 블록 제외)
    text_parts = [
        block.text
        for block in resp.content
        if block.type == "text"
    ]
    return "\n".join(text_parts)


def save_outputs(content: str, video_id: str) -> Path:
    """결과를 output/ 폴더에 UTF-8 txt 파일로 저장합니다."""
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = output_dir / f"{video_id}_{timestamp}.txt"
    file_path.write_text(content, encoding="utf-8")
    return file_path


# ──────────────────────────────────────────
# 메인 엔트리포인트
# ──────────────────────────────────────────

def main() -> None:
    if len(sys.argv) < 2:
        print("사용법: python agent.py \"유튜브URL\"")
        print("예시:  python agent.py \"https://www.youtube.com/watch?v=h4mbAMRHx_I\"")
        sys.exit(1)

    video_url = sys.argv[1]

    # 1. Video ID 추출
    try:
        video_id = extract_video_id(video_url)
    except ValueError as e:
        print(f"[오류] URL 파싱 실패: {e}")
        sys.exit(1)

    print(f"[1/3] 자막 추출 중... (video_id={video_id})")

    # 2. 자막 가져오기
    try:
        transcript, lang = fetch_transcript(video_id)
    except RuntimeError as e:
        print(f"[오류] 자막 로드 실패: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[오류] 예상치 못한 자막 오류: {type(e).__name__} — {e}")
        sys.exit(1)

    print(f"       완료 (언어={lang}, 길이={len(transcript)}자)")
    print("[2/3] Claude API로 콘텐츠 생성 중... (잠시 기다려 주세요)")

    # 3. Claude 처리
    try:
        result = process_with_claude(transcript, video_url)
    except anthropic.AuthenticationError:
        print("[오류] API 인증 실패: ANTHROPIC_API_KEY 환경변수를 확인하세요.")
        sys.exit(1)
    except anthropic.RateLimitError:
        print("[오류] API 사용량 한도 초과: 잠시 후 다시 시도하세요.")
        sys.exit(1)
    except anthropic.BadRequestError as e:
        print(f"[오류] 잘못된 API 요청: {e}")
        sys.exit(1)
    except anthropic.APIConnectionError:
        print("[오류] 네트워크 연결 실패: 인터넷 연결을 확인하세요.")
        sys.exit(1)
    except anthropic.APIStatusError as e:
        print(f"[오류] Claude API 오류 (HTTP {e.status_code}): {e.message}")
        sys.exit(1)

    print("[3/3] 파일 저장 중...")

    # 4. 저장
    try:
        saved_path = save_outputs(result, video_id)
    except OSError as e:
        print(f"[오류] 파일 저장 실패: {e}")
        sys.exit(1)

    print(f"\n완료! 결과 파일: {saved_path.resolve()}")
    print("\n" + "=" * 60)
    print(result)


if __name__ == "__main__":
    main()
