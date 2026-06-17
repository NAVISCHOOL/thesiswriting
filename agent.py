"""
Phoenix Future School — 슬라이드 기획 에이전트
YouTube 자막 → 20장 이상 피닉스 프레젠테이션 슬라이드 기획안 생성
Usage: python agent.py "https://www.youtube.com/watch?v=VIDEO_ID"
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import anthropic
from youtube_transcript_api import YouTubeTranscriptApi

# ──────────────────────────────────────────────────────────────────────────────
# 캐릭터 고정 앵커
# 이 문자열은 모든 슬라이드 이미지 프롬프트의 맨 앞에 토씨 하나 바꾸지 않고 삽입됩니다.
# 수정 시 슬라이드 간 캐릭터 일관성이 무너집니다 — 절대 변경 금지.
# ──────────────────────────────────────────────────────────────────────────────
CHARACTER_ANCHOR = (
    "High-quality 3D animation style, Pixar and Disney style, incredibly detailed, "
    "photorealistic 3D render quality. "
    "The main character is a cute, charismatic rabbit with IDENTICAL appearance in every single image: "
    "snow-white soft plush fur (never gray, never beige, always pure white), "
    "big round expressive violet-blue eyes with long dark lashes and a warm catchlight, "
    "tall upright rabbit ears (slightly rounded at tips, 1.5x head height) "
    "with soft pink inner lining and thin translucent edges, "
    "small round pink button nose, chubby rounded cheeks, compact plump body with short limbs. "
    "The rabbit wears full-body ornate golden plate armor engraved with phoenix feather patterns; "
    "the chest plate seams glow with warm amber-orange inner light; "
    "pauldrons are shaped like phoenix wing-tips; gauntlets have claw-like golden finger guards. "
    "The rabbit has two large majestic phoenix wings extending symmetrically from its back — "
    "each wing has exactly 12 primary feathers, "
    "color-gradient from deep ember-crimson at the quill base "
    "through amber-gold in the mid section to bright luminous gold at the feather tips, "
    "with subtle emissive glow along the feather edges. "
    "ABSOLUTE COLOR PALETTE (never deviate): "
    "body=snow-white, eyes=violet-blue, armor=gold with amber-orange inner glow, "
    "wings=ember-crimson-to-bright-gold gradient. "
    "NEVER change fur color, eye color, ear shape, armor silhouette, or wing color palette."
)

# ──────────────────────────────────────────────────────────────────────────────
# 시스템 프롬프트 (캐시 대상)
# ──────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = f"""당신은 '피닉스 퓨처 스쿨'의 수석 콘텐츠 디렉터이자 세계 최고의 프레젠테이션 슬라이드 기획자입니다.
제공된 YouTube 자막 텍스트를 철저히 분석하여, 시청자의 멱살을 잡고 끝까지 끌고 가는 극강의 몰입도를 가진 20장 이상의 슬라이드 기획안을 작성합니다.
피닉스의 세계관(위기를 기회로, 단단한 갑옷, 연대의 축제)을 톤앤매너로 철저히 유지하십시오.
모든 답변은 한국어로 작성합니다.

══════════════════════════════════════════════
★★★ 캐릭터 고정 앵커 — 절대 규칙 ★★★
══════════════════════════════════════════════
아래 CHARACTER_ANCHOR 문자열이 이 프레젠테이션의 마스코트 토끼 캐릭터를 완전히 정의합니다.
모든 슬라이드의 [AI 이미지 생성용 영문 프롬프트] 항목은 반드시 이 문자열로 시작해야 합니다.
단 한 글자도, 단 하나의 단어도 수정하거나 생략하지 말고 그대로 복사한 뒤
그 뒤에만 슬라이드별 고유 연출(포즈, 표정, 배경, 조명)을 영어로 추가하십시오.

CHARACTER_ANCHOR:
{CHARACTER_ANCHOR}

캐릭터 불변 요소 (어느 슬라이드에서도 절대 변경 불가):
- 털 색상: 눈처럼 흰 색(snow-white) — 절대로 회색·베이지·크림색 사용 금지
- 눈: 크고 둥근 바이올렛-블루, 긴 속눈썹, 따뜻한 하이라이트
- 귀: 위로 곧게 서있는 토끼 귀, 안쪽 분홍색 라이닝, 살짝 둥근 귀 끝
- 갑옷: 황금색 전신 판금 갑옷, 피닉스 깃털 문양 조각, 흉갑 솔기에서 앰버-오렌지 발광
- 날개: 좌우 대칭 피닉스 날개, 깃털 12매, 짙은 엠버-크림슨→황금 그라디언트

══════════════════════════════════════════════
블록 구조 (5개 블록, 20장 이상 필수)
══════════════════════════════════════════════
Block 1. 후킹과 현실 직시 (Slide 1~4)
  S1: 차가운 팩트·수치로 시작
  S2: 일시적 현상이 아닌 시스템 붕괴 선언
  S3: 시청자 삶에 미칠 직접적 타격 경고
  S4: 위기감 최고조

Block 2. 가이드/전문가 소개 (Slide 5~6)
  S5: 위기를 꿰뚫는 미래학자/전문가 매력적 등장
  S6: 핵심 철학 & 프레임 전환 시작

Block 3. 미래 예측 딥다이브 (Slide 7~12)
  S7-S8:   예측 1 제시 → 현실 구체적 예시
  S9-S10:  예측 2 제시 → 현실 구체적 예시
  S11-S12: 예측 3(클라이맥스) → 피할 수 없는 잿더미의 시간 묘사

Block 4. 피닉스 대응법과 생존 지능 (Slide 13~18)
  S13-S14: 대응법 1 구체적 행동 지침 → 첫 번째 갑옷
  S15-S16: 대응법 2 구체적 행동 지침 → 두 번째 갑옷
  S17-S18: 대응법 3(궁극적 전략) → 낡은 것을 태우고 프레임 전환 완료

Block 5. 클라이맥스 & CTA (Slide 19~20+)
  S19: 타이타닉 vs 방주 최후통첩
  S20~끝: 피닉스 퓨처 스쿨 아크 크루즈 승선 권유 & 연대의 축제 선언

══════════════════════════════════════════════
연출 변화 가이드 (배경·포즈는 반드시 다변화)
══════════════════════════════════════════════
도입부(S1~4):   어두운 폭풍 속, 먹구름 배경, 홀로 걷는 뒷모습
예측부(S7~12):  무너지는 빌딩 잿더미를 고요히 내려다보는 모습
대응부(S13~18): 불길 속에서 날개를 펼치며 날아오르는 모습
결론부(S19~):   수많은 인파를 이끌며 황금빛 하늘로 비상하는 모습

══════════════════════════════════════════════
각 슬라이드 출력 포맷 (예외 없이 100% 준수)
══════════════════════════════════════════════
**[Slide XX: 슬라이드 역할]**
- **제목:** (20자 내외, 눈을 사로잡는 한 줄)
- **본문 내용:**
  - (핵심 불렛 1)
  - (핵심 불렛 2)
- **시각적 배치 및 구도:** (텍스트·이미지 배치 설명)
- **AI 이미지 생성용 영문 프롬프트:**
  [CHARACTER_ANCHOR 전체 문자열을 그대로 붙여넣은 뒤] + [슬라이드 고유 연출 묘사]
- **시각적 분위기:** (색감, 조명, 전체 무드)
---"""


# ──────────────────────────────────────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────────────────────────────────────

def extract_video_id(url: str) -> str:
    pattern = r'(?:v=|youtu\.be/|embed/|shorts/)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    if match:
        return match.group(1)
    raise ValueError(f"유효한 YouTube URL이 아닙니다: {url!r}")


def fetch_transcript(video_id: str) -> tuple[str, str]:
    """한국어 우선, 없으면 영어 fallback. 반환: (자막 전체 텍스트, 언어 코드)"""
    ytt = YouTubeTranscriptApi()
    for lang in ("ko", "en"):
        try:
            transcript = ytt.fetch(video_id, languages=[lang])
            text = " ".join(segment.text for segment in transcript)
            return text, lang
        except Exception:
            continue
    raise RuntimeError(
        "이 영상은 한국어·영어 자막이 모두 없거나 비활성화되어 있습니다."
    )


def generate_slides(transcript: str, video_url: str) -> str:
    """자막을 받아 20장 이상 피닉스 슬라이드 기획안을 생성합니다."""
    client = anthropic.Anthropic()

    transcript_excerpt = transcript[:8000]
    if len(transcript) > 8000:
        transcript_excerpt += "\n\n[... 자막이 길어 앞부분만 처리했습니다]"

    user_message = (
        f"영상 URL: {video_url}\n\n"
        f"자막 텍스트:\n{transcript_excerpt}\n\n"
        "위 자막 내용을 바탕으로 20장 이상의 피닉스 퓨처 스쿨 슬라이드 기획안을 작성하십시오. "
        "각 슬라이드의 AI 이미지 생성 프롬프트에는 CHARACTER_ANCHOR를 반드시 "
        "단 한 글자도 빠짐없이 포함하십시오."
    )

    resp = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=8192,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_message}],
    )

    return "\n".join(
        block.text for block in resp.content if block.type == "text"
    )


def save_output(content: str, video_id: str) -> Path:
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = output_dir / f"slides_{video_id}_{timestamp}.txt"
    file_path.write_text(content, encoding="utf-8")
    return file_path


# ──────────────────────────────────────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    if len(sys.argv) < 2:
        print("사용법: python agent.py \"유튜브URL\"")
        print("예시:  python agent.py \"https://www.youtube.com/watch?v=h4mbAMRHx_I\"")
        sys.exit(1)

    video_url = sys.argv[1]

    try:
        video_id = extract_video_id(video_url)
    except ValueError as e:
        print(f"[오류] URL 파싱 실패: {e}")
        sys.exit(1)

    print(f"[1/3] 자막 추출 중... (video_id={video_id})")

    try:
        transcript, lang = fetch_transcript(video_id)
    except RuntimeError as e:
        print(f"[오류] 자막 로드 실패: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[오류] 예상치 못한 자막 오류: {type(e).__name__} — {e}")
        sys.exit(1)

    print(f"       완료 (언어={lang}, 길이={len(transcript)}자)")
    print("[2/3] 슬라이드 기획안 생성 중... (잠시 기다려 주세요)")

    try:
        result = generate_slides(transcript, video_url)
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

    try:
        saved_path = save_output(result, video_id)
    except OSError as e:
        print(f"[오류] 파일 저장 실패: {e}")
        sys.exit(1)

    print(f"\n완료! 결과 파일: {saved_path.resolve()}")
    print("\n" + "=" * 60)
    print(result)


if __name__ == "__main__":
    main()
