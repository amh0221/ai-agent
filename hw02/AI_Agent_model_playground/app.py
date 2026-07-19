# 라이브러리들 설치
import json
import time
import queue
import threading
from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()  # anthropic API키를 환경변수에서 불러오기

app = Flask(__name__)   # flask 어플리케이션을 생성  __name__은 현제 실행모듈의 이름
client = Anthropic()   # 클라이언트 객체 생성

# 화면에서 선택할 있는 모델 목록설정
MODELS = {
    # haiku 모델
    "haiku": {
        "id": "claude-haiku-4-5",   # 모델 버전
        "name": "Haiku 4.5",   # 모델 이름
        "description": "빠르고 저렴 - 간단한 작업에 적합",  # 모델 설명
    },
    # sonnet 모델
    "sonnet": {
        "id": "claude-sonnet-4-6",  # 모델 버전
        "name": "Sonnet 4.6",   # 모델 이름
        "description": "속도와 성능의 균형 -  범용",  # 모델 설명
    },
    # opus 모델
    "opus": {
        "id": "claude-opus-4-8",  # 모델 버전
        "name": "Opus 4.8",  # 모델 이름
        "description": "최고 성능 - 복잡한 추론에 적합",  # 모델 설명
    },
}

# 모델별 100만 토큰당 가격(달러). 입력/출력 단가가 다름.
# 참고용 예시 값이며, 실제 청구는 Anthropic 콘솔의 최신 요금표 기준으로 확인하는 것을 추천합니다.
PRICING = {
    "haiku": {"input": 1.0, "output": 5.0},     # $1 / $5 per MTok
    "sonnet": {"input": 3.0, "output": 15.0},    # $3 / $15 per MTok
    "opus": {"input": 5.0, "output": 25.0},      # $5 / $25 per MTok
}

# 모델별 응답 차이를 비교하기 위해 세션과 모델 조합별로 히스토리를 나눕니다.
# 전역 딕셔너리 (세션 + 모델 + temperature 조합별 히스토리를 저장)
conversations: dict[str, list] = {}

# 모델별 누적 통계 (호출 횟수, 총 소요시간, 총 입력/출력 토큰)
# /stats 화면에서 평균 응답시간, 평균 토큰, 누적 비용을 계산하는 데 사용됩니다.
model_stats = {
    key: {"calls": 0, "elapsed_total": 0.0, "input_tokens": 0, "output_tokens": 0}
    for key in MODELS
}

# 여러 스레드가 동시에 model_stats를 수정할 수 있으므로, 충돌을 막기 위한 잠금 장치
stats_lock = threading.Lock()


def calc_cost(model_key: str, input_tokens: int, output_tokens: int) -> float:
    """입력/출력 토큰 수와 모델의 단가를 이용해 예상 비용(달러)을 계산합니다."""
    price = PRICING[model_key]
    cost = (input_tokens / 1_000_000) * price["input"] + (output_tokens / 1_000_000) * price["output"]
    return round(cost, 6)


def update_stats(model_key: str, elapsed: float, input_tokens: int, output_tokens: int) -> None:
    """모델별 누적 통계를 갱신합니다. (여러 스레드에서 호출될 수 있어 락으로 보호)"""
    with stats_lock:
        s = model_stats[model_key]
        s["calls"] += 1
        s["elapsed_total"] += elapsed
        s["input_tokens"] += input_tokens
        s["output_tokens"] += output_tokens


# "/"경로로 get요청이 들어옴
@app.route("/")
def index():
    # 요청이 들어오면 templates/index.html를 랜더링해서 반환
    return render_template("index.html", models=MODELS)


def run_one(run_index: int, run_config: dict, user_message: str, session_id: str, q: "queue.Queue"):
    """
    하나의 "run"(모델 + temperature 조합)에 대해 Claude API를 스트리밍 호출하는 함수.
    여러 run을 동시에 비교하기 위해 각 run마다 별도의 스레드에서 이 함수를 실행합니다.
    생성되는 텍스트 조각과 완료 정보는 공유 큐(q)에 담아서 메인 스레드가 SSE로 전송합니다.
    """
    model_key = run_config["model_key"]                       # 이 run이 사용할 모델 키
    temperature = float(run_config.get("temperature", 1.0))   # 이 run의 temperature 값
    max_tokens = int(run_config.get("max_tokens", 1024))      # 이 run의 최대 생성 토큰 수

    # 모델+temperature 조합마다 대화 기록을 따로 유지해서, 같은 모델이라도 temperature가 다르면 별개 대화로 취급
    conv_key = f"{session_id}_{model_key}_{temperature}"
    if conv_key not in conversations:
        conversations[conv_key] = []
    history = conversations[conv_key]
    history.append({"role": "user", "content": user_message})   # 사용자 메세지를 이 run의 히스토리에 추가

    model_id = MODELS[model_key]["id"]   # 내부 키를 실제 Claude 모델 ID로 변환
    start_time = time.time()             # 이 run의 시작 시각 기록
    full_response = ""                   # 이 run에서 누적되는 전체 응답 텍스트

    try:
        # claude API를 스트리밍 모드로 호출
        with client.messages.stream(
            model=model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=history,
        ) as stream:
            for text in stream.text_stream:   # 텍스트 조각이 생성될 때마다
                full_response += text
                # 어떤 run(run_index)에서 온 조각인지 표시해서 큐에 담음 -> 프론트에서 해당 패널에 append
                q.put({
                    "run": run_index,
                    "model_key": model_key,
                    "temperature": temperature,
                    "text": text,
                })

            history.append({"role": "assistant", "content": full_response})   # 완성된 응답을 히스토리에 저장

            elapsed = round(time.time() - start_time, 2)              # 이 run의 총 소요시간
            usage = stream.get_final_message().usage                  # 입력/출력 토큰 사용량
            update_stats(model_key, elapsed, usage.input_tokens, usage.output_tokens)   # 전역 통계에 반영
            cost = calc_cost(model_key, usage.input_tokens, usage.output_tokens)         # 이번 호출의 예상 비용

            # 이 run이 끝났음을 알리는 이벤트 (프론트에서 완료 배지/숫자 표시에 사용)
            q.put({
                "run": run_index,
                "event": "run_done",
                "model_key": model_key,
                "temperature": temperature,
                "elapsed": elapsed,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cost": cost,
            })

    except Exception as e:
        # API 호출 실패(레이트리밋, 타임아웃 등) 시에도 프론트가 멈추지 않도록 에러를 담아 전송
        q.put({
            "run": run_index,
            "event": "run_done",
            "model_key": model_key,
            "temperature": temperature,
            "error": str(e),
        })


# "/compare"에 "POST"요청이 들어오면 실행
@app.route("/compare", methods=["POST"])
def compare():
    """
    같은 질문을 여러 모델/temperature 조합(runs)에 동시에 보내고,
    각 run의 응답을 실시간으로 스트리밍하면서 비교할 수 있게 해주는 엔드포인트.
    """
    data = request.json
    user_message = data["message"]              # 모든 run에 공통으로 보낼 사용자 메세지
    runs = data["runs"]                          # [{model_key, temperature, max_tokens}, ...] 형태의 비교 대상 목록
    session_id = data.get("session_id", "default")

    def generate():
        q: "queue.Queue" = queue.Queue()   # 여러 스레드가 결과를 공유하는 큐

        # run마다 독립적인 스레드를 만들어 동시에 API 호출을 시작 (동시 비교의 핵심)
        threads = [
            threading.Thread(target=run_one, args=(idx, run_config, user_message, session_id, q), daemon=True)
            for idx, run_config in enumerate(runs)
        ]
        for t in threads:
            t.start()

        finished = 0
        while finished < len(runs):   # 모든 run이 끝날 때까지 큐에서 꺼내어 SSE로 전달
            item = q.get()
            if item.get("event") == "run_done":
                finished += 1
            payload = json.dumps(item)   # f-string 안에서 따옴표 중첩을 피하려고 변수로 먼저 분리
            yield f"data: {payload}\n\n"

        # 모든 run이 완료되었음을 알리는 마지막 신호
        yield f"data: {json.dumps({'all_done': True})}\n\n"

    return Response(
        stream_with_context(generate()),
        content_type="text/event-stream",
    )


# "/stats" 주소로 GET 요청이 오면 모델별 누적 통계를 JSON으로 반환
@app.route("/stats")
def stats():
    """모델별 호출 횟수, 평균 응답시간, 평균 토큰, 누적 예상 비용을 계산해서 반환합니다."""
    result = {}
    for key, s in model_stats.items():
        calls = s["calls"]
        avg_elapsed = round(s["elapsed_total"] / calls, 2) if calls else 0          # 평균 응답 시간(초)
        avg_tokens = round((s["input_tokens"] + s["output_tokens"]) / calls, 1) if calls else 0   # 평균 토큰 수
        total_cost = calc_cost(key, s["input_tokens"], s["output_tokens"])          # 누적 예상 비용

        result[key] = {
            "name": MODELS[key]["name"],
            "calls": calls,
            "avg_elapsed": avg_elapsed,
            "avg_tokens": avg_tokens,
            "total_input_tokens": s["input_tokens"],
            "total_output_tokens": s["output_tokens"],
            "total_cost_usd": total_cost,
        }
    return jsonify(result)


# "/reset"에 "POST"요청이 들어오면 실행
@app.route("/reset", methods=["POST"])
def reset():
    """
    특정 세션의 대화 기록을 초기화합니다.
    runs 목록을 넘기면 그 조합들만, 넘기지 않으면 해당 session_id의 모든 대화를 지웁니다.
    """
    data = request.json
    session_id = data.get("session_id", "default")
    runs = data.get("runs")   # [{model_key, temperature}, ...] 형태 (선택 사항)

    if runs:   # 특정 run들만 초기화하고 싶을 때
        for run_config in runs:
            model_key = run_config.get("model_key", "")
            temperature = float(run_config.get("temperature", 1.0))
            conv_key = f"{session_id}_{model_key}_{temperature}"
            conversations.pop(conv_key, None)
    else:   # runs가 없으면 이 세션에 속한 모든 대화 기록을 정리
        for key in list(conversations.keys()):
            if key.startswith(f"{session_id}_"):
                conversations.pop(key, None)

    return {"status": "ok"}


# 직접 실행할때만 서버를 킴
if __name__ == "__main__":
    app.run(debug=True, port=5001, threaded=True)  # threaded=True: 여러 run을 동시에 스트리밍하려면 필수