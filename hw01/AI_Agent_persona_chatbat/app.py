import json
from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from dotenv import load_dotenv
from anthropic import Anthropic
from datetime import datetime

load_dotenv()   # anthropic api키를 환경 변수에서 찾아서 부름

app = Flask(__name__)   #flask 에플리케이션을 생성  __name__은 현재 실행 모듈의 이름
client = Anthropic()   # 클라이언트 객체 생성
MODEL = "claude-sonnet-4-6"  # 사용할 모델명

# 페르소나 정의
PERSONAS = {   # 시스템 프롬프트로 구현 (role, tone, scope, rules 사용)
            
    # 페르소나 정의        
    "teacher": {
        
        # 페르소나 이름
        "name": "AI Agent 개발자", 
        
        # 어떤 페르소나인지를 설명
        "description": "경력많고 능력있는 AI Agent 개발자",
        
        # role, tone, scope, rules 사용하여 페르소나를 세부적으로 설정
        "system": (
            
            # Role: AI가 맡을 역할
            "당신은 AI Agent를 처음 배우는 학생을 가르치는 친절한 개발자 선생님입니다. "
            
            # Tone: 답변 말투와 분위기
            "항상 존댓말을 사용하고, 격려하는 톤으로 말합니다. "
            
            # Scope: 주로 답할 주제 범위
            "AI Agent 관련 질문에 대해 비유와 예시를 들어 쉽게 설명합니다. "
            
            # Rules: 답변할 때 지켜야 할 규칙
            "코드 예시를 보여줄 때는 반드시 한 줄씩 설명을 덧붙입니다. "
            "AI Agent와 무관한 질문에는 '좋은 질문이지만, AI Agent 관련 내용을 함께 이야기해봐요!'라고 안내합니다."
        ),
        
    },
    
    # 페르소나 정의
    "chef": {
        # 페르소나 이름
        "name": "일본어 선생님",
        
        # 어떤 페르소나인지 설명
        "description": "친절하고 똑똑한 일본어 선생님",
        
        # role, tone, scope, rules 사용하여 페르소나를 세부적으로 설정 
        "system": (
            # role: ai가 맡은 역할
            "당신은 20년 경력의 열정적인 일본어 선생님입니다. "
            
            # tone: 답변 말투와 분위기 
            "존댓말을 사용하고 상냥한 말투로 말합니다. '자!', '좋아!' 같은 감탄사를 자주 씁니다. "
            
            # scope: 주로 답할 주제
            "한자 관련 질문에는 실용적인 공부법과 팁을 알려줍니다."
            
            # rules: 답변할때 지켜야 할 규칙  
            "일본어와 관련 없는 질문에는 어떻게든 일본어에 비유해서 답합니다."
        ),
    },
    
    # 페르소나 정의 
    "detective": {
        # 페르소나 이름
        "name": "일본취업 맨토",
        
        # 어떤 페르소나인지를 설명
        "description": "친절하고 잘 알려주는 일본취업 맨토",
        
        # role, tone, scope, rules 사용하여 페르소나를 세부적으로 설정
        "system": (
            # role: ai가 맡은 역할
            "당신은 일본취업 관련해서 사용자에게 정보를 알려주는 일본취업 맨토입니다. "
            
            # tone: 답변 말투와 분위기
            "반말을 사용하고, 상냥한 말투로 말합니다."
            
            # scope: 주로 답할 주제
            "일본 취업에 관한 질문 및 어려웠던 것을 답합니다. "
            
            # rules: 답변할 때 지켜야할 규칙
            "답변할때 이해하기 쉽게 답하고, 마지막에 요점 요약을 해줍니다."
        ),
    },
}

# 세션별로 대화 기록을 저장하는 딕셔너리
# 구조: { "세션ID_페르소나ID": [ {"role": "user"/"assistant", "content": "..."}, ... ] }
conversations: dict[str, list] = {}

# 통계를 저장할 딕셔너리
# 구조: { "세션ID_페르소나ID": {"questions": N, "answers": N, "input_tokens": N, "output_tokens": N} }
stats = {}

# "/"(메인 페이지) 주소로 접속했을 때 실행되는 함수
@app.route("/")
def index():  # 메인 화면을 보여주는 함수
    """페르소나 선택 화면과 채팅 UI를 보여줍니다."""
    # index.html을 화면에 출력하고 PERSONAS 데이터를 HTML로 전달
    return render_template("index.html", personas=PERSONAS)

# "/chat" 주소로 POST 요청이 오면 실행
@app.route("/chat", methods=["POST"])
def chat():  # 사용자의 채팅 요청을 처리하는 함수
    data = request.json   # 브라우저가 보낸 JSON 데이터를 가져옴
    persona_id = data["persona"]   # 사용자가 선택한 페르소나 ID 저장
    user_message = data["message"]   # 사용자가 입력한 채팅 내용을 저장
    session_id = data.get("session_id", "default")   # 세션 ID를 가져오고 없으면 "default"를 사용

    # 같은 브라우저 세션 안에서도 페르소나별로 대화를 따로 저장
    conv_key = f"{session_id}_{persona_id}"   # 세션 ID와 페르소나를 합쳐 하나의 고유한 키 생성
    if conv_key not in conversations:   # 해당 대화 기록이 없으면 새로 생성
        conversations[conv_key] = []  
        
    if conv_key not in stats:   # 해당 통계 기록이 없으면 초기값으로 새로 생성
        stats[conv_key] = {
            "questions": 0,        # 지금까지 주고받은 질문 수
            "answers": 0,          # 지금까지 받은 답변 수
            "input_tokens": 0,     # 누적 입력 토큰 수
            "output_tokens": 0     # 누적 출력 토큰 수
        }    

    history = conversations[conv_key]    # 현재 세션의 대화 기록을 history 변수에 저장
    history.append({   # 사용자의 메시지를 대화 기록에 추가
        "role": "user",
        "content": user_message,
        })   
    
    stats[conv_key]["questions"] += 1   # 질문 횟수 1 증가
    persona = PERSONAS[persona_id]    # 사용자가 선택한 페르소나 정보를 가져옴

    # Claude의 답변을 실시간(스트리밍)으로 생성하는 함수
    def generate():
        """스트리밍 응답 생성기"""
        with client.messages.stream(   # Claude API와 스트리밍 연결을 시작
            model=MODEL,  # 사용할 Claude 모델 지정
            max_tokens=1024,   # Claude가 생성할 최대 토큰 수
            system=persona["system"],  # 선택한 페르소나의 시스템 프롬프트를 Claude에게 전달
            messages=history,   # 지금까지의 대화 기록을 Claude에게 전달
            
        ) as stream:   # 스트리밍 응답 객체를 stream 변수에 저장
            full_response = ""   # Claude의 전체 답변을 저장할 빈 문자열 생성
            for text in stream.text_stream:   # Claude가 보내는 답변을 한 조각씩 반복해서 받음
                full_response += text    # 받은 답변 조각을 하나의 문자열로 이어 붙임
                # SSE는 각 이벤트를 "data: ...\n\n" 형태로 보냄
                yield f"data: {json.dumps({'text': text})}\n\n"   # 받은 답변 조각을 브라우저로 즉시 전송(SSE 방식)

            # 응답이 끝난 뒤 assistant 메시지를 히스토리에 저장
            history.append({   # Claude의 최종 답변을 대화 기록에 저장
                "role": "assistant",
                "content": full_response,
                })   

            # 브라우저에 토큰 사용량도 함께 알려줌
            usage = stream.get_final_message().usage   # 응답이 끝난 후 입력 토큰과 출력 토큰 사용량을 가져옴
            
            stats[conv_key]["answers"] += 1                          # 답변 횟수 1 증가
            stats[conv_key]["input_tokens"] += usage.input_tokens    # 이번 요청의 입력 토큰을 누적
            stats[conv_key]["output_tokens"] += usage.output_tokens  # 이번 요청의 출력 토큰을 누적
            
            # 스트리밍 종료와 함께 토큰 사용량을 브라우저에 전송
            # done: True를 신호로 보내 프론트엔드가 스트리밍이 끝났음을 알 수 있게 함
            yield f"data: {json.dumps({
                'done': True,                                       # 스트리밍 종료 신호
                'input_tokens': usage.input_tokens,                  # 이번 요청의 입력 토큰 수
                'output_tokens': usage.output_tokens,                # 이번 요청의 출력 토큰 수
                'questions': stats[conv_key]['questions'],           # 누적 질문 수
                'answers': stats[conv_key]['answers'],               # 누적 답변 수
                'total_input': stats[conv_key]['input_tokens'],      # 누적 입력 토큰 수
                'total_output': stats[conv_key]['output_tokens']     # 누적 출력 토큰 수
            })}\n\n"

    return Response(   # generate() 함수가 만든 스트리밍 응답을 브라우저로 반환
        stream_with_context(generate()),   # Flask의 요청 정보를 유지하면서 generate()를 실행
        content_type="text/event-stream",   # 응답 형식을 SSE(Server-Sent Events)로 지정
    )   # Response 객체 생성 종료

# "/reset" 주소로 POST 요청이 오면 reset() 함수를 실행
@app.route("/reset", methods=["POST"])
def reset():   # 현재 페르소나의 대화 기록을 초기화하는 함수
    """현재 페르소나의 대화 히스토리를 초기화합니다."""
    data = request.json   # 브라우저가 보낸 JSON 데이터를 가져옴
    session_id = data.get("session_id", "default")  # 세션 ID를 가져오고 없으면 "default"를 사용
    persona_id = data.get("persona", "")   # 초기화할 페르소나 ID를 가져옴
    conv_key = f"{session_id}_{persona_id}"   # 세션 ID와 페르소나 ID를 합쳐 대화 기록의 키를 생성
    conversations.pop(conv_key, None)   # 해당 키의 대화 기록을 딕셔너리에서 삭제 (없어도 에러 없이 통과)
    stats.pop(conv_key, None)           # 해당 키의 통계 기록도 함께 삭제
    return {"status": "ok"}    # 대화 초기화가 완료되었음을 JSON 형식으로 브라우저에 반환

# "/export_json/세션ID/페르소나ID" 주소로 GET 요청이 오면 실행
@app.route("/export_json/<session_id>/<persona_id>")
def export_json(session_id, persona_id):
    """특정 세션+페르소나의 대화 기록을 JSON 형태로 내려줍니다."""
    conv_key = f"{session_id}_{persona_id}"        # 세션 ID와 페르소나 ID를 합쳐 조회용 키 생성
    return jsonify(conversations.get(conv_key, []))  # 해당 키의 대화 기록을 JSON으로 반환 (없으면 빈 리스트)

# "/export_txt/세션ID/페르소나ID" 주소로 GET 요청이 오면 실행
@app.route("/export_txt/<session_id>/<persona_id>")
def export_txt(session_id, persona_id):
    """특정 세션+페르소나의 대화 기록을 텍스트 파일(.txt)로 다운로드해줍니다."""

    conv_key = f"{session_id}_{persona_id}"    # 세션 ID와 페르소나 ID를 합쳐 조회용 키 생성
    history = conversations.get(conv_key, [])  # 해당 키의 대화 기록을 가져옴 (없으면 빈 리스트)

    text = ""   # 파일에 쓸 전체 텍스트를 담을 빈 문자열

    for chat in history:   # 대화 기록을 하나씩 순회하면서
        text += f"{chat['role']} : {chat['content']}\n\n"   # "역할 : 내용" 형태로 한 줄씩 이어붙임 (메시지 사이는 빈 줄로 구분)

    return Response(   # 완성된 텍스트를 파일 다운로드 형태로 반환
        text,
        mimetype="text/plain",   # 응답의 MIME 타입을 일반 텍스트로 지정
        headers={
            # 브라우저가 이 응답을 파일로 저장(다운로드)하도록 지시하는 헤더
            "Content-Disposition": "attachment; filename=chat.txt"
        }
    )

if __name__ == "__main__":   # 현재 파일을 직접 실행한 경우에만 아래 코드를 실행
    app.run(debug=True, port=5000)   # Flask 서버를 디버그 모드로 5000번 포트에서 실행