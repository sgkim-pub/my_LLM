from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel
from typing import Annotated
import openai
import json
import asyncio

from app.services.user import User
from app.utils.semantic_cache import SemanticCache

chatRouter = APIRouter()

oauth2Scheme = OAuth2PasswordBearer(tokenUrl='/user/login')

@chatRouter.get('/cache/info')
async def getCacheInfo(
    token: Annotated[str, Depends(oauth2Scheme)]
    , userService: Annotated[User, Depends(User)]
):
    """ 캐시 컬렉션의 상세 정보를 반환합니다. """
    payload = userService.decodeAccessToken(token)
    colName = payload["username"].replace('@', '_')

    semanticCache = SemanticCache(collectionName=colName)
    info = semanticCache.getCollectionInfo()

    # info: 
    # {
    #     "total_records": ...
    #     , "latest_timestamp": ...
    #     , "latest_timestamp_YMDHMS": ...
    #     , "collection_name": ... 
    # }

    return info

async def sendChunk(
    ws: WebSocket
    , content
    , cached=False
):
    fullResponse = ""

    # 캐시 응답 전송
    if cached:
        chunks = content.split(' ')
        for chunk in chunks:
            # 취소 요청이 있는지 확인
            try:
                fullResponse = fullResponse + chunk + ' '
                await ws.send_text('Assistant: {}'.format(chunk + ' '))
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                raise  # 취소 예외를 다시 발생시켜 상위로 전파
        await ws.send_text(f"--- Full Response: {content} ---")
    # 스트리밍 응답 전송
    else:
        try:
            for chunk in content:
                # 취소 요청이 있는지 확인
                try:
                    if len(chunk.choices) > 0:
                        if chunk.choices[0].delta.content is not None:
                            chunkContent = chunk.choices[0].delta.content
                            fullResponse = fullResponse + chunkContent
                            # 각 청크(토큰)를 웹소켓으로 전송
                            await ws.send_text('Assistant: {}'.format(chunkContent))
                            # 모아받기(버퍼링)을 방지하기 위한 짧은 지연
                            await asyncio.sleep(0.05)
                        else:   # no data to send
                            pass
                    else:   # the last chunk - usage info.
                        pass
                except asyncio.CancelledError:
                    raise  # 취소 예외를 다시 발생시켜 상위로 전파
        except Exception as stream_error:
            print('chat_routes.py.chat().stream_error:', stream_error)
            await ws.send_text("Error: Response generation was interrupted.")
            # continue
    
        # 스트리밍 완료 후 전체 응답도 전송 (선택사항)
        await ws.send_text('--- Full Response: {} ---'.format(fullResponse))

    return fullResponse

@chatRouter.websocket('/chat')
async def chat(
    ws: WebSocket
    , userService: Annotated[User, Depends(User)]
):
    await ws.accept()
    await ws.send_text('Server: Welcome to the chat!')

    print('chat_routes.py.chat.ws.state: {}'.format(ws.client_state))

    client = openai.OpenAI(
        base_url='http://localhost:8080/v1'
        , api_key='no-key-required'
    )

    try:
        currentTask = None  # 현재 실행 중인 sendChunk 태스크를 추적
        messageQueue = asyncio.Queue()  # 메시지 큐 추가
        
        # 메시지 수신을 위한 별도 태스크
        async def messageReceiver():
            while True:
                try:
                    userMessage = await ws.receive_text()
                    parsedMessage = json.loads(userMessage)

                    if parsedMessage["type"] == "stop":
                        # 현재 실행 중인 sendChunk 태스크가 있다면 취소
                        if currentTask and not currentTask.done():
                            currentTask.cancel()
                            try:
                                await currentTask
                            except asyncio.CancelledError:
                                print("chat_routes.py.chat().messageReceiver().sendChunk task cancelled.")
                
                        await ws.send_text("Server: Response generation stopped.")
                    else:
                        await messageQueue.put(parsedMessage)    # string to dict
                except WebSocketDisconnect:
                    await messageQueue.put({"type": "disconnect"})
                    break
                except Exception as e:
                    print("Message receiver error: {}".format(e))
                    await messageQueue.put({"type": "error", "message": str(e)})
                    break
        
        # 메시지 수신 태스크 시작
        receiverTask = asyncio.create_task(messageReceiver())
        
        while True:
            # 메시지 큐에서 메시지 대기 (비동기)
            userMessage = await messageQueue.get()

            # 연결 종료 처리
            if userMessage["type"] == "disconnect":
                break
            elif userMessage["type"] == "error":
                await ws.send_text('Error: {}'.format(userMessage["message"]))
                continue
            # for customized semantic cache collection for each user
            elif userMessage["type"] == 'auth':
                if userMessage["message"] is not None:
                    authToken = userMessage["message"]
                    payload = userService.decodeAccessToken(authToken)

                    colName = payload["username"].replace('@', '_')
                    semanticCache = SemanticCache(collectionName=colName)
                else:
                    semanticCache = SemanticCache() # use default collection
            else:   # userMessage["type"] == 'chat'
                message = userMessage["message"]
                print('chat_routes.py.chat().message:', message)

                cachedCompletion = semanticCache.queryToCache(message)
                print('semanticCache.queryToCache(message):', cachedCompletion)

                if cachedCompletion is not None and cachedCompletion["distance"] < 0.2:
                    content = cachedCompletion["response"]
                    currentTask = asyncio.create_task(sendChunk(ws, content, True))
                    try:
                        full_response = await currentTask
                    except asyncio.CancelledError:
                        print("chat_routes.py.chat().Cached response generation cancelled")
                        continue
                    currentTask = None
                    continue

                # LLM에 스트리밍 요청
                completion = client.chat.completions.create(
                    model='Phi-4-mini-instruct'
                    , messages=[
                        {"role": 'system', "content": 'You are a helpful assistant. Please answer in Korean.'}
                        , {"role": 'user', "content": message}
                    ]
                    , stream=True
                )

                currentTask = asyncio.create_task(sendChunk(ws, completion, False))
                try:
                    full_response = await currentTask
                except asyncio.CancelledError:
                    print("chat_routes.py.chat().Streaming response generation cancelled")
                    continue
                currentTask = None

                semanticCache.addToCache(message, full_response)
                colInfo = semanticCache.getCollectionInfo()
                print('chat_routes.py.chat().semanticCache.getCollectionInfo():', colInfo)

    except WebSocketDisconnect:
        print('WebSocket disconnected')
        print('web_socket.py.echoWS().ws.state:', ws.client_state)
    except Exception as e:
        print('chat_routes.py.chat().e:', e)
        await ws.send_text('Error: {}'.format(str(e)))
    finally:
        # 메시지 수신 태스크 정리
        if 'receiverTask' in locals() and not receiverTask.done():
            receiverTask.cancel()
            try:
                await receiverTask
            except asyncio.CancelledError:
                pass
